// Independent B200 FP8 reference fast candidate; not a CUDA-result cache.
// Exact 32-term group, one ordered carry per result, eight independent columns.
use crate::v4::api::utils::GFloat;
#[cfg(target_arch="x86_64")]
use std::arch::x86_64::*;

#[inline]
fn decode(x:u8)->(i32,i32){
    let ep=i32::from((x>>3)&15);
    let m=i32::from(x&7)+if ep==0{0}else{8};
    (if x&128==0{m}else{-m},ep.max(1))
}

// Exact normalization after c205 B200 window width 26 (including its final
// two-bit truncation). Carry values are always generated here, not GPU inputs.
#[inline]
fn narrow(pos:u32,neg:u32,anchor:i32)->f32{
    let sum=i64::from(pos)-i64::from(neg);
    let sign=sum<0;
    let mut sig=sum.unsigned_abs() as u32;
    if sig==0{return 0.0;}
    let width=32-sig.leading_zeros() as i32;
    let mut exp=anchor+width-26;
    if width>26{sig>>=(width-26) as u32;}else{sig<<=(26-width) as u32;}
    if exp < -126 {
        sig=sig.checked_shr((-126-exp) as u32).unwrap_or(0);
        exp=-126;
    }
    sig>>=2;
    if sig==0{return f32::from_bits(u32::from(sign)<<31);}
    GFloat{sign,exponent:exp,significand:sig}.into()
}

// Unlike the historical rank32-noise kernel, this is only the long K replay
// of complete canonical operands after authentication and CPU quantization.
pub(super) fn production(a:&[u8],b:&[u8])->Option<Vec<f32>>{
    const M:usize=16;
    const N:usize=32;
    const K:usize=4096;
    run(a,b,M,N,K,None)
}
fn run(a:&[u8],b:&[u8],m:usize,n:usize,k:usize,partials:Option<&mut [f32]>)->Option<Vec<f32>>{
    if m==0||n==0||k==0||n%8!=0||k%32!=0||m.checked_mul(k)?!=a.len()
        ||n.checked_mul(k)?!=b.len(){return None;}
    let cells=m.checked_mul(n)?;
    if let Some(ref p)=partials{if p.len()!=cells.checked_mul(k/32)?{return None;}}
    #[cfg(target_arch="x86_64")]
    if std::arch::is_x86_feature_detected!("avx2"){
        // Caller validates all shape/load bounds. Exact decode supports every
        // byte that scalar B200 covers; production inputs already passed the
        // pinned independent quantizer.
        return Some(unsafe{columns(a,b,m,n,k,partials)});
    }
    None
}

#[cfg(target_arch="x86_64")]
#[target_feature(enable="avx2")]
unsafe fn columns(a:&[u8],b:&[u8],m:usize,n:usize,k:usize,mut partials:Option<&mut [f32]>)->Vec<f32>{
    // B appears in all 16 rows. Pack its signed 4-bit magnitude and unbiased
    // positive exponent in a single i16, 8 contiguous columns per access.
    let mut packed=vec![[0i16;8];n/8*k];
    for block in 0..n/8{
        for j in 0..8{
            let col=block*8+j;
            for (x,at) in b[col*k..(col+1)*k].iter().zip(&mut packed[block*k..(block+1)*k]){
                let (mant,exp)=decode(*x);
                at[j]=((if mant==0{-128}else{exp})<<8 | (mant&255)) as i16;
            }
        }
    }
    let qa:Vec<(i32,i32)>=a.iter().copied().map(decode).collect();
    let mut out=vec![0.0;m*n];
    let zero=_mm256_setzero_si256();
    // Zero B gets a stored exponent in [-141,-127]. It cannot anchor over
    // any nonzero product (>= -12) or valid nonzero in-tree carry: by induction
    // the minimum collapse grid is >= 2^(-12-25)>2^-126. If there is no nonzero
    // term, the sum remains zero independent of its unused anchor.
    let absent=_mm256_set1_epi32(-139);
    let ng=k/32;
    for i in 0..m{
        for block in 0..n/8{
            let mut carry=[0.0f32;8];
            for g in 0..ng{
                let begin=g*32;
                let decoded=carry.map(GFloat::from);
                let ce=decoded.map(|c|c.exponent);
                let cm=decoded.map(|c| if c.sign {-(c.significand as i32)}else{c.significand as i32});
                // SAFETY: these fixed 8-element arrays have exactly 32 bytes.
                let carry_exp=unsafe{_mm256_loadu_si256(ce.as_ptr().cast())};
                let carry_mag=_mm256_slli_epi32::<2>(unsafe{_mm256_loadu_si256(cm.as_ptr().cast())});
                let mut anchor=carry_exp;
                let mut product=[zero;32];
                let mut exps=[absent;32];
                for q in 0..32{
                    let (am,ae)=qa[i*k+begin+q];
                    if am==0{continue;}
                    // SAFETY: fixed 8*i16 and no aligned-load assumption.
                    let v=_mm256_cvtepi16_epi32(unsafe{
                        _mm_loadu_si128(packed[block*k+begin+q].as_ptr().cast())
                    });
                    let bm=_mm256_srai_epi32::<24>(_mm256_slli_epi32::<24>(v));
                    let z=_mm256_add_epi32(_mm256_srai_epi32::<8>(v),_mm256_set1_epi32(ae-14));
                    exps[q]=z;
                    anchor=_mm256_max_epi32(anchor,z);
                    product[q]=_mm256_slli_epi32::<19>(_mm256_mullo_epi32(_mm256_set1_epi32(am),bm));
                }
                let align=|term,exp| {
                    // sr lv gives zero for distances >=32, exactly the reference.
                    // abs BEFORE unsigned alignment: each signed term truncates to zero.
                    let d=_mm256_sub_epi32(anchor,exp);
                    let u=_mm256_srlv_epi32(_mm256_abs_epi32(term),d);
                    let sign=_mm256_cmpgt_epi32(zero,term);
                    (_mm256_andnot_si256(sign,u),_mm256_and_si256(sign,u))
                };
                let (mut pos,mut neg)=align(carry_mag,carry_exp);
                for q in 0..32{
                    let (p,n)=align(product[q],exps[q]);
                    // Each unsigned half <=32*225*2^19+(2^24-1)*4
                    // =3,841,982,460 <2^32. Do not sum signed i32 lanes.
                    pos=_mm256_add_epi32(pos,p);
                    neg=_mm256_add_epi32(neg,n);
                }
                let mut p=[0u32;8];
                let mut n=[0u32;8];
                let mut e=[0i32;8];
                unsafe{
                    _mm256_storeu_si256(p.as_mut_ptr().cast(),pos);
                    _mm256_storeu_si256(n.as_mut_ptr().cast(),neg);
                    _mm256_storeu_si256(e.as_mut_ptr().cast(),anchor);
                }
                for j in 0..8{
                    carry[j]=narrow(p[j],n[j],e[j]);
                    if let Some(ref mut trace)=partials{
                        trace[(i*(out.len()/m)+block*8+j)*ng+g]=carry[j];
                    }
                }
            }
            // c205's trailing singleton collapses again, canonically +0.
            for j in 0..8{out[i*n+block*8+j]=if carry[j]==0.0{0.0}else{carry[j]};}
        }
    }
    out
}

#[cfg(test)]
pub(super) fn test_trace(a:&[u8],b:&[u8],m:usize,n:usize,k:usize)->Option<(Vec<f32>,Vec<f32>)>{
    let mut trace=vec![0.0;m.checked_mul(n)?.checked_mul(k/32)?];
    let result=run(a,b,m,n,k,Some(&mut trace))?;
    Some((result,trace))
}
