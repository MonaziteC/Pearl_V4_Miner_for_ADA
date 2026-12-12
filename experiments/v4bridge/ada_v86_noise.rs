//! Exact CPU B200 rank=32 noise unit. The main GPU scan and K=4096 replay
//! are intentionally not routed into this code.
const R:usize=32;
pub fn has_avx2()->bool{
    #[cfg(target_arch="x86_64")] {std::arch::is_x86_feature_detected!("avx2")}
    #[cfg(not(target_arch="x86_64"))] {false}
}
pub fn multiply(e:&[u8],f:&[u8],m:usize,n:usize)->Option<Vec<f32>>{
    if !has_avx2() || m==0 || n==0 || !n.is_multiple_of(8) ||
        m.checked_mul(R)!=Some(e.len())||n.checked_mul(R)!=Some(f.len())||
        e.iter().chain(f).any(|&c|c&127==127){return None;}
    let len=m.checked_mul(n)?;
    #[cfg(target_arch="x86_64")]{Some(unsafe{kernel(e,f,m,n,len)})}
    #[cfg(not(target_arch="x86_64"))]{let _=len;None}
}
#[cfg(target_arch="x86_64")]
use std::arch::x86_64::*;
#[cfg(target_arch="x86_64")]
#[target_feature(enable="avx2")]
unsafe fn kernel(e:&[u8],f:&[u8],m:usize,n:usize,len:usize)->Vec<f32>{
    let mut out=vec![0.0;len];
    let z=_mm256_setzero_si256();
    let one=_mm256_set1_epi32(1);
    let seven=_mm256_set1_epi32(7);
    let eight=_mm256_set1_epi32(8);
    let fifteen=_mm256_set1_epi32(15);
    let mag_mask=_mm256_set1_epi32(127);
    let mut tile=[[0u8;8];R];
    for col in (0..n).step_by(8){
        // This bounded transpose contains exactly the original 256 FP8 bytes;
        // 8 B columns share each rank lane potential across all m E rows.
        for lane in 0..8{
            for k in 0..R{tile[k][lane]=f[(col+lane)*R+k];}
        }
        for row in 0..m{
            let a=&e[row*R..(row+1)*R];
            let mut anchor=z;
            for k in 0..R{
                let x=a[k];
                if x&127==0{continue;}
                let av=((x>>3)&15).max(1) as i32;
                let b=_mm256_cvtepu8_epi32(unsafe{_mm_loadl_epi64(tile[k].as_ptr().cast())});
                let exp=_mm256_and_si256(_mm256_srli_epi32::<3>(b),fifteen);
                let b_nonzero=_mm256_cmpgt_epi32(_mm256_and_si256(b,mag_mask),z);
                let e_sum=_mm256_add_epi32(_mm256_set1_epi32(av),_mm256_max_epi32(exp,one));
                anchor=_mm256_max_epi32(anchor,_mm256_and_si256(e_sum,b_nonzero));
            }
            let mut pos=z;let mut neg=z;
            for k in 0..R{
                let x=a[k];
                if x&127==0{continue;}
                let expa=(x>>3)&15;
                let am=((x&7)|if expa!=0{8}else{0}) as i32;
                let b=_mm256_cvtepu8_epi32(unsafe{_mm_loadl_epi64(tile[k].as_ptr().cast())});
                let expb=_mm256_and_si256(_mm256_srli_epi32::<3>(b),fifteen);
                let bm=_mm256_or_si256(_mm256_and_si256(b,seven),
                    _mm256_and_si256(_mm256_cmpgt_epi32(expb,z),eight));
                let e_sum=_mm256_add_epi32(_mm256_set1_epi32(expa.max(1) as i32),_mm256_max_epi32(expb,one));
                let shift=_mm256_sub_epi32(anchor,e_sum);
                let product=_mm256_slli_epi32::<19>(_mm256_mullo_epi32(_mm256_set1_epi32(am),bm));
                let v=_mm256_srlv_epi32(product,shift);
                let sign=_mm256_srai_epi32::<31>(_mm256_slli_epi32::<24>(_mm256_xor_si256(b,_mm256_set1_epi32(x as i32))));
                // Each independent U32 sum is <= 32*225*2^19 =
                // 3,774,873,600, so no wrap. Do NOT sign-extend it as i32.
                pos=_mm256_add_epi32(pos,_mm256_andnot_si256(sign,v));
                neg=_mm256_add_epi32(neg,_mm256_and_si256(sign,v));
            }
            let (mut h,mut p,mut q)=([0i32;8],[0u32;8],[0u32;8]);
            unsafe{
                _mm256_storeu_si256(h.as_mut_ptr().cast(),anchor);
                _mm256_storeu_si256(p.as_mut_ptr().cast(),pos);
                _mm256_storeu_si256(q.as_mut_ptr().cast(),neg);
            }
            for lane in 0..8{
                out[row*n+col+lane]=fp32(p[lane] as i64-q[lane] as i64,h[lane]-14);
            }
        }
    }
    out
}
// For this shape nonzero B200 rank32 output is always finite and FP32-normal;
// the minimum possible window unit is 2^(-37). Collapsing to 26 bits and
// then discarding 2 is equivalent to directly scaling the unsigned sum to
// 24 bits. The official one-group path canonicalizes exact zero to +0.
fn fp32(x:i64,anchor:i32)->f32{
    if x==0{return 0.0;}
    let a=x.unsigned_abs() as u32;
    let w=32-a.leading_zeros();
    let mant=if w>24{a>>(w-24)}else{a<<(24-w)};
    let exp=(anchor+w as i32-26+127) as u32;
    f32::from_bits((((x<0) as u32)<<31)|(exp<<23)|(mant&0x7fffff))
}
