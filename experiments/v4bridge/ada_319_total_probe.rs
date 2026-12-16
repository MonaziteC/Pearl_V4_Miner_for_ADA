// Read-only census of authenticated production openings. No candidate runs.
use super::{B200,H,W,K};
use std::sync::{Mutex,atomic::{AtomicU64,Ordering}};
const G:usize=K/32;
const _:()=assert!(H==16&&W==32&&K==4096);
const LABELS:[&str;13]=["d06","d7_bulk","d8_bulk","d7_two","d17_tn","same_k","combined","old_d14_16","pin_full","anchor_skip","rank2","rank1","interval"];
static PAIRS:AtomicU64=AtomicU64::new(0);
static TOTAL:Mutex<Counts>=Mutex::new(Counts::ZERO);
static REJECT:AtomicU64=AtomicU64::new(0);

// Additive to the historical totals above; none of these predicates selects a kernel.
const COARSE_LABELS:[&str;8]=[
    "exact_whole","oldclasses_whole","producer_whole","producer_whole_j",
    "fixed22_j","fixed22_jsufficient","exact_split16","producer_split16_j",
];
#[derive(Clone,Copy)]
struct CoarseCounts {
    k32_warps:u64, strips:u64, invalid_prefix_strips:u64,
    strip_pass:[u64;8], warp_pass:[u64;8],
}
impl CoarseCounts {
    const ZERO:Self=Self{k32_warps:0,strips:0,invalid_prefix_strips:0,strip_pass:[0;8],warp_pass:[0;8]};
    fn add(&mut self,r:Self){
        self.k32_warps+=r.k32_warps;
        self.strips+=r.strips;
        self.invalid_prefix_strips+=r.invalid_prefix_strips;
        for i in 0..8 {self.strip_pass[i]+=r.strip_pass[i];self.warp_pass[i]+=r.warp_pass[i];}
    }
}
struct SideCoarse {
    // k' is stored +1 so zero marks no nonzero operand at this coordinate.
    max_k1:[u8;32], min_v:[u8;32], min_class:[u8;32], rho:[u8;2],
}
impl SideCoarse {
    fn from<'a>(rows:impl Iterator<Item=&'a Row>)->Self {
        let mut s=Self{max_k1:[0;32],min_v:[u8::MAX;32],min_class:[u8::MAX;32],rho:[0;2]};
        for r in rows {for k in 0..32 {
            let x=r.x[k].unsigned_abs();
            if x==0 {
                // Old unsigned planes cannot distinguish true 0 from valuation >=14.
                s.min_class[k]=s.min_class[k].min(14);
                continue;
            }
            let v=x.trailing_zeros() as u8;
            let vf=match v {0..=2=>0,3..=4=>3,5..=7=>5,8..=9=>8,10..=13=>10,_=>14};
            let adj=r.e[k].max(2);
            s.max_k1[k]=s.max_k1[k].max(adj+1);
            s.min_v[k]=s.min_v[k].min(v);
            s.min_class[k]=s.min_class[k].min(vf);
            s.rho[k/16]=s.rho[k/16].max(adj);
        }}
        s
    }
}
struct StripCoarse {
    beta:[u32;2], rho:[u32;2], rho_whole:u32,
    nu:[u32;2], nu_class:[u32;2],
}
impl StripCoarse {
    fn from(a:&SideCoarse,b:&SideCoarse)->Self {
        let mut s=Self{beta:[0;2],rho:[0;2],
            rho_whole:u32::from(a.rho[0].max(a.rho[1]))+u32::from(b.rho[0].max(b.rho[1])),
            nu:[u32::MAX;2],nu_class:[u32::MAX;2]};
        for h in 0..2 {s.rho[h]=u32::from(a.rho[h])+u32::from(b.rho[h]);}
        for k in 0..32 {
            let h=k/16;
            s.nu_class[h]=s.nu_class[h].min(u32::from(a.min_class[k])+u32::from(b.min_class[k]));
            if a.max_k1[k]!=0&&b.max_k1[k]!=0{
                s.beta[h]=s.beta[h].max(u32::from(a.max_k1[k])+u32::from(b.max_k1[k])-2);
                s.nu[h]=s.nu[h].min(u32::from(a.min_v[k])+u32::from(b.min_v[k]));
            }
        }
        s
    }
}
fn prefix_units(v:f32)->Option<(u32,i64)> {
    // Official prev != frozen GPU capture. The official accumulator is 64*P;
    // N=P*2^24 is therefore prev*2^18, exactly representable in f64.
    let p=((v.to_bits()>>23)&255).saturating_sub(134);
    let z=f64::from(v)*262144.0;
    if !z.is_finite() || z.abs()>=281474976710656.0 || p>22{return None}
    let n=z as i64;
    (n as f64==z).then_some((p,n))
}
fn same_prefix_j(p:u32,n:i64,u:u32)->bool {
    let q=1i64<<p;
    let q_hi=1i64<<p.max(u);
    // Rust signed division truncates toward zero. Signed shifts are not equivalent.
    (n/q)*q==(n/q_hi)*q_hi
}

// This host-only diagnostic does not choose any CUDA path. K32 statistics
// are for one logical 16x32 warp inside the existing certified random tile.
const NATIVE_Y_CAP:u64=524288;
const NATIVE_Y_SUM_CAP:u64=1<<24;
#[derive(Clone,Copy)]
struct NativeEnvelope {
    strips:u64, warps:u64, strip_pass:u64, warp_pass:u64,
    stripe_hist:[u64;5], peak_pair:u64,
    raw_strips:u64, raw_warps:u64, raw_hist:[u64;5], raw_union_strips:u64, raw_union_warps:u64,
    cauchy_strips:u64, cauchy_warps:u64, half_strips:u64, half_warps:u64, union_strips:u64, union_warps:u64,
}
impl NativeEnvelope {
    const ZERO:Self=Self{strips:0,warps:0,strip_pass:0,warp_pass:0,
        stripe_hist:[0;5],peak_pair:0,raw_strips:0,raw_warps:0,raw_hist:[0;5],raw_union_strips:0,raw_union_warps:0,cauchy_strips:0,cauchy_warps:0,half_strips:0,half_warps:0,union_strips:0,union_warps:0};
    fn add(&mut self,r:Self){
        self.strips+=r.strips;self.warps+=r.warps;
        self.strip_pass+=r.strip_pass;self.warp_pass+=r.warp_pass;
        self.peak_pair=self.peak_pair.max(r.peak_pair);
        self.cauchy_strips+=r.cauchy_strips;self.cauchy_warps+=r.cauchy_warps;
        self.half_strips+=r.half_strips;self.half_warps+=r.half_warps;
        self.union_strips+=r.union_strips;self.union_warps+=r.union_warps;
        self.raw_strips+=r.raw_strips;self.raw_warps+=r.raw_warps;
        self.raw_union_strips+=r.raw_union_strips;self.raw_union_warps+=r.raw_union_warps;
        for i in 0..5{self.stripe_hist[i]+=r.stripe_hist[i];self.raw_hist[i]+=r.raw_hist[i];}
    }
}
struct NativeSide { max_y:u64, half_y:[u64;2], max_sqsum:u64, has_nonzero_tiny:bool }
impl NativeSide {
    fn from<'a>(rows:impl Iterator<Item=&'a Row>)->Self{
        let mut a=Self{max_y:0,half_y:[0;2],max_sqsum:0,has_nonzero_tiny:false};
        for row in rows{
            let mut sqsum=0u64;
            for (k,x) in row.x.iter().copied().enumerate(){
                let x=x.unsigned_abs();
                // Explicitly mask tiny to zero, do not round tiny down to X/8.
                let y=if x&7==0{u64::from(x>>3)}else{a.has_nonzero_tiny=true;0};
                a.max_y=a.max_y.max(y);
                a.half_y[k/16]=a.half_y[k/16].max(y);sqsum+=y*y;
            }
            a.max_sqsum=a.max_sqsum.max(sqsum);
        }
        a
    }
}

pub(super) fn choose()->bool { PAIRS.fetch_add(1,Ordering::Relaxed)%32==0 }
#[derive(Clone,Copy)]
pub(super) struct Counts {
    coarse:CoarseCounts, native_envelope:NativeEnvelope,
    tiles:u64, d:[u64;23], rounds:u64, saved:[u64;13], hit:[u64;13],
    pin_halves:u64, pin_output:u64, affine_b:u64, anchor_outputs:u64,
    anchor9:u64, pin_row_bound:u64, oracle_outlier_0_1_2:[u64;3], d_max_invalid:u64,
}
impl Counts {
    const ZERO:Self=Self{coarse:CoarseCounts::ZERO,native_envelope:NativeEnvelope::ZERO,tiles:0,d:[0;23],rounds:0,saved:[0;13],hit:[0;13],
        pin_halves:0,pin_output:0,affine_b:0,anchor_outputs:0,anchor9:0,pin_row_bound:0,
        oracle_outlier_0_1_2:[0;3],d_max_invalid:0};
}
#[derive(Clone,Copy,Default)]
struct Row {
    tiny:u32,n:u32,dp:u32,c:u32,neg:u32,v13:u32,
    u:[i16;32],x:[i32;32],e:[u8;32],odd_v:u32,
}
impl Row {
    fn from(raw:&[u8])->Option<Self>{
        let mut r=Self::default();
        for(k,&x)in raw.iter().enumerate(){
            if x&127==127{return None}
            let e=u32::from((x>>3)&15);
            let m=u32::from(x&7)+if e==0{0}else{8};
            if m==0{continue}
            let bit=1u32<<k; let s=if x&128==0{1}else{-1};
            let p=e.max(1)-1; let t=p+m.trailing_zeros();
            let mag=(m<<p)as i32;
            r.e[k]=p as u8; r.x[k]=s*mag;
            if s<0{r.neg|=bit}
            if t<3{r.tiny|=bit;continue}
            if t<=7{r.n|=bit}
            if t<=13{r.dp|=bit}
            if matches!(t,3|4|8|9){r.c|=bit}
            if t==13{r.v13|=bit}
            let u=((mag/8+120)/240)*s; r.u[k]=u as i16;
            if (s*mag/8-240*u)&1!=0{r.odd_v|=bit}
        }
        Some(r)
    }
    fn max_e(&self,half:usize)->Option<u8>{
        let start=half*16;
        (start..start+16).filter(|&k|self.x[k]!=0).map(|k|self.e[k]).max()
    }
    fn support(&self)->u32{
        self.u.iter().enumerate().fold(0,|m,(k,&u)|m|if u==0{0}else{1<<k})
    }
    fn one_outlier(&self)->bool{
        self.u.iter().filter(|&&u|u!=self.u[0]).take(2).count()<2 ||
        self.u.iter().filter(|&&u|u!=self.u[1]).take(2).count()<2
    }
    fn affine(&self)->bool{
        let ys=self.x.map(|x|if x%8==0{x/8}else{0});
        let (mut l,mut h,mut xor)=(ys[0],ys[0],0u32);
        for y in ys{l=l.min(y);h=h.max(y);xor|=(y^ys[0]) as u32;}
        xor==0||((h-l) as u32>>xor.trailing_zeros())<=255
    }
}
fn observe(a:&Row,b:&Row,prev:f32,t:&mut Counts)->(u32,[u32;8],bool,bool,bool,bool,u32){
    let mut beta=[0u8;2];
    let mut nonzero=[false;2];
    for k in 0..32 {if a.x[k]!=0&&b.x[k]!=0{
        beta[k/16]=beta[k/16].max(a.e[k]+b.e[k]);nonzero[k/16]=true;
    }}
    let mut anchor=0;
    for k in 0..32{if a.x[k]!=0&&b.x[k]!=0{anchor=anchor.max(a.e[k].max(2)+b.e[k].max(2));}}
    let da=anchor.saturating_sub(19) as u32;
    let pr=((prev.to_bits()>>23)&255).saturating_sub(134);
    let raw_d=da.max(pr);
    t.d_max_invalid+=(raw_d>22)as u64;
    let d=raw_d.min(22);
    t.d[d as usize]+=1;
    // Published Ada model: conservative normalized product exponent bound
    // in X=512*x units. A mantissa product <2^8, so exponent <= beta+7.
    let half=std::array::from_fn::<_,2,_>(|i|!nonzero[i]||u32::from(beta[i])+7<=d+13);
    t.pin_halves+=half.into_iter().filter(|v|*v).count() as u64;
    let pin=half[0]&&half[1];
    let skip=pr>=da;
    let skip9=pr>=9;
    let pin_bound=(0..2).all(|i|match (a.max_e(i),b.max_e(i)){
        (Some(x),Some(y))=>u32::from(x+y)+7<=d+13,
        _=>true,
    });
    // Oracle: an upper bound on what a cap plus large-term fallback could cover,
    // not evidence that a cheap row/strip cap can realize these cuts.
    let count=(0..32).filter(|&k|a.x[k]!=0&&b.x[k]!=0&&
        u32::from(a.e[k]+b.e[k])+7>d+13).count();
    for k in 0..3{t.oracle_outlier_0_1_2[k]+=(count<=k) as u64;}
    t.pin_output+=pin as u64;t.anchor_outputs+=skip as u64;
    let tiny=a.tiny|b.tiny;
    let aux=if d<12{0}else if d<14{a.c&b.c}else{a.dp&b.dp};
    let m=if d>=17{a.n|b.n|aux}else{(a.n&b.n)|((a.n|b.n)&aux)};
    let peeled=m&m.wrapping_neg();
    let before=tiny|(m&!peeled);
    let alt0=if d<=6{tiny}else{before};
    let alt7=if d<=7{tiny}else{before};
    let alt8=if d<=8{tiny}else{before};
    let same=(a.neg^b.neg)&m;
    let same= same==0||same==m;
    let odd=(a.odd_v&b.odd_v).count_ones()&1!=0;
    let alt2=if d==7&&tiny==0&&m.count_ones()==2&&same==odd{0}else{before};
    // Single LOP3 0xf2 -> 0x52 XORs the retained high-d M with tiny;
    // a tiny term at the peeled index is restored by both encodings.
    let alt_hi=if d>=17{tiny^(m&!peeled)}else{before};
    let old=if (14..=16).contains(&d){before&!(a.v13&b.n)}else{before};
    let alt_all=if d<=7{alt7}else{alt2&alt_hi};
    // Greedy minimum interval widths over the original non-tiny M.
    // Exact exponent valuations are available to the probe, not assumed
    // free on the device. Sort-avoidance: width is descending in min(v,d).
    let mut from=m&!tiny;
    let mut vbits=[0u32;23];
    while from!=0{
        let k=from.trailing_zeros() as usize;let bit=1u32<<k;from&=!bit;
        let v=(a.x[k].unsigned_abs().trailing_zeros()+b.x[k].unsigned_abs().trailing_zeros()).min(d);
        vbits[v as usize]|=bit;
    }
    let mut width=0;let q=1u32<<d;
    let mut removed=0;
    for v in (0..=d).rev(){
        let w=if v==d{0}else{q-(2<<v)};
        let mut bits=vbits[v as usize];
        while bits!=0 && width+w<q{
            let bit=bits&bits.wrapping_neg();bits&=!bit;
            width+=w;removed|=bit;
        }
    }
    let interval=tiny|(m&!removed);
    (before,[alt0,alt7,alt8,alt2,alt_hi,alt_all,old,interval],pin,skip,skip9,pin_bound,d)
}
pub(super) fn census(a:&[u8],b:&[u8],reference:&[f32])->Option<Counts>{
    if a.len()!=H*K||b.len()!=W*K{return None}
    let p=(B200{}).matmul_fp8_partials(a,b,H,W,K).ok()?;
    if p.len()!=H*W || reference.len()!=p.len()||
        !p.iter().zip(reference).all(|(q,&want)|q.len()==G&&
           (if q[G-1]==0.0{0.0}else{q[G-1]}).to_bits()==want.to_bits()) {return None}
    let a:Vec<_>=a.chunks_exact(32).map(Row::from).collect::<Option<_>>()?;
    let b:Vec<_>=b.chunks_exact(32).map(Row::from).collect::<Option<_>>()?;
    let mut t=Counts::ZERO;t.tiles=1;
    for g in 0..G {
        let ar=|i:usize|&a[i*G+g];
        let br=|i:usize|&b[i*G+g];
        let arank=(0..H).fold(0u32,|s,i|s|ar(i).support()).count_ones()<=1;
        let aa=(0..H).all(|i|ar(i).one_outlier());
        let a_geo=SideCoarse::from((0..H).map(ar));
        let mut warp_pass=[true;8];
        let native_a=NativeSide::from((0..H).map(ar));
        let mut native_pass_count=0usize;
        let mut raw_pass_count=0usize;
        let mut raw_union_warp=true;
        let (mut cauchy_warp,mut half_warp,mut union_warp)=(true,true,true);
        for j in 0..W/8 {
            let cols=j*8..j*8+8;
            let native_b=NativeSide::from(cols.clone().map(br));
            let pair_peak=native_a.max_y*native_b.max_y;
            let native_pass=pair_peak<=NATIVE_Y_CAP;
            // Alternate absolute-sum envelopes for the SAME full K32 dot.
            // Neither requests two K16 device calculations.
            let cauchy=(native_a.max_sqsum as u128)*(native_b.max_sqsum as u128)
                <=(NATIVE_Y_SUM_CAP as u128)*(NATIVE_Y_SUM_CAP as u128);
            let half=16*(native_a.half_y[0]*native_b.half_y[0]+
                native_a.half_y[1]*native_b.half_y[1])<=NATIVE_Y_SUM_CAP;
            let union=half||cauchy;
            // Raw bytes require no nonzero tiny on either side. Signed zero has x=0.
            let raw_ok=!native_a.has_nonzero_tiny && !native_b.has_nonzero_tiny;
            let raw_pass=native_pass&&raw_ok;
            let raw_union=union&&raw_ok;
            raw_pass_count+=raw_pass as usize;
            raw_union_warp&=raw_union;
            t.native_envelope.raw_strips+=raw_pass as u64;
            t.native_envelope.raw_union_strips+=raw_union as u64;
            t.native_envelope.strips+=1;
            t.native_envelope.strip_pass+=native_pass as u64;
            t.native_envelope.peak_pair=t.native_envelope.peak_pair.max(pair_peak);
            t.native_envelope.cauchy_strips+=cauchy as u64;
            native_pass_count+=native_pass as usize;
            t.native_envelope.half_strips+=half as u64;
            t.native_envelope.union_strips+=union as u64;
            cauchy_warp&=cauchy;half_warp&=half;union_warp&=union;
            let b_geo=SideCoarse::from(cols.clone().map(br));
            let geo=StripCoarse::from(&a_geo,&b_geo);
            let bound_whole=geo.rho_whole.saturating_sub(19);
            let bound_split=geo.rho[0].max(geo.rho[1]).saturating_sub(19);
            let (mut max_d,mut max_p)=(0u32,0u32);
            let (mut valid_p,mut j_whole,mut j_split,mut j_fast22)=(true,true,true,true);
            let brank=cols.clone().fold(0u32,|s,i|s|br(i).support()).count_ones()<=1;
            t.affine_b+=cols.clone().all(|i|br(i).affine()) as u64;
            t.hit[10]+=(aa||brank)as u64;
            t.hit[11]+=(arank&&brank)as u64;
            let(mut pin,mut skip,mut skip9,mut pin_bound)=(true,true,true,true);
            let mut max=[[0u32;10];2];
            for i in 0..H {
                for c in (j*8..j*8+8).step_by(2) {
                    let prev=|col:usize|if g==0{0.0}else{p[i*W+col][g-1]};
                    let v0=prev(c);
                    let v1=prev(c+1);
                    for v in [v0,v1] {
                        if let Some((dp,np))=prefix_units(v) {
                            max_p=max_p.max(dp);
                            j_whole&=same_prefix_j(dp,np,bound_whole);
                            j_split&=same_prefix_j(dp,np,bound_split);
                            j_fast22&=np==0 || dp>=3;
                        }else {valid_p=false;}
                    }
                    let (m,x,f,s,c0,p0,d0)=observe(ar(i),br(c),v0,&mut t);
                    let (n,y,h,u,c1,p1,d1)=observe(ar(i),br(c+1),v1,&mut t);
                    max_d=max_d.max(d0.max(d1));
                    pin&=f&&h;skip&=s&&u;skip9&=c0&&c1;pin_bound&=p0&&p1;
                    let z=&mut max[i/8];
                    z[0]=z[0].max(m.count_ones()+n.count_ones());
                    for k in 0..8{z[k+1]=z[k+1].max(x[k].count_ones()+y[k].count_ones());}
                    z[9]=z[9].max((m|n).count_ones());
                }
            }
            let tx=max_d.max(geo.beta[0].max(geo.beta[1]).saturating_sub(2));
            let tp=max_p.max(bound_whole).max(geo.rho_whole.saturating_sub(2));
            let exact_half=(0..2).all(|h|geo.nu[h]>=max_d.max(geo.beta[h].saturating_sub(2)));
            // The emitted original d stays common to both K16 calls. Their
            // common grids may differ, but neither grid can be below that d.
            let prod_half=(0..2).all(|h|
                geo.nu_class[h]>=max_p.max(bound_split).max(geo.rho[h].saturating_sub(2)));
            let exact_whole=geo.nu[0].min(geo.nu[1])>=tx;
            let cls=geo.nu_class[0].min(geo.nu_class[1]);
            let prod_whole=valid_p && cls>=tp;
            let p22=valid_p && geo.rho_whole<=24 && max_p<=22 && cls>=22 && j_whole;
            let passes=[exact_whole,cls>=tx,prod_whole,prod_whole&&j_whole,
                        p22,p22&&j_fast22,exact_half,valid_p&&prod_half&&j_split];
            t.coarse.strips+=1;
            t.coarse.invalid_prefix_strips+=(!valid_p) as u64;
            for k in 0..8 {t.coarse.strip_pass[k]+=passes[k] as u64;warp_pass[k]&=passes[k];}
            t.anchor9+=skip9 as u64;t.pin_row_bound+=pin_bound as u64;
            t.hit[8]+=pin as u64;t.hit[9]+=skip as u64;
            for z in max {
                t.rounds+=u64::from(z[0]);
                for (k,i) in [0usize,1,2,3,4,6,7,12,5].into_iter().enumerate() {
                    let saved=z[0].saturating_sub(z[k+1]);t.saved[i]+=u64::from(saved);t.hit[i]+=(saved>0)as u64;
                }
                if pin{t.saved[8]+=u64::from(z[0]);}
            }
        }
        t.native_envelope.warps+=1;
        t.native_envelope.warp_pass+=(native_pass_count==W/8)as u64;
        t.native_envelope.cauchy_warps+=cauchy_warp as u64;
        t.native_envelope.half_warps+=half_warp as u64;
        t.native_envelope.union_warps+=union_warp as u64;
        t.native_envelope.stripe_hist[native_pass_count]+=1;
        t.native_envelope.raw_warps+=(raw_pass_count==W/8) as u64;
        t.native_envelope.raw_union_warps+=raw_union_warp as u64;
        t.native_envelope.raw_hist[raw_pass_count]+=1;
        t.coarse.k32_warps+=1;
        for k in 0..8 {t.coarse.warp_pass[k]+=warp_pass[k] as u64;}
    }
    (t.d_max_invalid==0).then_some(t)
}
pub(super) fn commit(r:Option<Counts>){
    let Some(r)=r else{REJECT.fetch_add(1,Ordering::Relaxed);return;};
    let mut t=TOTAL.lock().unwrap_or_else(|e|e.into_inner());
    t.coarse.add(r.coarse);
    t.native_envelope.add(r.native_envelope);
    t.tiles+=r.tiles;t.rounds+=r.rounds;t.pin_halves+=r.pin_halves;t.pin_output+=r.pin_output;
    t.affine_b+=r.affine_b;t.anchor_outputs+=r.anchor_outputs;
    t.anchor9+=r.anchor9;t.pin_row_bound+=r.pin_row_bound;
    for k in 0..3{t.oracle_outlier_0_1_2[k]+=r.oracle_outlier_0_1_2[k];}
    for k in 0..23 {t.d[k]+=r.d[k];}
    for k in 0..13{t.saved[k]+=r.saved[k];t.hit[k]+=r.hit[k];}
}
pub(super) fn summary()->String{
    use std::fmt::Write;
    let t=TOTAL.lock().unwrap_or_else(|e|e.into_inner());
    let mut s=format!("[ADA_TOTAL_CENSUS] ref=319 scope=certified_random_tile_live_K2 cadence=1/32 applied=0 timing=none pair_entries={} tiles={} shadow_rejected={} strips={} warp_queues={} replay_rounds={} pin_halves={} pin_output={} affine_b_strips={} anchor_outputs={} d={:?}",
        PAIRS.load(Ordering::Relaxed),t.tiles,REJECT.load(Ordering::Relaxed),t.tiles*G as u64*4,
        t.tiles*G as u64*8,t.rounds,t.pin_halves,t.pin_output,t.affine_b,t.anchor_outputs,t.d);
    let _=write!(s," anchor9_strips={} pin_row_bound_strips={} pin_oracle_outlier_outputs={:?}",t.anchor9,t.pin_row_bound,t.oracle_outlier_0_1_2);
    for(k,label)in LABELS.iter().enumerate(){let _=write!(s," {label}={}/{}",t.hit[k],t.saved[k]);}
    let c=&t.coarse;
    let _=write!(s," coarse_v1 scale=official_reconstructed_not_gpu prefix_j=rtz coarse_strips={} coarse_k32_warps={} coarse_invalid_prefix={} coarse_cta_observed=0 coarse_cta_status=unavailable_7_missing_warps",c.strips,c.k32_warps,c.invalid_prefix_strips);
    for (i,name) in COARSE_LABELS.iter().enumerate(){
        let _=write!(s," cg_{name}={}/{}",c.strip_pass[i],c.warp_pass[i]);
    }
    let e=&t.native_envelope;
    let _=write!(s," native_env_v1 scope16x8=strip scope16x32=warp cap_y2={} env_strips={}/{} env_warps={}/{} env_stripes_per_warp={:?} env_peak_pair_y2={} env_cauchy_abs_sum_strips={}/{} env_cauchy_abs_sum_warps={}/{} env_cta=unobserved",
        NATIVE_Y_CAP,e.strip_pass,e.strips,e.warp_pass,e.warps,e.stripe_hist,e.peak_pair,
        e.cauchy_strips,e.strips,e.cauchy_warps,e.warps);
    let _=write!(s," env_sum_cap_y2={} env_half_abs_sum_strips={}/{} env_half_abs_sum_warps={}/{} env_union_abs_sum_strips={}/{} env_union_abs_sum_warps={}/{}",
        NATIVE_Y_SUM_CAP,e.half_strips,e.strips,e.half_warps,e.warps,
        e.union_strips,e.strips,e.union_warps,e.warps);
    let _=write!(s," env_direct_raw_strips={}/{} env_direct_raw_warps={}/{} env_direct_raw_stripes_per_warp={:?} env_direct_raw_union_strips={}/{} env_direct_raw_union_warps={}/{}",
        e.raw_strips,e.strips,e.raw_warps,e.warps,e.raw_hist,e.raw_union_strips,e.strips,e.raw_union_warps,e.warps);
    s
}
