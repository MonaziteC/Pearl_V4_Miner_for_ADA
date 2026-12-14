// Read-only census of authenticated production openings. No candidate runs.
use super::{B200,H,W,K};
use std::sync::{Mutex,atomic::{AtomicU64,Ordering}};
const G:usize=K/32;
const _:()=assert!(H==16&&W==32&&K==4096);
const LABELS:[&str;13]=["d06","d7_bulk","d8_bulk","d7_two","d17_tn","same_k","combined","old_d14_16","pin_full","anchor_skip","rank2","rank1","interval"];
static PAIRS:AtomicU64=AtomicU64::new(0);
static TOTAL:Mutex<Counts>=Mutex::new(Counts::ZERO);
static REJECT:AtomicU64=AtomicU64::new(0);
pub(super) fn choose()->bool { PAIRS.fetch_add(1,Ordering::Relaxed)%32==0 }
#[derive(Clone,Copy)]
pub(super) struct Counts {
    tiles:u64, d:[u64;23], rounds:u64, saved:[u64;13], hit:[u64;13],
    pin_halves:u64, pin_output:u64, affine_b:u64, anchor_outputs:u64,
    anchor9:u64, pin_row_bound:u64, oracle_outlier_0_1_2:[u64;3], d_max_invalid:u64,
}
impl Counts {
    const ZERO:Self=Self{tiles:0,d:[0;23],rounds:0,saved:[0;13],hit:[0;13],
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
fn observe(a:&Row,b:&Row,prev:f32,t:&mut Counts)->(u32,[u32;8],bool,bool,bool,bool){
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
    (before,[alt0,alt7,alt8,alt2,alt_hi,alt_all,old,interval],pin,skip,skip9,pin_bound)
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
        for j in 0..W/8 {
            let cols=j*8..j*8+8;
            let brank=cols.clone().fold(0u32,|s,i|s|br(i).support()).count_ones()<=1;
            t.affine_b+=cols.clone().all(|i|br(i).affine()) as u64;
            t.hit[10]+=(aa||brank)as u64;
            t.hit[11]+=(arank&&brank)as u64;
            let(mut pin,mut skip,mut skip9,mut pin_bound)=(true,true,true,true);
            let mut max=[[0u32;10];2];
            for i in 0..H {
                for c in (j*8..j*8+8).step_by(2) {
                    let prev=|col:usize|if g==0{0.0}else{p[i*W+col][g-1]};
                    let (m,x,f,s,c0,p0)=observe(ar(i),br(c),prev(c),&mut t);
                    let (n,y,h,u,c1,p1)=observe(ar(i),br(c+1),prev(c+1),&mut t);
                    pin&=f&&h;skip&=s&&u;skip9&=c0&&c1;pin_bound&=p0&&p1;
                    let z=&mut max[i/8];
                    z[0]=z[0].max(m.count_ones()+n.count_ones());
                    for k in 0..8{z[k+1]=z[k+1].max(x[k].count_ones()+y[k].count_ones());}
                    z[9]=z[9].max((m|n).count_ones());
                }
            }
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
    }
    (t.d_max_invalid==0).then_some(t)
}
pub(super) fn commit(r:Option<Counts>){
    let Some(r)=r else{REJECT.fetch_add(1,Ordering::Relaxed);return;};
    let mut t=TOTAL.lock().unwrap_or_else(|e|e.into_inner());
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
    s
}
