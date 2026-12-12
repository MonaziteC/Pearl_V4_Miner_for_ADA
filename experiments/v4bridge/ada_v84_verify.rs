#[cfg(test)]
#[path="ada_v92_replay.rs"]
mod v92_replay;

pub(super) fn fold13_census_summary()->String{fold13_census::census_summary()}
// Private pipeline verifier prototype: two official openings and all comparisons per group.
// Never shares GPU results, Work A, hit policy, or wire state between samples or groups.
use super::*;
use crate::v4::api::public_params::PublicParams;
use std::sync::{Mutex,mpsc};
use crate::v4::api::{prequant::PrequantOperand,utils::v86_rank32::{self,RankStats}};

use super::v85_cache::{self,Store};
#[cfg(test)]
const B_SLOTS:usize=v85_cache::SMALL;
mod fold13_census {
    /* A4 CONTROL_ONLY: sample a real authenticated random K2 tile, with the
     * fixed Fold13 DLL left byte-for-byte untouched. These are reconstructed
     * queue iterations, not elapsed cycles and not measured savings. */
    use super::{B200,H,W,K};
    use std::sync::{Mutex,atomic::{AtomicU64,Ordering}};

    const TILE_M:usize=H;
    const TILE_N:usize=W;
    const TILE_K:usize=K;
    const _:()=assert!(TILE_M==16&&TILE_N==32&&TILE_K==4096);
    const WINDOWS:usize=TILE_K/32;
    const STRIDE:u64=32;
    static PAIRS:AtomicU64=AtomicU64::new(0);
    static TOTALS:Mutex<Totals>=Mutex::new(Totals{matched:0,rejected:0,affected_tiles:0,counts:Counts::ZERO});

    pub(super) fn choose_census()->bool{
        // Fixed cadence across concurrent owners, independent of the tile ID
        // and contents, after the K2 sample envelope is validated. First selected.
        PAIRS.fetch_add(1,Ordering::Relaxed)%STRIDE==0
    }

    #[derive(Clone,Copy,Default)]
    struct Bands{tiny:u32,low:u32,cross:u32,below14:u32,v13:u32,v3_to_7:u32}

    fn bands(raw:&[u8])->Option<Vec<Bands>>{
        let mut out=Vec::with_capacity(raw.len()/32);
        for chunk in raw.chunks_exact(32){
            let mut acc=Bands::default();
            for (k,&x) in chunk.iter().enumerate(){
                if x&127==127{return None;} // only the finite E4M3 domain
                let exp=u32::from((x>>3)&15);
                let m=u32::from(x&7)+if exp==0{0}else{8};
                if m==0{continue;} // both zero signs map to empty planes
                let v=m.trailing_zeros()+exp.max(1)-1;
                let bit=1u32<<k;
                if v<3{acc.tiny|=bit;}
                if v<8{acc.low|=bit;}
                if matches!(v,3|4|8|9){acc.cross|=bit;}
                if v<14{acc.below14|=bit;}
                if v==13{acc.v13|=bit;}
                if (3..=7).contains(&v){acc.v3_to_7|=bit;}
            }
            out.push(acc);
        }
        Some(out)
    }

    // Positive absolute *official* prefix word, not the DLL's prefix /64.
    // HMMA supplies at most d=9; therefore these exact exponent cuts determine
    // every replay threshold, regardless of the current K32's raw anchor.
    #[inline]
    fn fold13_mask(a:Bands,b:Bands,prev:f32)->(u32,bool){
        let p=prev.to_bits()&0x7fff_ffff;
        let mut j=a.tiny|b.tiny;
        if p>=0x4900_0000 {j|=a.cross&b.cross;} // abs(prev)>=2^19, d>=12
        if p>=0x4a00_0000 {j|=a.below14&b.below14;} // abs(prev)>=2^21, d>=14
        if p>=0x4b80_0000 {(a.low|b.low|j,false)} // abs(prev)>=2^24, d>=17
        else {((a.low&b.low)|((a.low|b.low)&j),p>=0x4a00_0000)}
    }

    #[derive(Clone,Copy)]
    pub(super) struct Counts{
        d_windows:u64, d_replay_terms:u64, cooccur_terms:u64, replay_terms:u64,
        hit_terms:u64, hit_windows:u64, rounds:u64, rounds_after:u64,
        changed_queues:u64, emptied_queues:u64,
    }
    impl Counts {
        const ZERO:Self=Self{d_windows:0,d_replay_terms:0,cooccur_terms:0,replay_terms:0,
            hit_terms:0,hit_windows:0,rounds:0,rounds_after:0,changed_queues:0,emptied_queues:0};
        fn add(&mut self,o:Self){
            self.d_windows+=o.d_windows; self.d_replay_terms+=o.d_replay_terms;
            self.cooccur_terms+=o.cooccur_terms; self.replay_terms+=o.replay_terms;
            self.hit_terms+=o.hit_terms; self.hit_windows+=o.hit_windows;
            self.rounds+=o.rounds; self.rounds_after+=o.rounds_after;
            self.changed_queues+=o.changed_queues; self.emptied_queues+=o.emptied_queues;
        }
    }

    struct Census{
        a:Vec<Bands>,b:Vec<Bands>,counts:Counts,
        // [K32][8-column strip j][row half 0 or 1][before/after].
        queues:Vec<[u8;2]>,
    }
    impl Census{
        fn new(a:&[u8],b:&[u8])->Option<Self>{
            if a.len()!=TILE_M*TILE_K||b.len()!=TILE_N*TILE_K{return None;}
            Some(Self{a:bands(a)?,b:bands(b)?,counts:Counts::ZERO,queues:vec![[0;2];WINDOWS*8]})
        }
        fn observe(&mut self,i:usize,j:usize,g:usize,carry:&[f32;8]){
            let a=self.a[i*WINDOWS+g];
            let mut pairs=[[0u8;2];4]; // the two adjacent columns in one lane
            for (c,&prev) in carry.iter().enumerate(){
                let b=self.b[(j*8+c)*WINDOWS+g];
                let cooccur=a.v13&b.v3_to_7;
                let (mask,d_band)=fold13_mask(a,b,prev);
                let removed=if d_band {mask&cooccur}else{0};
                let before=mask.count_ones();
                let after=(mask&!removed).count_ones();
                self.counts.cooccur_terms+=u64::from(cooccur.count_ones());
                if d_band{
                    self.counts.d_windows+=1;
                    self.counts.d_replay_terms+=u64::from(before);
                }
                self.counts.replay_terms+=u64::from(before);
                self.counts.hit_terms+=u64::from(before-after);
                self.counts.hit_windows+=u64::from(u8::from(removed!=0));
                pairs[c/2][0]+=before as u8;
                pairs[c/2][1]+=after as u8;
            }
            let peak=&mut self.queues[g*8+j*2+i/8];
            for p in pairs{
                peak[0]=peak[0].max(p[0]);peak[1]=peak[1].max(p[1]);
            }
        }
        fn finish(mut self)->Counts{
            for [before,after] in self.queues{
                self.counts.rounds+=u64::from(before);
                self.counts.rounds_after+=u64::from(after);
                self.counts.changed_queues+=u64::from(u8::from(before!=after));
                self.counts.emptied_queues+=u64::from(u8::from(before!=0&&after==0));
            }
            self.counts
        }
    }

    #[derive(Clone,Copy)]
    pub(super) enum CensusResult{Matched(Counts),Rejected}
    pub(super) fn census(a:&[u8],b:&[u8],canonical:&[f32])->CensusResult{
        let Some(mut probe)=Census::new(a,b)else{return CensusResult::Rejected;};
        // The pinned official routine calls the same B200 width-26 kernel
        // as matmul_fp8, only preserving every FP32 K32 prefix. This is an
        // independent side pass; nothing here supplies a proof or a ticket.
        let Ok(partials)=(B200{}).matmul_fp8_partials(a,b,TILE_M,TILE_N,TILE_K)
            else{return CensusResult::Rejected;};
        if partials.len()!=TILE_M*TILE_N || canonical.len()!=partials.len() ||
            !partials.iter().zip(canonical).all(|(p,&want)|{
                if p.len()!=WINDOWS{return false;}
                let last=p[WINDOWS-1];
                // Official final singleton normalizes either sign of zero.
                let last=if last==0.0 {0.0}else{last};
                last.to_bits()==want.to_bits()
            }){
            return CensusResult::Rejected;
        }
        for i in 0..TILE_M{
            for j in 0..TILE_N/8{
                for g in 0..WINDOWS{
                    let carry=std::array::from_fn(|c|if g==0{0.0}else{
                        partials[i*TILE_N+j*8+c][g-1]
                    });
                    probe.observe(i,j,g,&carry);
                }
            }
        }
        CensusResult::Matched(probe.finish())
    }

    struct Totals{matched:u64,rejected:u64,affected_tiles:u64,counts:Counts}
    pub(super) fn commit_census(o:CensusResult){
        let mut t=TOTALS.lock().unwrap_or_else(|e|e.into_inner());
        match o{
            CensusResult::Matched(c)=>{t.matched+=1;t.affected_tiles+=u64::from(u8::from(c.hit_terms!=0));t.counts.add(c);}
            CensusResult::Rejected=>t.rejected+=1,
        }
    }

    pub(crate) fn census_summary()->String{
        let t=TOTALS.lock().unwrap_or_else(|e|e.into_inner());
        let w=t.matched*TILE_M as u64*TILE_N as u64*WINDOWS as u64;
        let q=t.matched*WINDOWS as u64*8;
        let c=t.counts;
        format!(concat!(
            "[ADA_A4_FOLD13_CENSUS] scope=official_random_tile_live_K2 sampling=1/32_pair_entry ",
            "predicate=d14to16_Av13_Bv3to7 pair_entries={} tiles={} shadow_rejected={} ",
            "output_windows={} product_pairs={} eligible_d_windows={} cooccur_all_d={} ",
            "replay_terms={} eligible_d_replay_terms={} matching_replay_terms={} ",
            "affected_output_windows={} affected_tiles={} warp_queues={} ",
            "replay_rounds={} replay_rounds_if_pruned={} reduced_queues={} emptied_queues={} ",
            "applied=0 timing=none"),
            PAIRS.load(Ordering::Relaxed),t.matched,t.rejected,w,w*32,c.d_windows,c.cooccur_terms,
            c.replay_terms,c.d_replay_terms,c.hit_terms,c.hit_windows,t.affected_tiles,q,
            c.rounds,c.rounds_after,c.changed_queues,c.emptied_queues)
    }
}

type Seed=[u8;32];

#[derive(Default,Debug,Copy,Clone)]
pub struct SampleTimes {
    pub proof_us:u128,
    pub seed_us:u128,
    pub factors_us:u128,
    pub a_rank32_quant_us:u128,
    pub b_rank32_quant_us:u128,
    pub a_on_owner:bool,pub a_wait_us:u128,pub split_overlap_us:u128,
    pub replay_us:u128,
    pub fold_ticket_us:u128,
    pub compare_us:u128,
    pub whole_us:u128,
    // Native Windows user+kernel thread CPU values, not phase wall time.
    // Missing/reset counters are None and never contribute invented zeros.
    pub phase_cpu:[Option<(u64,u64)>;5],
    #[cfg(all(test,target_os="linux",target_arch="x86_64"))]
    v92_replay_cpu_ns:Option<u64>,
    pub basis_hit:bool,
    pub b_hit:bool,
    pub b_class:V85Class,
    pub rank_us:u128,
    pub rank_calls:u32,
    pub rank_fast:u32,
    pub rank_qualified_a:u32,
    pub rank_qualified_b:u32,
    pub rank_rejected:bool,
}
struct Bases { a:Vec<u8>, b:Vec<u8> }
struct BStrip {
    first:u32,
    raw:Vec<u8>,
    scales:Vec<u8>,
    fp8:Vec<u8>,
}
impl BStrip{
    fn held_bytes(&self)->usize{self.raw.capacity()+self.scales.capacity()+self.fp8.capacity()}
}
struct State {
    seed:Seed,
    basis:Arc<Bases>,
    b:Store<BStrip>,
}
#[derive(Default)]
pub struct SampleMemo{
    // Never retained across target/session/epoch by the owner.
    state:Mutex<Option<State>>,
    generation:Option<(u64,u32,IncompleteBlockHeader,BlockHeader)>,
    mode:V85Mode,
    #[cfg(test)]
    v92_qualify:bool,
    #[cfg(test)]
    v92_candidate:bool,
}
impl SampleMemo {
    pub fn bind(&mut self,epoch:u64,bits:u32,header:IncompleteBlockHeader,parent:BlockHeader,mode:V85Mode)->Result<()>{
        let generation=Some((epoch,bits,header,parent));
        if self.generation!=generation{
            self.state=Mutex::new(None);
            self.generation=generation;
        }else if self.mode.keep_full() && !mode.keep_full(){
            if let Some(state)=self.state.get_mut().map_err(|_|anyhow::anyhow!("V85 B lock poisoned"))?.as_mut(){
                state.b.retain_small();
            }
        }
        self.mode=mode;
        Ok(())
    }
    pub fn occupancy(&self)->Result<(usize,usize)>{
        let m=self.state.lock().map_err(|_|anyhow::anyhow!("V85 B footprint lock poisoned"))?;
        Ok(m.as_ref().map_or((0,0),|s|s.b.occupied()))
    }
    fn bases(&self,seeds:&Sides<Seed>)->Result<(Arc<Bases>,bool)>{
        let mut memo=self.state.lock().map_err(|_|anyhow::anyhow!("V84 basis lock poisoned"))?;
        if let Some(s)=memo.as_ref().filter(|x|x.seed==seeds.b){
            return Ok((s.basis.clone(),true));
        }
        // c205 sample_noise(..., no rows) draws the official two F bases.
        // Both F are keyed by seedB, not seedA; side A/B is domain-separated.
        let n=sample_noise(K,32,seeds.clone(),&[],&[]);
        let basis=Arc::new(Bases{a:n.a.f,b:n.b.f});
        ensure!(basis.a.len()==K*32 && basis.b.len()==K*32,"V84 basis shape");
        *memo=Some(State{seed:seeds.b,basis:basis.clone(),b:Store::default()});
        Ok((basis,false))
    }
    fn col(first:u32)->Result<usize>{
        ensure!((first as usize).is_multiple_of(W) && (first as usize/W)<v85_cache::FULL,"V85 invalid authenticated B row");
        Ok(first as usize/W)
    }
    fn lookup_b(&self,seed:Seed,first:u32)->Result<(V85Class,Option<Arc<BStrip>>)>{
        let col=Self::col(first)?;
        let m=self.state.lock().map_err(|_|anyhow::anyhow!("V85 B lookup lock poisoned"))?;
        Ok(m.as_ref().filter(|s|s.seed==seed).map_or((V85Class::Cold,None),|s|s.b.lookup(col,self.mode)))
    }
    fn record_b(&self,seed:Seed,first:u32,b:Option<Arc<BStrip>>)->Result<()>{
        let col=Self::col(first)?;
        ensure!(b.as_ref().is_none_or(|x|x.first==first),"V85 invalid B publication index");
        let payload=b.map(|x|{let bytes=x.held_bytes();(x,bytes)});
        let mut m=self.state.lock().map_err(|_|anyhow::anyhow!("V85 B insert lock poisoned"))?;
        let state=m.as_mut().filter(|s|s.seed==seed).context("V85 basis changed before authenticated B publication")?;
        ensure!(state.b.passed(col,payload,self.mode),"V85 invalid B publication");
        Ok(())
    }
    #[cfg(test)]
    fn cached_b(&self,seed:Seed,first:u32)->Result<Option<Arc<BStrip>>>{Ok(self.lookup_b(seed,first)?.1)}
    #[cfg(test)]
    fn save_b(&self,seed:Seed,b:Arc<BStrip>)->Result<()>{self.record_b(seed,b.first,Some(b))}
    #[cfg(test)]
    fn corrupt_b(&mut self,seed:Seed,b:Arc<BStrip>){
        let col=Self::col(b.first).unwrap();
        let s=self.state.get_mut().unwrap().as_mut().unwrap();
        assert_eq!(s.seed,seed);
        let bytes=b.held_bytes();
        s.b.replace_for_test(col,b,bytes);
    }

}
// Only exact current production shape. Unknown shape/device is an explicit error
// in this prototype; the previous verifier remains unmodified as a control.
fn shape(pp:&PublicParams)->Result<()>{
    let common=pp.common();
    ensure!(common.device==Device::B200 && common.k as usize==K && common.r==32
        && common.quant==Quant::Fp8E4M3Prequant && pp.moe_statement().is_none(),
        "V84 sample incompatible with memo contract");
    Ok(())
}
#[derive(Default,Clone,Copy,Debug)]
pub struct V88PairPhases{
    pub read_us:u128,pub worker_begin:[u128;2],pub worker_end:[u128;2],
    pub threads:V88ThreadPhases,pub io:v89_io::ReadPhases,
    pub io_begin_us:u128,pub compare_pair_us:u128,
}
const STRIP:usize=(H+W)*K;
// Held by this call only. No GPU input is available to either derivation.
// The numerical branch never publishes the B candidate it computes.
struct ExpectedSample {
    id:usize,seed_b:Seed,a:Vec<u8>,b:Arc<BStrip>,ticket:[u8;32],timing:SampleTimes,
    census:Option<fold13_census::CensusResult>,
}
impl ExpectedSample {
    fn compare(&self,record:&[u8],strips:&[u8])->Result<()>{
        ensure!(record.len()==36 && strips.len()==STRIP &&
            record[..4]==(self.id as u32).to_le_bytes(),"GPU sample id changed");
        ensure!(self.a==strips[..H*K] && self.b.fp8.as_slice()==&strips[H*K..] &&
            self.ticket==record[4..],"official resident GPU strip/ticket mismatch");
        Ok(())
    }
    fn publish(self,memo:&SampleMemo)->Result<()>{
        let first=self.b.first;
        let insert=(!self.timing.b_hit).then_some(self.b);
        if insert.is_some()||memo.mode.full_service(){memo.record_b(self.seed_b,first,insert)?;}
        Ok(())
    }
}
// Private to one pair and only its random sample on a cold B. All
// immutable inputs come from the independently authenticated opening.
// No file, GPU input, memo, wire, or shared scheduling lock enters this job.
struct AJob{operand:PrequantOperand,noise:OperandNoise,reply:mpsc::SyncSender<Result<AResult>>}
struct AResult{
    bytes:Vec<u8>,rank:RankStats,cpu:Option<(u64,u64)>,on_owner:bool,start:Instant,end:Instant,
}
type AHandle=Arc<Mutex<Option<AJob>>>;
enum AState{
    Local(Vec<u8>),
    Split(AHandle,mpsc::Receiver<Result<AResult>>),
}
// Exactly one caller takes the job, releasing the lock before any math.
// If the owner is still opening files, the worker itself takes A after B.
// The reply Sender is in the taken job only; panic drops it and wakes recv.
fn claim_a(slot:&AHandle,measure:bool,on_owner:bool)->Result<()>{
    let job=slot.lock().map_err(|_|anyhow::anyhow!("A handoff lock poisoned"))?.take();
    if let Some(AJob{operand,noise,reply})=job{
        let start=Instant::now();
        let cpu=v87_cpu::Sample::start(measure);
        let r=v86_rank32::scoped(V86Mode::Fast,||Ok(super::super::open_and_noisy_quantize(
            &operand,K,&noise,&Fp8E4M3Quant::new(Device::B200))?.built.noised_part))
            .map(|(bytes,rank)|AResult{bytes,rank,cpu:cpu.stop().map(|x|x.us()),on_owner,start,end:Instant::now()});
        reply.try_send(r).map_err(|_|anyhow::anyhow!("A handoff reply lost"))?;
    }
    Ok(())
}

pub type V89SampleBuffers=v89_io::SampleBuffers<{2*STRIP}>;
impl Work{
    pub fn check_pipeline_pair_v84(&self,path:&Path,memo:&SampleMemo)->Result<[SampleTimes;2]>{
        self.check_pipeline_pair_v86(path,memo,V86Mode::Off)
    }
    pub fn check_pipeline_pair_v86(&self,path:&Path,memo:&SampleMemo,mode:V86Mode)->Result<[SampleTimes;2]>{
        self.check_pipeline_pair_v87(path,memo,mode,false).map(|(samples,_)|samples)
    }
    pub fn check_pipeline_pair_v87(&self,path:&Path,memo:&SampleMemo,mode:V86Mode,measure:bool)->Result<([SampleTimes;2],[Option<(u64,u64)>;2])>{
        self.check_pipeline_pair_v88(path,memo,mode,measure,false).map(|(v,c,_)|(v,c))
    }
    pub fn check_pipeline_pair_v88(&self,path:&Path,memo:&SampleMemo,mode:V86Mode,measure:bool,phases:bool)->Result<([SampleTimes;2],[Option<(u64,u64)>;2],V88PairPhases)>{
        let mut input=V89SampleBuffers::default();
        self.check_pipeline_pair_v89(path,memo,mode,measure,phases,&mut input)
    }
    pub fn check_pipeline_pair_v89(&self,path:&Path,memo:&SampleMemo,mode:V86Mode,measure:bool,phases:bool,input:&mut V89SampleBuffers)->Result<([SampleTimes;2],[Option<(u64,u64)>;2],V88PairPhases)>{
        let pair_base=phases.then(Instant::now);
        let ts=||pair_base.map_or(0,|t|t.elapsed().as_micros());
        ensure!(self.ids.len()==2,"pipeline must retain both official samples");
        let (g,strips,io)=input.read(path,phases).context("complete GPU samples and strips")?;
        let read_us=ts();
        let check=|i:usize|{
            let enter=ts();
            let cpu=v87_cpu::Sample::start(measure);
            let (mut sample,rank)=crate::v4::api::utils::v86_rank32::scoped(mode,||
                self.check_v84(self.ids[i],&g[i*36..(i+1)*36],&strips[i*STRIP..(i+1)*STRIP],memo,measure))?;
            sample.rank_us=rank.us;sample.rank_calls=rank.calls;sample.rank_fast=rank.fast;
            sample.rank_qualified_a=rank.qualified_a;sample.rank_qualified_b=rank.qualified_b;sample.rank_rejected=rank.rejected;
            let c=cpu.stop().map(|s|s.us());
            Ok((sample,c,enter,ts()))
        };
        let (((a,ca,a0,a1),(b,cb,b0,b1)),threads)=official_pair_values_v88(||check(0),||check(1),pair_base)?;
        Ok(([a,b],[ca,cb],V88PairPhases{read_us,worker_begin:[a0,b0],worker_end:[a1,b1],threads,io,io_begin_us:0,compare_pair_us:0}))
    }
    // Pair owner receives a retired GPU sequence before entering this method.
    // Fork both official derivations, borrow the parent's immutable frames or
    // read both legacy files in the owner, then join BOTH before any return.
    // No additional thread. The optional cold split uses a single-use mailbox.
    pub fn check_pipeline_pair_io_v1(&self,source:PairInput<'_>,memo:&SampleMemo,measure:bool,
        gate:fn(&[SampleTimes;2])->Result<()>,split:bool
    )->Result<([SampleTimes;2],[Option<(u64,u64)>;2],V88PairPhases)>{
        ensure!(self.ids.len()==2 && self.ids[0]==0 && (1..TILES).contains(&self.ids[1])
            && memo.generation.as_ref().is_some_and(|(_,bits,hdr,parent)|
                *bits==self.bits && *hdr==self.header && *parent==self.job.ancestor_header)
            && memo.mode==V85Mode::Expanded,"official pair or epoch binding invalid");
        if let PairInput::Direct(records,strips)=&source{
            ensure!(records.len()==72&&strips.len()==2*STRIP,"invalid parent sample widths");
        }
        let census=!cfg!(test)&&matches!(&source,PairInput::Direct(..))&&fold13_census::choose_census();
        let base=Instant::now();
        let ts=||base.elapsed().as_micros();
        let check=|i:usize,helper:Option<mpsc::SyncSender<AHandle>>|->Result<_>{
            let enter=ts();
            let cpu=v87_cpu::Sample::start(measure);
            let (mut x,rank)=crate::v4::api::utils::v86_rank32::scoped(V86Mode::Fast,||
                self.derive_v84(self.ids[i],memo,measure,helper,census&&i==1))?;
            let s=&mut x.timing;
            // A split emits distinct per-thread Fast receipts. Require
            // exactly one native call in each; never infer a missing call.
            if split && i==1 && !s.b_hit{
                ensure!(s.rank_calls==1 && s.rank_fast==1 && !s.rank_rejected &&
                    rank.calls==1 && rank.fast==1 && !rank.rejected,"missing A or B receipt");
            }
            s.rank_us+=rank.us;s.rank_calls+=rank.calls;s.rank_fast+=rank.fast;
            s.rank_qualified_a+=rank.qualified_a;s.rank_qualified_b+=rank.qualified_b;s.rank_rejected|=rank.rejected;
            let c=cpu.stop().map(|p|p.us());
            Ok((x,c,enter,ts()))
        };
        let mut p=V88PairPhases::default();
        let t=&mut p.threads;
        let (r0,r1,files,helped)=thread::scope(|scope|{
            let (offer,offers)=if split{
                let (tx,rx)=mpsc::sync_channel::<AHandle>(1);
                (Some(tx),Some(rx))
            }else{(None,None)};
            // Exactly one Sender moves to the random worker. A hit, early
            // return, or panic closes it without requiring a sentinel.
            t.spawn_begin[0]=ts();let v0=scope.spawn(||check(0,None));t.spawn_end[0]=ts();
            t.spawn_begin[1]=ts();let v1=scope.spawn(move||check(1,offer));t.spawn_end[1]=ts();
            p.io_begin_us=ts();
            let files=match source{
                PairInput::Direct(records,strips)=>Ok((records,strips,v89_io::ReadPhases::default())),
                PairInput::Files(path,reader)=>reader.read(path,true),
            };
            p.read_us=ts()-p.io_begin_us;
            let helped=if let Some(slot)=offers.and_then(|r|r.recv().ok()){
                claim_a(&slot,measure,true)
            }else{Ok(())};
            t.join_begin[0]=ts();let r0=v0.join();t.join_end[0]=ts();
            t.join_begin[1]=ts();let r1=v1.join();t.join_end[1]=ts();
            (r0,r1,files,helped)
        });
        let (records,strips,io)=files.context("complete GPU samples and strips")?;
        let (a,ca,a0,a1)=r0.map_err(|_|anyhow::anyhow!("official sample 0 panicked"))??;
        let (b,cb,b0,b1)=r1.map_err(|_|anyhow::anyhow!("official sample 1 panicked"))??;
        helped?;
        p.worker_begin=[a0,b0];p.worker_end=[a1,b1];p.io=io;
        let compare=ts();
        let mut samples=[a.timing,b.timing];
        for (i,x) in [&a,&b].into_iter().enumerate(){
            let t=ts();
            x.compare(&records[i*36..(i+1)*36],&strips[i*STRIP..(i+1)*STRIP])?;
            samples[i].compare_us=ts()-t;
            // Report actual numerical work + comparison, never double-count I/O.
            samples[i].whole_us+=samples[i].compare_us;
        }
        gate(&samples)?;
        let census=b.census;
        a.publish(memo)?;b.publish(memo)?;
        if let Some(c)=census{fold13_census::commit_census(c);}
        p.compare_pair_us=ts()-compare;
        Ok((samples,[ca,cb],p))
    }
    fn check_v84(&self,id:usize,record:&[u8],strips:&[u8],memo:&SampleMemo,measure:bool)->Result<SampleTimes>{
        let whole=Instant::now();
        ensure!(record.len()==36 && strips.len()==(H+W)*K
            && record[..4]==(id as u32).to_le_bytes(),"GPU sample id changed");
        let x=self.derive_v84(id,memo,measure,None,false)?;
        let mut p=x.timing;
        let start=Instant::now();
        x.compare(record,strips)?;
        p.compare_us=start.elapsed().as_micros();
        x.publish(memo)?;
        p.whole_us=whole.elapsed().as_micros();
        Ok(p)
    }
    fn derive_v84(&self,id:usize,memo:&SampleMemo,measure:bool,helper:Option<mpsc::SyncSender<AHandle>>,
        census:bool)->Result<ExpectedSample>{
        let whole=Instant::now();
        let mut p=SampleTimes::default();
        let start=Instant::now();
        let phase=v87_cpu::Sample::start(measure);
        // Preserve the complete independent ancestry, shape and four Merkle
        // opening checks even on a warm B strip; only reuse deterministic math.
        let (privp,pp)=self.proof(id)?.parse_proof(&self.header)?;
        shape(&pp)?;
        p.proof_us=start.elapsed().as_micros();
        p.phase_cpu[0]=phase.stop().map(|p|p.us());

        let start=Instant::now();
        let seeds=pp.noise_seeds(&self.header);
        ensure!(pp.jackpot_key(&self.header)==self.key,"independent jackpot key mismatch");
        let as_=pp.a_rows_indices();
        let bs=pp.b_rows_indices();
        let first=(id%(N/W)*W) as u32;
        ensure!(as_.len()==H && bs.iter().copied().eq(first..first+W as u32),"V84 sample row identity");
        p.seed_us=start.elapsed().as_micros();

        let start=Instant::now();
        let (basis,hit)=memo.bases(&seeds)?;
        p.basis_hit=hit;
        let (b_class,remembered)=memo.lookup_b(seeds.b,first)?;
        p.b_class=b_class;
        // In c205 only F depends on the first argument k. k=0 leaves
        // the original sample_line code on both E bases and emits no F.
        let n=sample_noise(0,32,seeds.clone(),&as_,if remembered.is_some(){&[]}else{&bs});
        p.factors_us=start.elapsed().as_micros();

        let quant=Fp8E4M3Quant::new(Device::B200);
        let a=if let Some(tx)=helper.filter(|_|remembered.is_none()){
            let (reply,rx)=mpsc::sync_channel(1);
            let slot=Arc::new(Mutex::new(Some(AJob{
                operand:privp.operands.a,noise:OperandNoise{e:n.a.e,f:basis.a.clone()},reply
            })));
            tx.try_send(slot.clone()).map_err(|_|anyhow::anyhow!("A handoff offer lost"))?;
            AState::Split(slot,rx)
        }else{
            let start=Instant::now();
            let phase=v87_cpu::Sample::start(measure);
            let a=super::super::open_and_noisy_quantize(&privp.operands.a,K,
                &OperandNoise{e:n.a.e,f:basis.a.clone()},&quant)?.built.noised_part;
            p.a_rank32_quant_us=start.elapsed().as_micros();
            p.phase_cpu[1]=phase.stop().map(|p|p.us());
            AState::Local(a)
        };

        let start=Instant::now();
        let phase=v87_cpu::Sample::start(measure);
        let fresh;
        let (b,insert)=if let Some(ref saved)=remembered {
            // Also compare the complete independently authenticated raw+scale
            // bytes, not just hashes and not the original GPU-prepared plane.
            ensure!(saved.first==first && saved.raw==privp.operands.b.values.as_bytes()
                && saved.scales==privp.operands.b.scales.as_bytes(),"V84 memo authenticated B mismatch");
            p.b_hit=true;
            (&saved.fp8,None)
        }else{
            fresh=Arc::new(BStrip{first,
                raw:privp.operands.b.values.as_bytes().to_vec(),
                scales:privp.operands.b.scales.as_bytes().to_vec(),
                fp8:super::super::open_and_noisy_quantize(&privp.operands.b,K,
                    &OperandNoise{e:n.b.e,f:basis.b.clone()},&quant)?.built.noised_part});
            (&fresh.fp8,Some(fresh.clone()))
        };
        p.b_rank32_quant_us=start.elapsed().as_micros();
        p.phase_cpu[2]=phase.stop().map(|p|p.us());
        let a=match a{
            AState::Local(a)=>a,
            AState::Split(slot,rx)=>{
                let b_end=Instant::now();
                claim_a(&slot,measure,false)?;
                let done=rx.recv().context("A handoff owner lost")??;
                p.a_wait_us=b_end.elapsed().as_micros();
                p.a_on_owner=done.on_owner;
                p.split_overlap_us=b_end.min(done.end).saturating_duration_since(start.max(done.start)).as_micros();
                p.a_rank32_quant_us=done.end.duration_since(done.start).as_micros();
                p.phase_cpu[1]=done.cpu;
                p.rank_us=done.rank.us;p.rank_calls=done.rank.calls;p.rank_fast=done.rank.fast;
                p.rank_qualified_a=done.rank.qualified_a;p.rank_qualified_b=done.rank.qualified_b;
                p.rank_rejected=done.rank.rejected;
                done.bytes
            }
        };

        let start=Instant::now();
        let phase=v87_cpu::Sample::start(measure);
        #[cfg(all(test,target_os="linux",target_arch="x86_64"))]
        let cpu=v92_clock(3);
        #[cfg(not(test))]
        let v=B200{}.matmul_fp8(&a,b,None,H,W,K)?;
        #[cfg(test)]
        let v=match memo.v92_candidate.then(||v92_replay::production(&a,b)).flatten() {
            Some(v)=>v,
            None=>B200{}.matmul_fp8(&a,b,None,H,W,K)?,
        };
        #[cfg(all(test,target_os="linux",target_arch="x86_64"))]
        {p.v92_replay_cpu_ns=cpu.and_then(|t|v92_clock(3)?.checked_sub(t));}
        p.phase_cpu[3]=phase.stop().map(|p|p.us());
        p.replay_us=start.elapsed().as_micros();
        // Private shadow only: original output, admissions and credit never
        // depend on an unpromoted replay variant.
        #[cfg(test)]
        if memo.v92_qualify {
            let fast=v92_replay::production(&a,b).context("qualified V92 requires real AVX2")?;
            ensure!(fast.iter().map(|x|x.to_bits()).eq(v.iter().map(|x|x.to_bits())),
                "V92 replay differs from independently authenticated official B200 output");
        }
        let start=Instant::now();
        let phase=v87_cpu::Sample::start(measure);
        let msg=xor_fold_extract(&v,&lane_assignment(H,W));
        let dig=compute_jackpot_ticket(&seeds.a,&msg).jackpot;
        p.fold_ticket_us=start.elapsed().as_micros();
        p.phase_cpu[4]=phase.stop().map(|p|p.us());
        let census=census.then(||fold13_census::census(&a,b,&v));
        let b=remembered.or(insert).context("missing derived B")?;
        ensure!(b.first==first,"inconsistent derived B column");
        p.whole_us=whole.elapsed().as_micros();
        Ok(ExpectedSample{id,seed_b:seeds.b,a,b,ticket:dig,timing:p,census})
    }
}

// Linux harness only. Production Windows continues to use GetThreadTimes.
// Native x86-64 Linux CLOCK_PROCESS_CPUTIME_ID=2 and CLOCK_THREAD_CPUTIME_ID=3.
#[cfg(all(test,target_os="linux",target_arch="x86_64"))]
fn v92_clock(clock:i32)->Option<u64>{
    #[repr(C)] struct Time{sec:i64,nano:i64}
    unsafe extern "C" {fn clock_gettime(id:i32,out:*mut Time)->i32;}
    let mut t=Time{sec:0,nano:0};
    if unsafe{clock_gettime(clock,&mut t)}!=0||t.sec<0||!(0..1_000_000_000).contains(&t.nano){return None;}
    (t.sec as u64).checked_mul(1_000_000_000)?.checked_add(t.nano as u64)
}

#[cfg(test)]
mod tests{
    use super::*;
    #[test] fn canonical_e_and_shared_f_are_identical_and_seed_bound(){
        let memo=SampleMemo::default();
        let a=[0,15,16,1599]; let b=[0,31,64,10239];
        let seeds=Sides{a:[0xf3;32],b:[0xc9;32]};
        let full=sample_noise(K,32,seeds.clone(),&a,&b);
        let e=sample_noise(0,32,seeds.clone(),&a,&b);
        let (f,hit)=memo.bases(&seeds).unwrap();
        assert!(!hit);
        assert_eq!(e.a.e,full.a.e);
        assert_eq!(e.b.e,full.b.e);
        assert!(e.a.f.is_empty()&&e.b.f.is_empty());
        assert_eq!(f.a,full.a.f);
        assert_eq!(f.b,full.b.f);
        let (same,warm)=memo.bases(&Sides{a:[13;32],b:seeds.b}).unwrap();
        assert!(warm&&Arc::ptr_eq(&same,&f));
        let (other,warm)=memo.bases(&Sides{a:seeds.a,b:[14;32]}).unwrap();
        assert!(!warm&&!Arc::ptr_eq(&other,&f));
        assert_ne!(other.a,f.a);
    }
    struct PairFixture(std::path::PathBuf);
    impl PairFixture{
        fn new()->Self{
            let nonce=std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
            let dir=std::env::temp_dir().join(format!("ada-v84-verify-{}-{nonce}",std::process::id()));
            fs::create_dir(&dir).unwrap();
            Self(dir)
        }
    }
    impl Drop for PairFixture {
        fn drop(&mut self) { let _=fs::remove_dir_all(&self.0); }
    }
    fn official_pair_files(w:&Work,path:&Path)->(Vec<u8>,Vec<u8>){
        let mut records=Vec::with_capacity(72);
        let mut strips=Vec::with_capacity(2*(H+W)*K);
        for &id in &w.ids{
            let (a,b,dig)=w.sample(id).unwrap(); // original, independent, never memoized
            assert_eq!((a.len(),b.len()),(H*K,W*K));
            records.extend_from_slice(&(id as u32).to_le_bytes());
            records.extend_from_slice(&dig);
            strips.extend(a);
            strips.extend(b);
        }
        fs::write(path.join("gpu-samples.bin"),&records).unwrap();
        fs::write(path.join("gpu-strips.bin"),&strips).unwrap();
        (records,strips)
    }
    #[test] fn official_two_sample_regression_cold_warm_fresh_a_and_faults(){
        let parent=BlockHeader::default();
        let bits=0x207fffff;
        let header=IncompleteBlockHeader{prev_block:parent.block_hash(),nbits:bits,..Default::default()};
        let mut resident=Resident::default();
        let (mut first,_,_)=commit_host(header,parent,bits,&mut resident).unwrap();
        first.ids=vec![0,321];
        let fixture=PairFixture::new();
        let path=&fixture.0;
        let (records,mut strips)=official_pair_files(&first,path);
        first.check_pipeline_pair(path).unwrap();
        let mut memo=SampleMemo::default();
        memo.bind(1<<32,bits,header,parent,V85Mode::Control).unwrap();
        let cold=first.check_pipeline_pair_v84(path,&memo).unwrap();
        assert!(cold.iter().all(|x|!x.b_hit));
        assert_eq!(cold.iter().filter(|x|x.basis_hit).count(),1);
        let warm=first.check_pipeline_pair_v84(path,&memo).unwrap();
        assert!(warm.iter().all(|x|x.b_hit && x.basis_hit));
        if v86_has_avx2(){
            // Re-open both official fixtures, including a real rank32 B miss,
            // during the actual compare. Canonical GPU fixture bytes stay old.
            let mut fresh=SampleMemo::default();
            fresh.bind(1<<32,bits,header,parent,V85Mode::Control).unwrap();
            let q=first.check_pipeline_pair_v86(path,&fresh,V86Mode::Qualify).unwrap();
            assert_eq!(q.iter().map(|x|x.rank_qualified_a).sum::<u32>(),2);
            assert_eq!(q.iter().map(|x|x.rank_qualified_b).sum::<u32>(),2);
            assert!(q.iter().all(|x|!x.rank_rejected));
            let mut fresh=SampleMemo::default();
            fresh.bind(1<<32,bits,header,parent,V85Mode::Control).unwrap();
            let x=first.check_pipeline_pair_v86(path,&fresh,V86Mode::Fast).unwrap();
            assert!(x.iter().all(|x|x.rank_calls==2&&x.rank_fast==2&&!x.rank_rejected));
        }

        // Fail closed if slot one disagrees though slot zero is valid.
        strips[(H+W)*K+H*K]^=1;
        fs::write(path.join("gpu-strips.bin"),&strips).unwrap();
        assert!(first.check_pipeline_pair(path).is_err());
        let e=first.check_pipeline_pair_v84(path,&memo).unwrap_err();
        assert!(e.to_string().contains("official resident GPU strip/ticket mismatch"));
        strips[(H+W)*K+H*K]^=1;
        fs::write(path.join("gpu-strips.bin"),&strips).unwrap();
        let mut bad_record=records.clone();
        bad_record[36+4]^=1;
        fs::write(path.join("gpu-samples.bin"),&bad_record).unwrap();
        assert!(first.check_pipeline_pair_v84(path,&memo).is_err());
        fs::write(path.join("gpu-samples.bin"),&records[..71]).unwrap();
        assert!(first.check_pipeline_pair_v84(path,&memo).is_err());

        // Same authenticated B and same target, but a genuinely new A commitment.
        let (mut next,_,_)=commit_host(header,parent,bits,&mut resident).unwrap();
        next.ids=first.ids.clone();
        assert_ne!(next.key,first.key);
        official_pair_files(&next,path);
        next.check_pipeline_pair(path).unwrap();
        assert!(next.check_pipeline_pair_v84(path,&memo).unwrap().iter().all(|x|x.b_hit&&x.basis_hit));
        // Same authenticated inputs must also pass the physically expanded arm.
        memo.bind(1<<32,bits,header,parent,V85Mode::Expanded).unwrap();
        assert!(next.check_pipeline_pair_v84(path,&memo).unwrap().iter().all(|x|x.b_hit&&x.basis_hit));

        // Exercise a real rank32 B-column collision: columns 1 and 65 share
        // the small map slot but not the authenticated expanded store.
        memo.bind(1<<32,bits,header,parent,V85Mode::LearnControl).unwrap();
        next.ids=vec![0,385];
        official_pair_files(&next,path);
        let cross=next.check_pipeline_pair_v84(path,&memo).unwrap();
        assert_eq!(cross[1].b_class,V85Class::Cold);
        next.ids=vec![0,321];
        official_pair_files(&next,path);
        memo.bind(1<<32,bits,header,parent,V85Mode::Expanded).unwrap();
        let expanded=next.check_pipeline_pair_v84(path,&memo).unwrap();
        assert_eq!(expanded[1].b_class,V85Class::Hit);
        // Performing the canonical col-65 request in the small arm resets its
        // virtual slot; old col 1 must then really reconstruct even if held.
        memo.bind(1<<32,bits,header,parent,V85Mode::LearnControl).unwrap();
        next.ids=vec![0,385];
        official_pair_files(&next,path);
        assert_eq!(next.check_pipeline_pair_v84(path,&memo).unwrap()[1].b_class,V85Class::Repeat);
        next.ids=vec![0,321];
        let (exact_records,mut exact_strips)=official_pair_files(&next,path);
        assert_eq!(next.check_pipeline_pair_v84(path,&memo).unwrap()[1].b_class,V85Class::Repeat);
        memo.bind(1<<32,bits,header,parent,V85Mode::Expanded).unwrap();
        exact_strips[(H+W)*K+H*K]^=1;
        fs::write(path.join("gpu-strips.bin"),&exact_strips).unwrap();
        assert!(next.check_pipeline_pair_v84(path,&memo).is_err());
        exact_strips[(H+W)*K+H*K]^=1;
        fs::write(path.join("gpu-strips.bin"),&exact_strips).unwrap();
        fs::write(path.join("gpu-samples.bin"),&exact_records).unwrap();

        // A forged in-memory entry under the same authenticated selector cannot
        // make a hit pass: raw bytes are still compared to the official opening.
        let (_,pp)=next.proof(0).unwrap().parse_proof(&next.header).unwrap();
        let seed=pp.noise_seeds(&next.header).b;
        let valid=memo.cached_b(seed,0).unwrap().unwrap();
        let mut bad_raw=valid.raw.clone();
        bad_raw[0]^=1;
        memo.corrupt_b(seed,Arc::new(BStrip{first:0,raw:bad_raw,scales:valid.scales.clone(),fp8:valid.fp8.clone()}));
        let e=next.check_pipeline_pair_v84(path,&memo).unwrap_err();
        assert!(e.to_string().contains("V84 memo authenticated B mismatch"));
    }
    #[test] fn v92_shadow_uses_both_official_production_samples_and_preserves_faults(){
        // Capability must be real; no claim on a reference-only machine.
        #[cfg(target_arch="x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            let parent=BlockHeader::default();
            let bits=0x207fffff;
            let header=IncompleteBlockHeader{prev_block:parent.block_hash(),nbits:bits,..Default::default()};
            let mut resident=Resident::default();
            let (mut first,_,_)=commit_host(header,parent,bits,&mut resident).unwrap();
            first.ids=vec![0,321];
            let tmp=PairFixture::new();
            let path=&tmp.0;
            let (records,mut strips)=official_pair_files(&first,path);
            let mut memo=SampleMemo::default();
            memo.bind(1<<32,bits,header,parent,V85Mode::Control).unwrap();
            memo.v92_qualify=true;
            let mut io=V89SampleBuffers::default();
            let run=|key:&Work,io:&mut V89SampleBuffers|key.check_pipeline_pair_v89(path,&memo,V86Mode::Scalar,true,true,io);
            assert!(run(&first,&mut io).unwrap().0.iter().all(|s|!s.b_hit));
            assert!(run(&first,&mut io).unwrap().0.iter().all(|s|s.b_hit));
            strips[(H+W)*K+H*K]^=1;
            fs::write(path.join("gpu-strips.bin"),&strips).unwrap();
            assert!(run(&first,&mut io).err().expect("corruption must return an error").to_string().contains("official resident GPU strip/ticket mismatch"));
            strips[(H+W)*K+H*K]^=1;
            fs::write(path.join("gpu-strips.bin"),&strips).unwrap();
            let mut wrong=records.clone();wrong[36+4]^=1;
            fs::write(path.join("gpu-samples.bin"),&wrong).unwrap();
            assert!(run(&first,&mut io).is_err());
            let (mut fresh,_,_)=commit_host(header,parent,bits,&mut resident).unwrap();
            fresh.ids=first.ids.clone();
            assert_ne!(fresh.key,first.key);
            official_pair_files(&fresh,path);
            assert!(run(&fresh,&mut io).unwrap().0.iter().all(|s|s.b_hit));
        }
    }
    #[cfg(all(target_os="linux",target_arch="x86_64"))]
    #[test] fn v92_private_exact_abba_in_complete_two_sample_entry(){
        // Deliberately no config switch, credit, network, or mining speed here.
        assert!(std::arch::is_x86_feature_detected!("avx2"),"private candidate run requires actual AVX2");
        let parent=BlockHeader::default();
        let bits=0x207fffff;
        let header=IncompleteBlockHeader{prev_block:parent.block_hash(),nbits:bits,..Default::default()};
        let mut resident=Resident::default();
        let (mut w,_,_)=commit_host(header,parent,bits,&mut resident).unwrap();
        w.ids=vec![0,321];
        let fixture=PairFixture::new();
        official_pair_files(&w,&fixture.0);
        let new_memo=|candidate|{
            let mut m=SampleMemo::default();
            m.bind(1<<32,bits,header,parent,V85Mode::Control).unwrap();
            m.v92_candidate=candidate;
            m
        };
        let run=|m:&SampleMemo,io:&mut V89SampleBuffers|w.check_pipeline_pair_v89(
            &fixture.0,m,V86Mode::Scalar,true,true,io).unwrap().0;
        for warm in [false,true]{
            for (arm,candidate) in [("A1",false),("B1",true),("B2",true),("A2",false)]{
                let mut io=V89SampleBuffers::default();
                let warm_memo=new_memo(candidate);
                if warm{assert!(run(&warm_memo,&mut io).iter().all(|p|!p.b_hit));}
                let mut outer_cpu=0u64;
                let mut outer_wall=0u128;
                let mut replay_cpu=0u64;
                let mut replay_wall=0u128;
                let groups=8u64;
                for _ in 0..groups{
                    let fresh=new_memo(candidate);
                    let m=if warm{&warm_memo}else{&fresh};
                    let before=v92_clock(2).expect("native test process clock");
                    let wall=Instant::now();
                    let result=run(m,&mut io);
                    outer_wall+=wall.elapsed().as_micros();
                    outer_cpu+=v92_clock(2).and_then(|after|after.checked_sub(before)).unwrap();
                    assert!(result.iter().all(|p|p.b_hit==warm));
                    for p in result{
                        replay_cpu+=p.v92_replay_cpu_ns.expect("native test replay thread clock");
                        replay_wall+=p.replay_us;
                    }
                }
                println!("V92_PRIVATE_CPU_ABBA warm={} arm={arm} candidate={} pairs={groups} official_samples=2 replay_cpu_ns_sum={replay_cpu} replay_wall_us_sum={replay_wall} process_cpu_ns_sum={outer_cpu} pair_wall_us_sum={outer_wall} credit=0",
                    u8::from(warm),u8::from(candidate));
            }
        }
    }
    #[test] fn official_cache_bound_selector_collisions_target_and_session_invalidation(){
        let mut m=SampleMemo::default();
        let bits=0x207fffff;
        m.bind(1<<32,bits,Default::default(),Default::default(),V85Mode::Control).unwrap();
        let seed=Sides{a:[7;32],b:[8;32]};
        assert!(!m.bases(&seed).unwrap().1);
        let b=|first| Arc::new(BStrip{first,raw:vec![],scales:vec![],fp8:vec![]});
        m.save_b(seed.b,b(0)).unwrap();
        m.save_b(seed.b,b(W as u32)).unwrap();
        let collision=((1+B_SLOTS)*W) as u32;
        m.save_b(seed.b,b(collision)).unwrap();
        assert!(m.cached_b(seed.b,W as u32).unwrap().is_none());
        assert_eq!(m.cached_b(seed.b,collision).unwrap().unwrap().first,collision);
        assert!(m.cached_b([9;32],collision).unwrap().is_none());
        m.save_b(seed.b,b((B_SLOTS*W) as u32)).unwrap();
        assert_eq!(m.cached_b(seed.b,0).unwrap().unwrap().first,0);
        m.bind(1<<32,bits,Default::default(),Default::default(),V85Mode::Control).unwrap();
        assert!(m.bases(&seed).unwrap().1 && m.cached_b(seed.b,0).unwrap().is_some());
        m.bind(1<<32,bits-1,Default::default(),Default::default(),V85Mode::Control).unwrap(); // original program changes generation on target transition
        assert!(m.cached_b(seed.b,0).unwrap().is_none());
        assert!(!m.bases(&seed).unwrap().1);
        m.save_b(seed.b,b(0)).unwrap();
        m.bind(2<<32,bits-1,Default::default(),Default::default(),V85Mode::Control).unwrap(); // new session, old B seed must not reconstruct a cache hit
        assert!(m.cached_b(seed.b,0).unwrap().is_none());
        assert!(!m.bases(&seed).unwrap().1);
        m.save_b(seed.b,b(0)).unwrap();
        let changed_header=IncompleteBlockHeader{timestamp:1,..Default::default()};
        m.bind(2<<32,bits-1,changed_header,Default::default(),V85Mode::Control).unwrap();
        assert!(m.cached_b(seed.b,0).unwrap().is_none());
        assert!(!m.bases(&seed).unwrap().1);
        m.save_b(seed.b,b(0)).unwrap();
        let changed_parent=BlockHeader{proof_commitment:[5;32],..Default::default()};
        m.bind(2<<32,bits-1,changed_header,changed_parent,V85Mode::Control).unwrap();
        assert!(m.cached_b(seed.b,0).unwrap().is_none());
        assert!(!m.bases(&seed).unwrap().1);
    }
}
