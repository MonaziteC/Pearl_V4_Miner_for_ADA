// Only this controller can create, dispatch, or retire leases. No worker
// reads the pool or commits credit. In staged mode up to two pairs may
// finish out of order; Book is still the only path to FIFO settlement.
use super::*;
use super::pipeline_state::{Book,Key,Stage,MAX_LEASES,STAGED_LEASES};
use super::pipeline_abba::Stamp;
use super::v86_cpu::{Windows as CpuMeter,Point as CpuPoint};
use std::sync::atomic::{AtomicBool,AtomicU64,Ordering};
use std::sync::mpsc::{Receiver,SyncSender,TryRecvError};

use super::thread_cpu87 as t87;
use super::thread_cpu87::Sample as ThreadCpu;
type CpuUs=Option<(u64,u64)>;

const POLL:Duration=Duration::from_millis(1);

// Only the explicit -next policy requires an extra negotiated capability.
// One admitted scan and at most one pending same-job Q; never a second scan.
#[derive(Clone,Copy)]
pub(super) enum HostFlow { StagedPair2V1, StagedPair2L4V1, StagedPair2L4IoV1, StagedPair2L4IoAbV1, StagedPair2L4IoAbNextV1, StagedPair2L4IoAbNextFrameV1, K2IoV1 }
impl HostFlow {
    pub(super) fn parse(s:&str)->Result<Self>{
        match s{
            "staged-pair2-v1"=>Ok(Self::StagedPair2V1),
            "staged-pair2-l4-v1"=>Ok(Self::StagedPair2L4V1),
            "staged-pair2-l4-io-v1"=>Ok(Self::StagedPair2L4IoV1),
            "staged-pair2-l4-io-ab-v1"=>Ok(Self::StagedPair2L4IoAbV1),
            "staged-pair2-l4-io-ab-next-v1"=>Ok(Self::StagedPair2L4IoAbNextV1),
            "staged-pair2-l4-io-ab-next-frame-v1"=>Ok(Self::StagedPair2L4IoAbNextFrameV1),
            "staged-pair2-l4-io-ab-next-k2-io-v1"=>Ok(Self::K2IoV1),
            _=>bail!("unsupported host flow"),
        }
    }
    fn name(self)->&'static str{
        match self{Self::StagedPair2V1=>"staged-pair2-v1",Self::StagedPair2L4V1=>"staged-pair2-l4-v1",Self::StagedPair2L4IoV1=>"staged-pair2-l4-io-v1",Self::StagedPair2L4IoAbV1=>"staged-pair2-l4-io-ab-v1",Self::StagedPair2L4IoAbNextV1=>"staged-pair2-l4-io-ab-next-v1",Self::StagedPair2L4IoAbNextFrameV1=>"staged-pair2-l4-io-ab-next-frame-v1",Self::K2IoV1=>"staged-pair2-l4-io-ab-next-k2-io-v1"}
    }
    pub(super) fn k2(self)->bool{matches!(self,Self::K2IoV1)}
    fn admit(self,gpu:&Gpu,cap:usize)->Result<()> {
        let (rev,backend)=gpu.active()?;
        let pin=gpu.contract.context("missing host-flow contract")?;
        ensure!(!matches!(self,Self::StagedPair2L4IoAbNextV1|Self::StagedPair2L4IoAbNextFrameV1)||pin.gates&NEXT_A_CAP!=0,
            "payload lacks the negotiated next-A window");
        ensure!(!matches!(self,Self::StagedPair2L4IoAbNextFrameV1)||pin.gates&SAMPLE_FRAME_CAP!=0,
            "payload lacks the negotiated J sample route");
        ensure!(!self.k2()||pin.gates==K2_GATES,"payload lacks exact K2 contract");
        ensure!(rev==83 && pin.gates&7==7 && backend=="SCAN32_4x2_V82_B_LUT_TRANSPOSE"
            && work::v86_has_avx2() && MAX_LEASES==3 && STAGED_LEASES==4
            && cap==match self{Self::StagedPair2V1=>MAX_LEASES,Self::StagedPair2L4V1|Self::StagedPair2L4IoV1|Self::StagedPair2L4IoAbV1|Self::StagedPair2L4IoAbNextV1|Self::StagedPair2L4IoAbNextFrameV1|Self::K2IoV1=>STAGED_LEASES},
            "staged host requires admitted V1/83, AVX2 and its exact lease depth");
        Ok(())
    }
}

#[derive(Default,Clone,Copy)] struct Span{a:u128,b:u128}
impl Span{
    fn begin(a:u128)->Self{Self{a,b:a}}
    fn end(&mut self,origin:Instant){self.b=origin.elapsed().as_micros();}
    fn us(self)->u128{self.b.saturating_sub(self.a)}
    fn intersection(self,other:Self)->u128{self.b.min(other.b).saturating_sub(self.a.max(other.a))}
}
#[derive(Default,Clone,Copy)] struct Timings{
    cpu:Span,quant:Span,scan:Span,verify:Span,sample:[u128;2],
    unbound:Span,verify_lane:usize,
    reserve_us:u128,gpu_dispatch_us:u128,verify_dispatch_us:u128,
    ahead_hit:bool,ahead_rng:u128,ahead_meta:u128,ahead_fused:bool,
    b_class:[work::V85Class;2],cache_entries:usize,cache_bytes:usize,
    prep_cpu:CpuUs,ahead_cpu:CpuUs,gpu_quant_cpu:CpuUs,gpu_scan_cpu:CpuUs,verify_cpu:CpuUs,
    sample_cpu:[CpuUs;2],engine_quant_cpu:CpuUs,engine_scan_cpu:CpuUs,
    verify_pair:work::V88PairPhases,verify_pair_wall:u128,verify_memo_us:u128,verify_log_us:u128,verify_hit_io_us:u128,
    watchdog_io:Option<IoPhases>,

}
// No dummy path and no optional file fallback for a K2 lease.
enum LeaseIo{Files(Scratch),K2}
impl LeaseIo{
    // Both the ordinary and proof/ACK progress paths reserve from the same flow.
    fn allocate(flow:Option<HostFlow>)->Result<Self>{
        if flow.is_some_and(HostFlow::k2){Ok(Self::K2)}else{Ok(Self::Files(Scratch::create()?))}
    }
    fn target(&self,seq:u32)->work::RequestTarget<'_>{
        match self{
            Self::Files(dir)=>work::RequestTarget::Files(&dir.0),
            Self::K2=>work::RequestTarget::K2(seq),
        }
    }
    fn path(&self)->Result<&Path>{
        match self{Self::Files(dir)=>Ok(&dir.0),Self::K2=>bail!("file access on a K2 lease")}
    }
}
struct Lease{key:Key,job:Job,io:LeaseIo,times:Timings,stamp:Stamp}
struct Prepared{lease:Lease,plan:work::PipelinePlan}
struct Scanned{lease:Lease,committed:work::Work,frame:Option<SampleFrame>}
struct Checked{lease:Lease,committed:work::Work,hits:Vec<u8>}
enum Event{Prepared(Prepared),Scanned(Scanned),Checked(Checked),Stale(Key,Stage),Fault(anyhow::Error)}
// Scheduling hints only. Neither disable switch is a lease or verification gate.
#[derive(Default)]
struct EcoSession{
    ready_epoch:AtomicU64,
    ahead_off:AtomicBool, ahead_attempts:AtomicU64, ahead_ok:AtomicU64, ahead_restore_failed:AtomicBool,
    verify_off:AtomicBool, verify_restore_failed:AtomicBool,
    verify_attempts:AtomicU64, verify_ok:AtomicU64,
}
#[derive(Default)] struct Live{epoch:Arc<AtomicU64>,generation:AtomicU64,quit:AtomicBool,eco:EcoSession}
impl Live{
    fn current(&self,k:Key)->bool{!self.quit.load(Ordering::Acquire)&&self.epoch.load(Ordering::Acquire)==k.epoch}
    fn candidate_current(&self,k:Key,stamp:Stamp)->bool{
        stamp.ahead&&self.current(k)&&self.generation.load(Ordering::Acquire)==stamp.generation
    }
    fn stop(&self){self.quit.store(true,Ordering::Release);self.epoch.store(0,Ordering::Release);self.generation.store(0,Ordering::Release);}
}
// The spare input is not a lease: no sequence ID, file, hash or device work exists yet.
fn one_use<T>(slot:&mut Option<(u64,u32,u64,T)>,epoch:u64,bits:u32,generation:u64)->Option<T>{
    slot.take().and_then(|(e,b,g,v)|if (epoch,bits,generation)==(e,b,g){Some(v)}else{None})
}
// One demand -> one unbound plane. This producer has no Work, proof,
// sequence authority, resident B cache, GPU handle or pool access.
type Spare=(u64,u32,u64,(work::UnboundA,CpuUs,Span,bool));
struct Ahead {
    request:SyncSender<(Key,Stamp,bool)>,
    reply:Receiver<Result<Option<Spare>>>,
    pending:bool,
}
fn ahead_worker(rx:Receiver<(Key,Stamp,bool)>,tx:SyncSender<Result<Option<Spare>>>,live:&Live,origin:Instant,framed:bool){
    let eco=&live.eco;
    while let Ok((k,stamp,offer))=rx.recv(){
        if live.quit.load(Ordering::Acquire){break;}
        let cpu=ThreadCpu::start(t87::sampled(k.seq.wrapping_add(1)));
        let mut span=Span::begin(origin.elapsed().as_micros());
        let keep=||live.candidate_current(k,stamp);
        let attempt=offer&&keep()&&eco.ready_epoch.load(Ordering::Acquire)==k.epoch
            &&!eco.ahead_off.load(Ordering::Acquire);
        let guard=if attempt{work::cpu_eco::ThreadEco::enable()}else{None};
        let accepted=guard.is_some();
        let input=if framed{work::prepare_unbound_a_j1(keep)}else{work::prepare_unbound_a(keep)};
        let restored=guard.map(work::cpu_eco::ThreadEco::restore);
        let r=input.map(|a|{
            span.end(origin); // ready: generation and explicit QoS restoration complete
            a.map(|a|(k.epoch,k.bits,stamp.generation,(a,cpu.stop().map(|p|p.us()),span,accepted)))
        });
        if attempt{
            let n=eco.ahead_attempts.fetch_add(1,Ordering::Relaxed)+1;
            if accepted{eco.ahead_ok.fetch_add(1,Ordering::Relaxed);}
            let reason=match restored{Some(true)=>"enabled",Some(false)=>"restore_failed",None=>"enable_failed"};
            if restored==Some(false){eco.ahead_restore_failed.store(true,Ordering::Release);}
            if restored!=Some(true){eco.ahead_off.store(true,Ordering::Release);}
            if n==1||restored!=Some(true){
                trace!("[ADA_ECO_A] demand_seq={} attempted={n} accepted={} status={reason}",k.seq,u8::from(accepted));
            }
        }
        let failed=r.is_err();
        if tx.send(r).is_err()||failed{break;}
    }
}
fn prepare_worker(mut cache:work::Resident,rx:Receiver<Lease>,tx:SyncSender<Event>,live:&Live,origin:Instant,mut stage:Option<Ahead>,framed:bool){
    // Only the bound producer can hold this one-entry memo. Never the
    // unbound RNG worker, the pipe, or either independent proof verifier.
    let mut basis:Option<(u64,u64,Job,work::PipelineBasis)>=None;
    let mut queued=None;
    let mut spare:Option<Spare>=None;
    let mut good_margins=0u8;
    loop{
        if let Some(a)=stage.as_mut().filter(|a|a.pending){
            // Only wait after the prior bound plan was handed to the controller.
            a.pending=false;
            match a.reply.recv().context("A producer closed").and_then(|r|r){
                Ok(v)=>spare=v,
                Err(e)=>{let _=tx.send(Event::Fault(e.context("staged A preparation")));break;}
            }
        }
        let received=if let Some(lease)=queued.take(){Ok(lease)}else if spare.is_none(){rx.recv()}else{
            // A spare must be destroyed even if an invalid/freshness update
            // prevents the controller from issuing another actual lease.
            match rx.recv_timeout(Duration::from_millis(4)){
                Ok(lease)=>Ok(lease),
                Err(mpsc::RecvTimeoutError::Timeout)=>{
                    if let Some((epoch,bits,generation,_))=spare.as_ref(){
                        let k=Key{seq:0,epoch:*epoch,bits:*bits};
                        if !live.candidate_current(k,Stamp{generation:*generation,ahead:true,refill:false}){spare=None;}
                    }
                    if live.quit.load(Ordering::Acquire){break;}
                    continue;
                }
                Err(mpsc::RecvTimeoutError::Disconnected)=>break,
            }
        };
        let Ok(mut lease)=received else{break;};
        if live.quit.load(Ordering::Acquire){break;}
        let k=lease.key;
        let stamp=lease.stamp;
        let can_use=live.candidate_current(k,stamp);
        let input=if can_use{one_use(&mut spare,k.epoch,k.bits,stamp.generation)}else{spare.take();None};
        let k2=cfg!(windows)&&matches!(&lease.io,LeaseIo::K2);
        if k2{
            if let Some((_,_,span,accepted))=&input{
                // Same origin as the reservation. Never take one_use success
                // as proof of spare time: reply.recv can itself have waited.
                let consume=origin.elapsed().as_micros();
                let reserve=lease.times.reserve_us;
                let margin=reserve.saturating_sub(span.b);
                let dispatch=consume.saturating_sub(reserve);
                let timely=margin>=1_000&&dispatch<1_000;
                good_margins=if timely{good_margins.saturating_add(1)}else{0};
                if *accepted&&!timely&&!live.eco.ahead_off.swap(true,Ordering::AcqRel){
                    trace!("[ADA_ECO_A] seq={} status=disabled reason=late ready_us={} reserve_us={reserve} consume_us={consume}",k.seq,span.b);
                }
                if k.seq&63==3{
                    trace!("[ADA_ECO_A_WINDOW] seq={} accepted={} ready_us={} reserve_us={reserve} consume_us={consume} work_us={}",k.seq,u8::from(*accepted),span.b,span.us());
                }
            }else{good_margins=0;}
        }
        if let Some(a)=stage.as_mut().filter(|_|can_use&&stamp.refill){
            // Refill under the *current* binding owner's exact metadata,
            // Merkle and noise work. one_use consumes or discards on change.
            if a.request.try_send((k,stamp,k2&&good_margins>=8)).is_err(){
                let _=tx.send(Event::Fault(anyhow::anyhow!("A producer refused its only request")));break;
            }
            a.pending=true;
        }
        let event=if !live.current(k){Event::Stale(k,Stage::Prepare)} else {
            lease.times.ahead_hit=input.is_some();
            let input=input.map(|(a,cpu,span,_)|{
                lease.times.unbound=span;
                lease.times.ahead_fused=a.fused;
                lease.times.ahead_rng=a.rng_us;lease.times.ahead_meta=a.meta_us;lease.times.ahead_cpu=cpu;a
            });
            let prep_cpu=ThreadCpu::start(t87::sampled(k.seq));
            lease.times.cpu=Span::begin(origin.elapsed().as_micros());
            let q=if framed&&can_use{
                let mut memo=basis.take().filter(|(epoch,generation,job,_)|
                    *epoch==k.epoch && *generation==stamp.generation && job.same(&lease.job))
                    .map(|(_,_,_,v)|v).unwrap_or_default();
                let result=work::pipeline_prepare_with_basis(lease.job.header,lease.job.parent,
                    lease.job.bits,lease.io.target(k.seq),&mut cache,input,Some(&mut memo));
                if result.is_ok()&&live.candidate_current(k,stamp){
                    basis=Some((k.epoch,stamp.generation,lease.job.clone(),memo));
                }
                result
            }else{
                basis=None;
                work::pipeline_prepare(lease.job.header,lease.job.parent,lease.job.bits,lease.io.target(k.seq),&mut cache,input)
            };
            lease.times.cpu.end(origin);
            lease.times.prep_cpu=prep_cpu.stop().map(|p|p.us());
            match q{
                Ok(plan) if live.current(k)=>Event::Prepared(Prepared{lease,plan}),
                Ok(_)=>Event::Stale(k,Stage::Prepare),
                Err(e)=>Event::Fault(e.context("pipeline CPU prepare")),
            }
        };
        let failed=matches!(&event,Event::Fault(_));
        let refill=matches!(&event,Event::Prepared(_))&&stamp.refill;
        if tx.send(event).is_err()||failed{break;}
        if stage.is_none()&&refill&&live.candidate_current(k,stamp){
            // Only spend spare CPU when this owner has no actual queued lease.
            // Keep the same CPU thread, random generator and exact metadata.
            match rx.try_recv(){
                Ok(next)=>queued=Some(next),
                Err(TryRecvError::Disconnected)=>break,
                Err(TryRecvError::Empty)=>{
                    let cpu=ThreadCpu::start(t87::sampled(k.seq.wrapping_add(1)));
                    match work::prepare_unbound_a(||live.candidate_current(k,stamp)){
                    Ok(Some(a))=>spare=Some((k.epoch,k.bits,stamp.generation,(a,cpu.stop().map(|p|p.us()),Span::default(),false))),
                    Ok(None)=>{},
                    Err(e)=>{let _=tx.send(Event::Fault(e.context("pipeline speculative exact A preparation")));break;}
                    }
                },
            }
        }
    }
}
fn gpu_one(gpu:&mut Gpu,mut item:Prepared,b_seed:&mut Option<work::DeviceBIdentity>,live:&Live,origin:Instant,meter:&CpuMeter)->Result<Event>{
    let k=item.lease.key;
    if !live.current(k){return Ok(Event::Stale(k,Stage::Gpu));}
    gpu.watchdog_active=false; // Measured incumbent: original temporary I/O watchdog.
    let measured=t87::sampled(k.seq);
    gpu.io_phases=measured.then(IoPhases::default);
    let quant_cpu=ThreadCpu::start(measured);
    let engine_quant=if measured{meter.engine_snapshot()}else{None};
    item.lease.times.quant=Span::begin(origin.elapsed().as_micros());
    // Finish Q and F before declaring B reusable; if we must cancel after F,
    // D releases exactly the A/lease. The separately resident B stays valid.
    let (committed,seed)=item.plan.quantize(b_seed.as_ref(),|m,raw,no,meta|gpu.quant(k.seq,m,raw,no,meta,false),|msg|trace!("{msg}"))?;
    gpu.stage('F',k.seq)?;
    *b_seed=Some(seed);
    item.lease.times.quant.end(origin);
    item.lease.times.gpu_quant_cpu=quant_cpu.stop().map(|p|p.us());
    item.lease.times.engine_quant_cpu=engine_quant.and_then(|p|meter.engine_snapshot()?.us_since(p));
    if !live.current(k){gpu.stage('D',k.seq)?;return Ok(Event::Stale(k,Stage::Gpu));}
    let scan_cpu=ThreadCpu::start(measured);
    let engine_scan=if measured{meter.engine_snapshot()}else{None};
    item.lease.times.scan=Span::begin(origin.elapsed().as_micros());
    gpu.scan(k.seq,item.lease.io.path()?,false)?;
    item.lease.times.scan.end(origin);
    item.lease.times.gpu_scan_cpu=scan_cpu.stop().map(|p|p.us());
    item.lease.times.engine_scan_cpu=engine_scan.and_then(|p|meter.engine_snapshot()?.us_since(p));
    item.lease.times.watchdog_io=gpu.io_phases.take();
    // The producer owns the files until the B receipt. Once B succeeds it
    // already retired the resident GPU sequence; never send D after B.
    Ok(Event::Scanned(Scanned{lease:item.lease,committed,frame:None}))
}
fn gpu_worker(mut gpu:Gpu,mut b_seed:Option<work::DeviceBIdentity>,rx:Receiver<Prepared>,tx:SyncSender<Event>,live:&Live,origin:Instant,meter:&CpuMeter){
    while let Ok(item)=rx.recv(){
        if live.quit.load(Ordering::Acquire){break;}
        let e=gpu_one(&mut gpu,item,&mut b_seed,live,origin,meter).unwrap_or_else(|e|Event::Fault(e.context("pipeline GPU owner")));
        let failed=matches!(&e,Event::Fault(_));
        if tx.send(e).is_err()||failed{break;}
    }
}
// The following owns a single pipe and the same FIFO of prepared leases.
// Read one prepared candidate only after the child reports enqueue. Unknown
// or different work is held for the next ordinary Q, never skipped/reordered.
enum NextItem{
    Fresh(Prepared),
    Quantized(Lease,work::Work,work::DeviceBIdentity),
}
fn gpu_window(mut gpu:Gpu,mut resident:Option<work::DeviceBIdentity>,rx:Receiver<Prepared>,
    tx:&SyncSender<Event>,live:&Live,origin:Instant,meter:&CpuMeter,framed:bool,k2:bool)->Result<()>{
    let pool=if framed{Some(SamplePool::new()?)}else{None};
    let mut waiting=None;
    loop{
        let item=match waiting.take(){
            Some(v)=>v,None=>match rx.recv(){Ok(v)=>NextItem::Fresh(v),Err(_)=>break},
        };
        if live.quit.load(Ordering::Acquire){break;}
        let key=match &item{NextItem::Fresh(p)=>p.lease.key,NextItem::Quantized(l,..)=>l.key};
        let measured=t87::sampled(key.seq);
        gpu.watchdog_active=false;
        gpu.io_phases=measured.then(IoPhases::default);
        let quant_cpu=ThreadCpu::start(measured);
        let engine_quant=if measured{meter.engine_snapshot()}else{None};
        let begin=origin.elapsed().as_micros();
        let (mut lease,committed,seed,early)=match item{
            NextItem::Fresh(p)=>{
                if !live.current(key){
                    if tx.send(Event::Stale(key,Stage::Gpu)).is_err(){break;}
                    continue;
                }
                let (w,b)=p.plan.quantize(resident.as_ref(),|m,raw,no,meta|gpu.quant(key.seq,m,raw,no,meta,false),|msg|trace!("{msg}"))?;
                (p.lease,w,b,false)
            }
            NextItem::Quantized(l,w,b)=>(l,w,b,true),
        };
        // The invited Q is already acknowledged but not bound. No other Q
        // or F can intervene: only the previous scan receipt and its P0.
        lease.times.quant=Span::begin(begin);
        gpu.stage('F',key.seq)?;
        resident=Some(seed);
        lease.times.quant.end(origin);
        lease.times.gpu_quant_cpu=quant_cpu.stop().map(|p|p.us());
        lease.times.engine_quant_cpu=engine_quant.and_then(|p|meter.engine_snapshot()?.us_since(p));
        if !live.current(key){
            gpu.stage('D',key.seq)?;
            if tx.send(Event::Stale(key,Stage::Gpu)).is_err(){break;}
            continue;
        }
        let scan_cpu=ThreadCpu::start(measured);
        let engine_scan=if measured{meter.engine_snapshot()}else{None};
        lease.times.scan=Span::begin(origin.elapsed().as_micros());
        let deadline=Instant::now()+Duration::from_millis(7);
        let mut invited=false;
        let mut offer=|w:&mut ChildStdin,r:&mut BufReader<ChildStdout>|->Result<u32>{
            let skip=|out:&mut ChildStdin|->Result<u32>{writeln!(out,"N {}",key.seq)?;out.flush()?;Ok(0)};
            if !live.current(key){return skip(w);}
            let Some(left)=deadline.checked_duration_since(Instant::now()) else{return skip(w)};
            let Ok(p)=rx.recv_timeout(left)else{return skip(w)};
            let k=p.lease.key;
            ensure!(k.seq>key.seq,"non-increasing GPU queue");
            if Instant::now()>=deadline||k.epoch!=key.epoch||k.bits!=key.bits||
                p.lease.stamp.generation!=lease.stamp.generation||!p.lease.job.same(&lease.job)||
                !p.plan.matches_resident_b(resident.as_ref().context("no active B")?)||
                !live.candidate_current(k,p.lease.stamp){
                waiting=Some(NextItem::Fresh(p));return skip(w);
            }
            let t0=origin.elapsed().as_micros();
            let mut sent=false;
            let mut wire_us=None;
            let (work,seed)=p.plan.quantize(resident.as_ref(),|m,raw,no,meta|{
                ensure!(!sent&&m==1600,"only one A allowed per window");
                let bytes:Vec<_>=meta.iter().flat_map(|r|r.iter().flat_map(|x|x.to_le_bytes())).collect();
                sent=true;
                Gpu::write_quant(w,r,k.seq,m,raw,no,&bytes,false)
            },|msg|{
                // This callback is local to PipelinePlan::quantize. Keep
                // unexpected messages intact rather than suppressing errors.
                if k2&&msg.starts_with("[ADA_PREP] merkle_rng_us=")&&msg.ends_with(" reused_B=1"){
                    wire_us=msg.split_ascii_whitespace().nth(3)
                        .and_then(|s|s.strip_prefix("quant_cuda_wire_us="))
                        .and_then(|s|s.parse::<u128>().ok());
                    if wire_us.is_some(){return;}
                }
                trace!("{msg}");
            })?;
            ensure!(sent,"missing nested Q");
            let t1=origin.elapsed().as_micros();
            if k2{
                invited=true;
                trace!("[KQ2] {} {} {} {} {t0} {t1} {}",key.epoch,key.seq,k.seq,u8::from(early),wire_us.map_or(-1,|n|n as i128));
            }else{
                trace!("[ADA_NEXT_Q_TIME] parent={} seq={} begin_us={t0} done_us={t1} scope=inside_parent_scan_wall",key.seq,k.seq);
            }
            waiting=Some(NextItem::Quantized(p.lease,work,seed));
            Ok(k.seq)
        };
        let request=match (&lease.io,k2){
            (LeaseIo::Files(dir),false)=>ScanInput::Files(&dir.0),
            (LeaseIo::K2,true)=>ScanInput::K2(committed.k2_request(key.seq)?),
            _=>bail!("wrong request transport for GPU owner"),
        };
        let frame=gpu.scan_with(key.seq,request,false,Some(&mut offer),pool.as_ref())?;
        lease.times.scan.end(origin);
        lease.times.gpu_scan_cpu=scan_cpu.stop().map(|p|p.us());
        lease.times.engine_scan_cpu=engine_scan.and_then(|p|meter.engine_snapshot()?.us_since(p));
        lease.times.watchdog_io=gpu.io_phases.take();
        if k2{
            if !invited{trace!("[KQ2] {} {} 0 {} 0 0 0",key.epoch,key.seq,u8::from(early));}
        }else{
            trace!("[ADA_NEXT_STAGE] seq={} q_already_counted_in_parent_scan={}",key.seq,u8::from(early));
        }
        if tx.send(Event::Scanned(Scanned{lease,committed,frame})).is_err(){break;}
    }
    Ok(())
}
// One immutable generation per authenticated identity, not one cold B320
// per lane. Never rebind a live memo; old pairs retain their own Arc.
struct PairTask{scan:Scanned,shared:Option<Arc<work::SampleMemo>>,eco_offer:bool}
struct PairQueue{
    tx:SyncSender<PairTask>, staged:bool, clean:Option<(Key,u8)>,
    epoch:Option<(u64,u64,Job,Arc<work::SampleMemo>)>,
}
impl PairQueue{
    fn adjacent(&self,k:Key)->Option<u8>{
        self.clean.and_then(|(prev,n)|(prev.epoch==k.epoch&&prev.bits==k.bits&&
            prev.seq.checked_add(1)==Some(k.seq)).then_some(n))
    }
    fn observe(&mut self,k:Key,clean:bool,live:&Live){
        let n=if clean{self.adjacent(k).unwrap_or(0).saturating_add(1)}else{0};
        self.clean=clean.then_some((k,n));
        live.eco.ready_epoch.store(if n>=64{k.epoch}else{0},Ordering::Release);
    }
    fn enqueue(&mut self,mut scan:Scanned)->Result<()> {
        let shared=if self.staged{
            let begin=Instant::now();
            let k=scan.lease.key;
            let generation=scan.lease.stamp.generation;
            ensure!(k.bits==scan.lease.job.bits,"verify target mismatch");
            if let Some((last,_,_,_))=&self.epoch{ensure!(k.epoch>=*last,"verify epoch regression");}
            if self.epoch.as_ref().is_none_or(|p|p.0!=k.epoch){
                let mut memo=work::SampleMemo::default();
                memo.bind(k.epoch,k.bits,scan.lease.job.header,scan.lease.job.parent,work::V85Mode::Expanded)?;
                self.epoch=Some((k.epoch,generation,scan.lease.job.clone(),Arc::new(memo)));
            }
            let (_,g,job,memo)=self.epoch.as_ref().context("missing pair identity")?;
            ensure!(*g==generation&&job.same(&scan.lease.job),"inconsistent B320 generation");
            scan.lease.times.verify_memo_us=begin.elapsed().as_micros();
            Some(memo.clone())
        }else{None};
        // The immediately preceding lease must already have settled clean.
        // A hit can only veto the hint, never bypass either verifier.
        let eco_offer=cfg!(windows)&&self.adjacent(scan.lease.key).is_some_and(|n|n>=128)
            &&scan.frame.as_ref().and_then(|f|f.k2.as_ref()).is_some_and(|t|t.hits.is_empty());
        self.tx.try_send(PairTask{scan,shared,eco_offer}).map_err(|_|anyhow::anyhow!("verifier lease mailbox unexpectedly full or closed"))
    }
}
fn verify_worker(idx:u32,lane:usize,io_fork:bool,cold_split:bool,framed:bool,k2:bool,rx:Arc<Mutex<Receiver<PairTask>>>,tx:SyncSender<Event>,live:&Live,origin:Instant)->Result<()>{
    let mut local=work::SampleMemo::default();
    let mut input=(!framed).then(work::V89SampleBuffers::default);
    loop{
        // Never hold the dequeue mutex while verifying, opening files,
        // publishing B, sending completion, or waiting for another worker.
        let task={rx.lock().map_err(|_|anyhow::anyhow!("pair queue poisoned"))?.recv()};
        let Ok(PairTask{scan:Scanned{mut lease,committed,mut frame},shared,eco_offer})=task else{break;};
        ensure!(frame.is_some()==framed && matches!(&lease.io,LeaseIo::K2)==k2 &&
            frame.as_ref().is_none_or(|p|io_fork && p.seq==lease.key.seq && p.k2.is_some()==k2),
            "wrong sample owner or transport");
        lease.times.verify_lane=lane;
        if live.quit.load(Ordering::Acquire){break;}
        if !live.current(lease.key){
            drop(frame);
            if tx.send(Event::Stale(lease.key,Stage::Verify)).is_err(){break;}
            continue;
        }
        let measured=t87::sampled(lease.key.seq);
        let verify_cpu=ThreadCpu::start(measured);
        lease.times.verify=Span::begin(origin.elapsed().as_micros());
        let r=(||->Result<Checked>{
            let memo=if let Some(m)=shared.as_deref(){m}else{
                let begin=Instant::now();
                local.bind(lease.key.epoch,lease.job.bits,lease.job.header,lease.job.parent,work::V85Mode::Expanded)?;
                lease.times.verify_memo_us=begin.elapsed().as_micros();
                &local
            };
            let pair_start=Instant::now();
            let eco=&live.eco;
            let mut active=false;
            // Record the owner framing for all pairs so a rare delay is not
            // hidden by the 1-in-8 coarse CPU sample. No data inside either
            // numerical verifier is serialized for this telemetry.
            let (v,cpus,pair)=if io_fork{
                ensure!(shared.is_some(),"forked verifier has no bound generation");
                let source=match (frame.as_ref(),input.as_mut()){
                    (Some(p),None)=>work::PairInput::Direct(&p.records,&p.strips),
                    (None,Some(reader))=>work::PairInput::Files(lease.io.path()?,reader),
                    _=>bail!("missing or ambiguous GPU sample source"),
                };
                if k2&&eco_offer&&!eco.verify_off.load(Ordering::Acquire)
                    &&origin.elapsed().as_micros().saturating_sub(lease.times.scan.b)<7_000{
                    committed.check_pipeline_pair_io_eco(source,memo,measured,fixed_pair_gate,cold_split,
                        true,&eco.verify_off,&mut active,&eco.verify_restore_failed)?
                }else{committed.check_pipeline_pair_io_v1(source,memo,measured,fixed_pair_gate,cold_split)?}
            }else{committed.check_pipeline_pair_v89(lease.io.path()?,memo,work::V86Mode::Fast,measured,true,input.as_mut().context("missing legacy sample input")?)?};
            // Move, never clone, the validated hit vector. Return strip storage
            // before any notification can make the corresponding ticket reusable.
            let tail=frame.as_mut().and_then(|p|p.k2.take());
            drop(frame);
            fixed_pair_gate(&v)?;
            lease.times.verify_pair_wall=pair_start.elapsed().as_micros();
            lease.times.verify_pair=pair;
            let verbose=!k2||lease.key.seq&63==3;
            if k2{
                trace!("[KV2] {} {} {lane} {} {} {} {} {}",lease.key.epoch,lease.key.seq,
                    lease.times.verify_pair_wall,v[0].whole_us,v[1].whole_us,v[0].b_class.name(),v[1].b_class.name());
                if lease.times.verify_pair_wall>=12_000{
                    trace!("[KX2] {} {} {} {} {} {} {} {}",lease.key.epoch,lease.key.seq,u8::from(v[1].a_on_owner),
                        v[1].a_wait_us,v[1].a_rank32_quant_us,v[1].b_rank32_quant_us,v[1].split_overlap_us,pair.compare_pair_us);
                }
            }
            if verbose&&io_fork{
                trace!("[ADA_HOST_FLOW_IO] epoch={} seq={} lane={lane} read_begin_us={} read_end_us={} math_begin_us={:?} math_end_us={:?} compare_pair_us={} pair_wall_us={} timebase=pair_relative",
                    lease.key.epoch,lease.key.seq,pair.io_begin_us,pair.io_begin_us+pair.read_us,pair.worker_begin,pair.worker_end,pair.compare_pair_us,lease.times.verify_pair_wall);
            }
            if verbose&&cold_split{
                trace!("[ADA_HOST_FLOW_COLD] epoch={} seq={} lane={lane} random_hit={} a_on_owner={} a_worker_wait_us={} a_wall_us={} b_wall_us={} split_overlap_us={}",
                    lease.key.epoch,lease.key.seq,u8::from(v[1].b_hit),u8::from(v[1].a_on_owner),v[1].a_wait_us,v[1].a_rank32_quant_us,v[1].b_rank32_quant_us,v[1].split_overlap_us);
            }
            let log_start=Instant::now();
            lease.times.sample_cpu=cpus;
            lease.times.sample=v.map(|s|s.whole_us);
            lease.times.b_class=v.map(|s|s.b_class);
            (lease.times.cache_entries,lease.times.cache_bytes)=memo.occupancy()?;
            if verbose{
                for (i,s) in v.into_iter().enumerate(){
                    if measured && s.phase_cpu.iter().any(Option::is_some) {
                        trace!("[ADA_V92_VERIFY_CPU] epoch={} seq={} sample={} unit=us user_kernel_pairs=1 proof={:?} a_quant={:?} b_quant={:?} replay={:?} fold={:?}",
                            lease.key.epoch,lease.key.seq,i,s.phase_cpu[0],s.phase_cpu[1],s.phase_cpu[2],s.phase_cpu[3],s.phase_cpu[4]);
                    }
                    trace!("[ADA_V84_VERIFY] epoch={} seq={} sample={} proof_us={} seed_us={} factors_us={} a_rank32_quant_us={} b_rank32_quant_us={} replay_us={} fold_ticket_us={} compare_us={} basis_hit={} b_hit={} total_us={} rank32_us={} rank32_calls={} rank32_native={} rank32_mode={:?}",
                        lease.key.epoch,lease.key.seq,i,s.proof_us,s.seed_us,s.factors_us,
                        s.a_rank32_quant_us,s.b_rank32_quant_us,s.replay_us,s.fold_ticket_us,
                        s.compare_us,u8::from(s.basis_hit),u8::from(s.b_hit),s.whole_us,s.rank_us,s.rank_calls,s.rank_fast,work::V86Mode::Fast);
                }
            }
            lease.times.verify_log_us=log_start.elapsed().as_micros();
            let hit_start=Instant::now();
            let hits=match (&lease.io,tail){
                (LeaseIo::K2,Some(packet))=>packet.hits,
                (LeaseIo::Files(dir),None)=>{
                    let bytes=hit_file(&dir.0,idx)?;
                    lease.times.verify_hit_io_us=hit_start.elapsed().as_micros();
                    bytes
                }
                _=>bail!("missing or ambiguous hit transport"),
            };
            lease.times.verify.end(origin);
            lease.times.verify_cpu=verify_cpu.stop().map(|p|p.us());
            if active{
                let n=eco.verify_attempts.fetch_add(1,Ordering::Relaxed)+1;
                let wall=lease.times.verify.b.saturating_sub(lease.times.scan.b);
                let reason=if eco.verify_restore_failed.load(Ordering::Acquire){"restore_failed"}
                    else if eco.verify_off.load(Ordering::Acquire){"enable_failed"}
                    else{
                        eco.verify_ok.fetch_add(1,Ordering::Relaxed);
                        if wall>=7_000{eco.verify_off.store(true,Ordering::Release);"deadline"}else{"enabled"}
                    };
                if n==1||reason!="enabled"{
                    trace!("[ADA_ECO_V] seq={} attempted={n} status={reason} scan_to_verified_us={wall}",lease.key.seq);
                }
            }
            Ok(Checked{lease,committed,hits})
        })();
        // A verification that *ran* and disagreed is fatal even if a newer
        // job has arrived. Never turn a bad sample into a stale success.
        let checked=r.context("pipeline official verification")?;
        if tx.send(Event::Checked(checked)).is_err(){break;}
    }
    Ok(())
}
fn current(wire:&Wire,lease:&Lease,ready:bool)->bool{
    wire.current.as_ref().is_some_and(|job|lease.key.current(wire.epoch,job.bits,ready)&&job.same(&lease.job))
}
fn on_event(e:Event,book:&mut Book<Checked>,gpu:&SyncSender<Prepared>,verify:&mut PairQueue,wire:&Wire,ready:bool,stats:&mut Stats,origin:Instant)->Result<()>{
    match e{
        Event::Prepared(mut p)=>{
            let k=p.lease.key;
            if current(wire,&p.lease,ready){
                ensure!(book.transition(k,Stage::Prepare,Stage::Gpu),"invalid prepared lease state");
                p.lease.times.gpu_dispatch_us=origin.elapsed().as_micros();
                gpu.try_send(p).map_err(|_|anyhow::anyhow!("GPU lease mailbox unexpectedly full or closed"))?;
            }else{stale(k,Stage::Prepare,book,stats)?;}
        }
        Event::Scanned(mut p)=>{
            let k=p.lease.key;
            if current(wire,&p.lease,ready){
                ensure!(book.transition(k,Stage::Gpu,Stage::Verify),"invalid scanned lease state");
                p.lease.times.verify_dispatch_us=origin.elapsed().as_micros();
                verify.enqueue(p)?;
            }else{drop(p.frame);stale(k,Stage::Gpu,book,stats)?;}
        }
        Event::Checked(p)=>{
            let k=p.lease.key;
            ensure!(book.complete(k,Stage::Verify,Some(p)),"invalid verified lease state");
        }
        Event::Stale(k,stage)=>stale(k,stage,book,stats)?,
        Event::Fault(e)=>return Err(e),
    }
    Ok(())
}
fn stale(k:Key,stage:Stage,book:&mut Book<Checked>,stats:&mut Stats)->Result<()>{
    ensure!(book.complete(k,stage,None),"invalid discarded lease state");
    stats.stale_jobs+=1;
    trace!("[ADA_STALE] epoch={} seq={} stage={stage:?} credited=0",k.epoch,k.seq);
    Ok(())
}
fn has_time(s:&Settings,start:Instant)->bool{
    !ui::stopping()&&(s.seconds==0||start.elapsed()<Duration::from_secs(s.seconds))
}
fn make_cpu_point(m:&CpuMeter,k:Key,credit:u64,end:u128)->Option<CpuPoint>{
    Some(CpuPoint{job:(k.epoch,k.bits),credit,elapsed_us:end,ticks:m.snapshot()?})
}
// The first two independent live admission samples have already compared
// the native Rank32 path to canonical results. Each resident sample still
// needs its own live dispatch receipt beyond the official strip/ticket match.
fn fixed_pair_gate(v:&[work::SampleTimes;2])->Result<()> {
    ensure!(v.iter().all(|s|{
        let calls=1+u32::from(!s.b_hit); // A is fresh; an authenticated B hit can skip Rank32 B.
        !s.rank_rejected&&s.rank_calls==calls&&s.rank_fast==calls
    }), "fixed V92: expected native AVX2 for both official samples; no credit");
    Ok(())
}
// A pending hit remains on settle's stack. At most three additional live
// leases exist. Fully verified, hit-free successors can release their heavy
// owners, but NOT their FIFO credit. Never retain Work, hits, proof, Scratch
// or sample boxes in this queue. Stop retiring at another hit or at capacity.
const CREDIT_CAP:usize=256;
const CREDIT_BATCH:usize=8;
const _:()=assert!(CREDIT_BATCH>0&&CREDIT_BATCH<=CREDIT_CAP);
struct LightCredit{key:Key,job:Job,times:Timings,retired_us:u128}
const _:()=assert!(std::mem::size_of::<LightCredit>()<=3072);
type Held=std::collections::VecDeque<LightCredit>;
fn progress_tick(s:&Settings,wire:&mut Wire,stats:&mut Stats,ready:bool,start:Instant,
    live:&Live,parent:Key,book:&mut Book<Checked>,gt:&SyncSender<Prepared>,vt:&mut PairQueue,
    pt:&SyncSender<Lease>,er:&Receiver<Event>,pending:&mut Option<Event>,
    seq:&mut u32,held:&mut Held)->Result<()>{
    ensure!(!live.quit.load(Ordering::Acquire),"verification stopped during submit");
    if !has_time(s,start){thread::sleep(POLL);return Ok(());}
    if let Some(e)=pending.take(){on_event(e,book,gt,vt,wire,ready,stats,start)?;}
    for _ in 0..3*book.capacity(){
        match er.try_recv(){
            Ok(e)=>on_event(e,book,gt,vt,wire,ready,stats,start)?,
            Err(TryRecvError::Empty)=>break,
            Err(TryRecvError::Disconnected)=>bail!("pipeline workers disconnected during submit"),
        }
    }
    ensure!(!live.quit.load(Ordering::Acquire),"verification stopped during dispatch");
    if ready&&held.len()<CREDIT_CAP&&has_time(s,start){
        if let Some(k)=book.ready(){
            let hit=book.ready_payload().is_some_and(|p|!p.hits.is_empty());
            if !hit{
                let (actual,p)=book.retire().context("missing deferred FIFO head")?;
                ensure!(actual==k&&actual.seq>parent.seq&&held.back().is_none_or(|c|c.key.seq<actual.seq),
                    "invalid deferred FIFO order");
                if let Some(p)=p{
                    ensure!(p.lease.key==k && p.hits.is_empty(),"invalid deferred identity");
                    if current(wire,&p.lease,true){
                        let retired_us=start.elapsed().as_micros();
                        held.push_back(LightCredit{key:k,job:p.lease.job,times:p.lease.times,retired_us});
                        stats.computed(true);
                        let phase=if wire.awaiting.is_some(){"ack"}else{"proof"};
                        trace!("[ADA_SUBMIT_DEFER] phase={phase} parent={} epoch={} seq={} queued={} retire_us={retired_us} credited=0",
                            parent.seq,k.epoch,k.seq,held.len());
                    }else{
                        stats.stale_jobs+=1;
                        trace!("[ADA_STALE] epoch={} seq={} stage=submit_retire credited=0",k.epoch,k.seq);
                    }
                }
            }
        }
        // Count the current hit reservation, even though it has been taken
        // from Book. No grant on partial/flood, timeout, quit or a full queue.
        if held.len()<CREDIT_CAP&&book.len()+1<book.capacity()&&has_time(s,start)&&
            !live.quit.load(Ordering::Acquire){
            if let Some(job)=wire.current.clone(){
                *seq=seq.checked_add(1).context("worker sequence overflow")?;
                let key=Key{seq:*seq,epoch:wire.epoch,bits:job.bits};
                let io=LeaseIo::allocate(s.host_flow)?;
                ensure!(book.reserve(key),"submit lease cap or monotonicity violated");
                let times=Timings{reserve_us:start.elapsed().as_micros(),..Timings::default()};
                pt.try_send(Lease{key,job,io,times,stamp:Stamp{generation:u64::MAX,ahead:true,refill:true}})
                    .map_err(|_|anyhow::anyhow!("CPU lease mailbox closed during submit"))?;
            }
        }
    }
    match er.recv_timeout(POLL){
        // A callback can be the last one before proof join or ACK. Never
        // postpone a known fault. Other events need a fresh wire snapshot.
        Ok(Event::Fault(e))=>return Err(e),
        Ok(e)=>{
            ensure!(pending.is_none(),"submit callback already has an undelivered event");
            *pending=Some(e);
        }
        Err(mpsc::RecvTimeoutError::Timeout)=>{},
        Err(mpsc::RecvTimeoutError::Disconnected)=>bail!("workers disconnected while settling"),
    }
    Ok(())
}
fn flush_held(held:&mut Held,s:&Settings,wire:&mut Wire,stats:&mut Stats,live:&Live,start:Instant)->Result<()>{
    // Bounded per tick: events and pool frames continue to make progress.
    for _ in 0..CREDIT_BATCH{
        if held.is_empty()||!has_time(s,start)||!wire.ready()?{break;}
        ensure!(!live.quit.load(Ordering::Acquire),"verification stopped before deferred credit");
        let Some(LightCredit{key:k,job,times:t,retired_us})=held.pop_front() else{break;};
        let now=wire.current.as_ref();
        let credited=now.is_some_and(|j|k.current(wire.epoch,j.bits,true)&&j.same(&job));
        if credited{
            if !has_time(s,start){return Ok(());}
            credit(stats,k.epoch,k.seq,0,GroupWall{prepare_us:t.cpu.us()+t.quant.us(),
                gpu_batch_us:t.scan.us(),verify_samples_us:t.verify.us()},0,0,&live.quit)?;
        }else{
            stats.stale_jobs+=1;
            trace!("[ADA_STALE] epoch={} seq={} stage=submit_revalidate credited=0",k.epoch,k.seq);
        }
        timeline(k,t,retired_us,start.elapsed().as_micros(),credited,true,s.host_flow.is_some_and(HostFlow::k2));
    }
    if held.is_empty(){stats.settlement(false);}
    Ok(())
}
fn timeline(k:Key,t:Timings,retired_us:u128,settled_us:u128,credited:bool,ahead:bool,k2:bool){
    if k2{
        trace!("[KT2] {} {} {} {} {} {} {} {} {} {} {} {} {} {retired_us} {settled_us} {} {}",
            k.epoch,k.seq,t.reserve_us,t.cpu.a,t.cpu.b,t.gpu_dispatch_us,t.quant.a,t.quant.b,
            t.scan.a,t.scan.b,t.verify_dispatch_us,t.verify.a,t.verify.b,u8::from(credited),u8::from(t.ahead_hit));
        return;
    }
    let (rng_phase,meta_phase)=if t.ahead_fused{
        ("ahead_rng_stats_us","ahead_meta_finish_us")
    }else{("ahead_rng_us","ahead_meta_us")};
    trace!("[ADA_PIPELINE_TIMELINE] epoch={} seq={} reserved_us={} cpu_begin_us={} cpu_end_us={} gpu_handoff_us={} gpu_begin_us={} quant_done_us={} scan_begin_us={} gpu_done_us={} verify_handoff_us={} verify_begin_us={} verify_done_us={} retire_us={retired_us} settle_done_us={settled_us} credited={} timebase=host_session ahead={} ahead_hit={} {rng_phase}={} {meta_phase}={} b_cache_mode=Expanded b_cache_fixed={} b_cache_random={} b_cache_entries={} b_cache_bytes={}",
        k.epoch,k.seq,t.reserve_us,t.cpu.a,t.cpu.b,t.gpu_dispatch_us,t.quant.a,t.quant.b,t.scan.a,t.scan.b,t.verify_dispatch_us,t.verify.a,t.verify.b,u8::from(credited),u8::from(ahead),u8::from(t.ahead_hit),t.ahead_rng,t.ahead_meta,t.b_class[0].name(),t.b_class[1].name(),t.cache_entries,t.cache_bytes);
}
pub(super) fn run(s:&Settings,wire:&mut Wire,stats:&mut Stats,start:Instant,gpu:Gpu,mut cache:work::Resident,
    mut seq:u32,mut next_send:Option<Instant>)->Result<()>{
    let (revision,backend)=gpu.active()?;
    let backend=backend.to_owned();
    let mut book=match s.host_flow{
        Some(HostFlow::StagedPair2L4V1|HostFlow::StagedPair2L4IoV1|HostFlow::StagedPair2L4IoAbV1|HostFlow::StagedPair2L4IoAbNextV1|HostFlow::StagedPair2L4IoAbNextFrameV1|HostFlow::K2IoV1)=>Book::staged_four(seq),
        _=>Book::new(seq),
    };
    // A fourth host lease is *not* an additional outstanding GPU request.
    let cap=book.capacity();
    let event_cap=3*cap;
    let b_seed=cache.take_pipeline_b();
    let live=Live::default();
    let child=gpu.child.clone();
    let cpu_meter=child.lock().map(|c|CpuMeter::attach(&c)).unwrap_or_default();
    let meter_ok=cpu_meter.snapshot().is_some();
    ensure!(revision==83&&backend=="SCAN32_4x2_V82_B_LUT_TRANSPOSE",
        "fixed V92 requires admitted V82 backend, payload ABI revision 83");
    ensure!(work::v86_has_avx2(),"fixed V92 requires AVX2; refusing a scalar fallback");
    let staged=s.host_flow.is_some();
    if let Some(flow)=s.host_flow{flow.admit(&gpu,cap)?;}
    const AHEAD:Stamp=Stamp{generation:u64::MAX,ahead:true,refill:true};
    live.generation.store(AHEAD.generation,Ordering::Release);
    trace!("[ADA_HOST_FIXED] ahead=1 rank32=avx2 watchdog=temporary timing_abba=0 official_samples=2 b_cache_slots=320 b_cache_mode=Expanded qualification=canonical_both_A_and_B");
    wire.pipeline_epoch=Some(live.epoch.clone());
    let result=thread::scope(|scope|->Result<()>{
        let (pt,pr)=mpsc::sync_channel(cap);
        let (gt,gr)=mpsc::sync_channel(cap);
        let (pair_tx,pair_rx)=mpsc::sync_channel(cap);
        let mut vt=PairQueue{tx:pair_tx,staged,epoch:None,clean:None};
        let vr=Arc::new(Mutex::new(pair_rx));
        let (et,er)=mpsc::sync_channel(event_cap);
        let gate=&live;
        let tx=et.clone();
        let k2=s.host_flow.is_some_and(HostFlow::k2);
        let framed=k2||matches!(s.host_flow,Some(HostFlow::StagedPair2L4IoAbNextFrameV1));
        let ahead=if staged{
            let (request,requests)=mpsc::sync_channel(1);
            let (replies,reply)=mpsc::sync_channel(1);
            scope.spawn(move||ahead_worker(requests,replies,gate,start,framed));
            Some(Ahead{request,reply,pending:false})
        }else{None};
        scope.spawn(move||prepare_worker(cache,pr,tx,gate,start,ahead,framed));
        let tx=et.clone();
        let meter=&cpu_meter;
        let window=framed||matches!(s.host_flow,Some(HostFlow::StagedPair2L4IoAbNextV1));
        scope.spawn(move||if window{
            let outcome=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||
                gpu_window(gpu,b_seed,gr,&tx,gate,start,meter,framed,k2)))
                .unwrap_or_else(|_|Err(anyhow::anyhow!("next A owner panic")));
            if let Err(e)=outcome{
                gate.stop();
                let _=tx.send(Event::Fault(e.context("GPU next A")));
            }
        }else{gpu_worker(gpu,b_seed,gr,tx,gate,start,meter)});
        let idx=s.gpu;
        let count=if staged{2}else{1};
        let cold_split=window||matches!(s.host_flow,Some(HostFlow::StagedPair2L4IoAbV1));
        let io_fork=cold_split || matches!(s.host_flow,Some(HostFlow::StagedPair2L4IoV1));
        let mut verifiers=Vec::with_capacity(count);
        for lane in 0..count{
            let rx=vr.clone();
            let tx=et.clone();
            verifiers.push(scope.spawn(move||{
                let result=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||
                    verify_worker(idx,lane,io_fork,cold_split,framed,k2,rx,tx.clone(),gate,start)))
                    .unwrap_or_else(|_|Err(anyhow::anyhow!("verification owner panicked")));
                if result.is_err(){
                    gate.stop();
                    let _=tx.send(Event::Fault(anyhow::anyhow!("verification lane {lane} rejected a group")));
                }
                result
            }));
        }
        drop(vr);drop(et);
        if let Some(flow)=s.host_flow{
            if k2{trace!("[ADA_K2_IO] phase=A gates=0x{K2_GATES:08x} request_bytes=157 lease_files=0 sample_pool=4 early_pack=0");}
            if k2{
                trace!("[ADA_LOG_V2] KG2 seq pre_next_strip_enqueue_us after_next_submit_us open_us strip_wait_us strip_write_us scan_fence_us digest_wait_us exact_gate_us result_write_us strip_interval_ms intersect_ms digest_interval_ms A_ms B_ms B_rebuilt pack_ms scan_ms full_ms full_TMAC_s hits gpu_span_ms collect_s wall_s");
                trace!("[ADA_LOG_V2] KQ2 epoch parent next early begin_us done_us quant_cuda_wire_us");
                trace!("[ADA_LOG_V2] KV2 epoch seq lane pair_wall_us sample0_us sample1_us b0 b1");
                trace!("[ADA_LOG_V2] KT2 epoch seq reserved_us cpu_begin_us cpu_end_us gpu_handoff_us gpu_begin_us quant_done_us scan_begin_us gpu_done_us verify_handoff_us verify_begin_us verify_done_us retire_us settle_done_us credited ahead_hit");
                trace!("[ADA_LOG_V2] KW2 epoch seq watchdog calls arm_sum_us finish_sum_us arm_max_us finish_max_us");
                trace!("[ADA_LOG_V2] KX2 epoch seq a_on_owner a_worker_wait_us a_wall_us b_wall_us split_overlap_us compare_pair_us");
                trace!("[ADA_LOG_V2] KC2 epoch seq credit_index credit_us hits prepare_us gpu_batch_us verify_samples_us verify_shares_us submit_us");
                trace!("[ADA_LOG_V2] KL2 seq next invite_us next_q_us");
                trace!("[ADA_LOG_V2] KD2 seq post_q_wait_us");
                trace!("[ADA_LOG_V2] KR2 seq compact full_ef");
                trace!("[ADA_LOG_V2] KP2 device");
                trace!("[ADA_LOG_V2] scope=K2 KT2_KQ2_KC2_points=host_run_us KG2=child_durations_after_DONE_P0 KQ2=offer_not_ACK next0=none wire_neg1=missing KV2=official_pair_OK KT2=retired KC2=credit_only KX2=pair_ge_12000us verbose_seq_mod64=3");
                trace!("[ADA_LOG_V2] scope=K2 KG2_join=payload_session_seq KP2=QUANT26_GPU_1600x4096_cached_F_1_exact_cells_64_PASS KD2=wall_includes_c09_not_gpu_overlap");
            }
            if window{trace!("[ADA_GPU_POLICY] policy=next-a cap=0x40000000 active_scans=1 pre_q=1 fifo=1 timeout_us=7000");}
            trace!("[ADA_HOST_FLOW] mode={} max_leases={cap} mailbox={cap} event_cap={event_cap} pipe=1 gpu_depth=1 ahead_slots=1 verify_lanes={count} samples_per_group=2 credit=fifo",flow.name());
        }
        trace!("[ADA_PIPELINE] enabled=1 max_leases={cap} gpu_owners=1 net_owners=1 official_samples=2 algorithm={revision} backend={backend}");
        let work=(||->Result<()>{
            let mut last_job=Instant::now();
            let mut last_log=Instant::now();
            let mut previous:Option<Timings>=None;
            let mut pending=None;
            let mut held=Held::new();
            if s.ack_mode{
                let (mode,proof)=if s.proof_flow{("proof-ack-v1","scoped")}else{("ack-v1","inline")};
                trace!("[ADA_SUBMIT_FLOW] mode={mode} pending_max=1 held_max={CREDIT_CAP} leases_including_hit={cap} tcp_owners=1 proof={proof} write=blocking ack=event_loop");
            }
            let mut cpu_window:Option<(work::V86Mode,bool,CpuPoint,ThreadCpu)>=None;
            let mut cpu_warm:Option<((u64,u32),work::V86Mode,bool,u8)>=None;
            while has_time(s,start){
                let ready=wire.ready()?;
                // A partially read frame is not a new identity. Endpoints
                // can only advance the trusted epoch through Wire::advance.
                if wire.current.is_some(){last_job=Instant::now();}
                else{ensure!(last_job.elapsed()<Duration::from_secs(90),"no valid V4 work available");}
                ui::phase(if ready&&wire.current.is_some(){ui::Phase::Mining}else{ui::Phase::Waiting});
                if let Some(e)=pending.take(){on_event(e,&mut book,&gt,&mut vt,wire,ready,stats,start)?;}
                for _ in 0..event_cap{
                    match er.try_recv(){
                        Ok(e)=>on_event(e,&mut book,&gt,&mut vt,wire,ready,stats,start)?,
                        Err(TryRecvError::Empty)=>break,
                        Err(TryRecvError::Disconnected)=>bail!("pipeline workers disconnected"),
                    }
                }
                ensure!(!live.quit.load(Ordering::Acquire),"verifier stopped");
                // Snapshot right here, never across settlement: only a
                // full slice of already-held receipts earns a fast tail.
                let before=held.len();
                if before!=0{
                    flush_held(&mut held,s,wire,stats,&live,start)?;
                }
                let draining=s.ack_mode&&!held.is_empty()&&before==held.len()+CREDIT_BATCH;
                while let Some(k)=book.ready(){
                    // A final progress tick can already own the next event.
                    // Do not retire across it before dispatching that event.
                    if pending.is_some()||!held.is_empty(){break;}
                    ensure!(!live.quit.load(Ordering::Acquire),"verifier stopped before retirement");
                    if !has_time(s,start){break;}
                    // A partial/flooded frame is not evidence that a verified
                    // current job is stale; hold it until a fresh drain.
                    let ready=wire.ready()?;
                    if !ready&&k.epoch==wire.epoch{break;}
                    ensure!(!live.quit.load(Ordering::Acquire),"verifier stopped while draining frames");
                    let (_,data)=book.retire().context("missing ordered retirement")?;
                    let retired_us=start.elapsed().as_micros();
                    if let Some(data)=data{
                        let t=data.lease.times;
                        if !k2{
                            if staged{
                                let pair_overlap=previous.map_or(0,|p:Timings|p.verify.intersection(t.verify));
                                trace!("[ADA_HOST_FLOW_GROUP] epoch={} seq={} unbound_begin_us={} unbound_end_us={} verify_lane={} adjacent_verify_overlap_us={pair_overlap} timebase=host_session",
                                    k.epoch,k.seq,t.unbound.a,t.unbound.b,t.verify_lane);
                            }
                            let (prep_overlap,verify_overlap)=previous.map_or((0,0),|p|(
                                t.scan.intersection(p.cpu).max(p.scan.intersection(t.cpu)),
                                t.scan.intersection(p.verify).max(p.scan.intersection(t.verify))));
                            previous=Some(t);
                            trace!("[ADA_PIPELINE_GROUP] epoch={} seq={} scan_cpu_prep_overlap_us={prep_overlap} scan_cpu_verify_overlap_us={verify_overlap} quant_owner_us={} verify0_us={} verify1_us={} timebase=host",
                                k.epoch,k.seq,t.quant.us(),t.sample[0],t.sample[1]);
                        }
                        // Only the network owner sees this, after ordered
                        // ledger retirement and both original official checks.
                        let prior_credit=stats.work;
                        let prior_submit=stats.sent;
                        let ordinary=data.hits.is_empty();
                        if k2&&!ordinary{vt.observe(k,false,&live);}
                        ensure!(!live.quit.load(Ordering::Acquire),"verifier stopped before settlement");
                        let mut step=|wire:&mut Wire,stats:&mut Stats,ready:bool|{
                            let r=progress_tick(s,wire,stats,ready,start,&live,k,&mut book,&gt,&mut vt,
                                &pt,&er,&mut pending,&mut seq,&mut held);
                            if r.is_err(){live.stop();}
                            r
                        };
                        let pump:Option<&mut Progress<'_>>=if s.ack_mode{Some(&mut step)}else{None};
                        settle(s,wire,stats,start,k.epoch,k.seq,&data.lease.job,&data.committed,data.hits,&live.quit,
                            GroupWall{prepare_us:t.cpu.us()+t.quant.us(),gpu_batch_us:t.scan.us(),verify_samples_us:t.verify.us()},&mut next_send,pump)?;
                        if s.ack_mode&&!ordinary{
                            stats.settlement(!held.is_empty());
                            // No synthetic adjacent-overlap claim across a deferred interval.
                            if !held.is_empty(){previous=None;}
                        }
                        let settled_us=start.elapsed().as_micros();
                        let clean=ordinary&&stats.work==prior_credit+1&&wire.epoch==k.epoch&&stats.sent==prior_submit;
                        if k2{vt.observe(k,clean,&live);}
                        let verbose=!k2||k.seq&63==3;
                        if clean&&verbose&&t87::sampled(k.seq){
                            trace!("[ADA_V87_CPU_STAGE] epoch={} seq={} watchdog={} rank_mode={:?} unit=us user_kernel_pairs=1 prep={:?} prep_ahead={:?} host_quant={:?} host_scan={:?} engine_quant_span={:?} engine_scan_span={:?} verify_owner={:?} verify_worker0={:?} verify_worker1={:?}",
                                k.epoch,k.seq,0u8,work::V86Mode::Fast,
                                t.prep_cpu,t.ahead_cpu,t.gpu_quant_cpu,t.gpu_scan_cpu,t.engine_quant_cpu,t.engine_scan_cpu,t.verify_cpu,t.sample_cpu[0],t.sample_cpu[1]);
                        }
                        // Periodic noninvasive process totals in settled, post-
                        // warm steady windows, not qualification or ABBA.
                        if !clean{
                            cpu_window=None;cpu_warm=None;
                        }else if meter_ok{
                            let mode=work::V86Mode::Fast;
                            let watchdog=false;
                            let identity=(k.epoch,k.bits);
                            let warm=match cpu_warm{
                                Some((j,m,w,n)) if j==identity&&m==mode&&w==watchdog=>n.saturating_add(1),
                                _=>{cpu_window=None;1}
                            };
                            cpu_warm=Some((identity,mode,watchdog,warm));
                            // Each new job, restart or chosen rank mode gets
                            // eight clean credits before the first CPU point.
                            if warm>=8{
                                let same=cpu_window.as_ref().is_some_and(|(m,w,p,_)|*m==mode&&*w==watchdog&&p.job==identity);
                                if !same{
                                    cpu_window=make_cpu_point(&cpu_meter,k,stats.work,settled_us).map(|p|(mode,watchdog,p,ThreadCpu::start(true)));
                                }else if let Some((_,_,base,owner_cpu))=cpu_window{
                                    if stats.work.saturating_sub(base.credit)>=64{
                                        let next=make_cpu_point(&cpu_meter,k,stats.work,settled_us);
                                        if let Some((n,wall,cpu))=next.and_then(|p|base.between(p)){
                                            let [hu,hk,eu,ek]=cpu.per_thousand(n);
                                            trace!("[ADA_V86_CPU_STEADY] epoch={} first_credit={} last_credit={} groups={n} wall_us={wall} mode={mode:?} host_user_ms_1000={hu:.3} host_kernel_ms_1000={hk:.3} engine_user_ms_1000={eu:.3} engine_kernel_ms_1000={ek:.3}",
                                                k.epoch,base.credit,stats.work);
                                            trace!("[ADA_V87_CPU_WINDOW] epoch={} first_credit={} last_credit={} groups={n} watchdog={} controller_user_kernel_us={:?} logger_cumulative_format_n_user_kernel_us_writer_us={:?}",k.epoch,base.credit,stats.work,u8::from(watchdog),owner_cpu.stop().map(|x|x.us()),ui::v87_log_cpu());
                                        }
                                        cpu_window=next.map(|p|(mode,watchdog,p,ThreadCpu::start(true)));
                                    }
                                }
                            }
                        }
                        if clean&&verbose&&(t87::sampled(k.seq)||t.verify.us()>=20_000){
                            let p=t.verify_pair;
                            if k2{
                                trace!("[ADA_K2_SAMPLE_IO] epoch={} seq={} bytes=393288 hit_io=frame stats_io=frame parent_bound=1 pair_gate=PASS",k.epoch,k.seq);
                            }else if framed{
                                trace!("[ADA_J1_SAMPLE_IO] epoch={} seq={} bytes=393288 parent_bound=1 pair_gate=PASS",k.epoch,k.seq);
                            }else{
                            trace!("[ADA_V89_SAMPLE_IO] epoch={} seq={} watchdog={} size_ok=1 opened_once_per_file=1 open_us={:?} stat_us={:?} read_us={:?} eof_us={:?}",
                                k.epoch,k.seq,0u8,p.io.open_us,p.io.stat_us,p.io.read_us,p.io.eof_us);
                            }
                            trace!("[ADA_V88_VERIFY_PHASE] epoch={} seq={} watchdog={} verify_wall_us={} memo_us={} pair_wall_us={} sample_input_us={} spawn_begin_us={:?} spawn_end_us={:?} worker_enter_us={:?} worker_exit_us={:?} join_begin_us={:?} join_end_us={:?} summary_log_us={} hit_io_us={} timeline=pair_relative",
                                k.epoch,k.seq,0u8,t.verify.us(),t.verify_memo_us,t.verify_pair_wall,p.read_us,p.threads.spawn_begin,p.threads.spawn_end,p.worker_begin,p.worker_end,p.threads.join_begin,p.threads.join_end,t.verify_log_us,t.verify_hit_io_us);
                        }
                        if clean&&(t87::sampled(k.seq)||t.verify.us()>=20_000){
                            if let Some(io)=t.watchdog_io{
                                if k2{
                                    trace!("[KW2] {} {} {} {} {} {} {} {}",k.epoch,k.seq,0u8,io.calls,io.arm_us,io.finish_us,io.arm_max_us,io.finish_max_us);
                                }else{
                                trace!("[ADA_V88_WATCHDOG_PHASE] epoch={} seq={} watchdog={} calls={} arm_spawn_sum_us={} finish_join_sum_us={} arm_spawn_max_us={} finish_join_max_us={}",
                                    k.epoch,k.seq,0u8,io.calls,io.arm_us,io.finish_us,io.arm_max_us,io.finish_max_us);
                                }
                            }
                        }
                        timeline(k,t,retired_us,settled_us,stats.work!=prior_credit,data.lease.stamp.ahead,k2);
                    }else{
                        cpu_window=None;cpu_warm=None;
                    }
                }
                if !has_time(s,start){break;}
                // Redrain the wire and dispatch the saved event before any
                // reservation or second receive. Never overwrite a ticket.
                if pending.is_some(){continue;}
                if held.len()<CREDIT_CAP&&book.len()<cap&&wire.ready()?{
                    if let Some(job)=wire.current.clone(){
                        seq=seq.checked_add(1).context("worker sequence overflow")?;
                        let key=Key{seq,epoch:wire.epoch,bits:job.bits};
                        let io=LeaseIo::allocate(s.host_flow)?;
                        ensure!(book.reserve(key),"lease cap or monotonicity violated");
                        let times=Timings{reserve_us:start.elapsed().as_micros(),..Timings::default()};
                        pt.try_send(Lease{key,job,io,times,stamp:AHEAD})
                            .map_err(|_|anyhow::anyhow!("CPU lease mailbox unexpectedly full or closed"))?;
                    }
                }
                if last_log.elapsed()>=Duration::from_secs(5){stats.log(start.elapsed().as_secs_f64(),wire.last_valid_epoch);last_log=Instant::now();}
                // At most 31 consecutive fast tails: each consumes eight
                // receipts and keeps retirement (hence refill of held)
                // blocked. Still sample one event, then redrain the wire
                // and dispatch pending before the next eight. No spin on
                // partial, empty, blocked or freshly created credit queues.
                let event=if draining{
                    er.try_recv().map_err(|err|match err{
                        TryRecvError::Empty=>mpsc::RecvTimeoutError::Timeout,
                        TryRecvError::Disconnected=>mpsc::RecvTimeoutError::Disconnected,
                    })
                }else{er.recv_timeout(POLL)};
                match event{
                    // No outstanding submit here: settle accounts its actual
                    // reply first. Do not park a known fault across shutdown,
                    // reconnect or another network read in pump-enabled modes.
                    Ok(Event::Fault(e)) if s.ack_mode=>return Err(e),
                    Ok(e)=>{
                        ensure!(pending.is_none(),"controller already has an undelivered event");
                        pending=Some(e);
                    }
                    Err(mpsc::RecvTimeoutError::Timeout)=>{},
                    Err(mpsc::RecvTimeoutError::Disconnected)=>bail!("pipeline workers disconnected"),
                }
            }
            stats.log(start.elapsed().as_secs_f64(),wire.last_valid_epoch);
            Ok(())
        })();
        // Stop sending before joining. The original GPU 30s watchdog still
        // covers every blocking operation; a session stop also kills only
        // this child to release an in-flight pipe, never the user's processes.
        live.stop();
        drop(pt);drop(gt);drop(vt);
        if let Ok(mut c)=child.lock(){let _=c.kill();}
        // An already-started mismatch is fatal even on stop or disconnect.
        // Join both owners before deciding whether a network retry is safe.
        let mut verification=Ok(());
        for owner in verifiers{
            let done=owner.join().unwrap_or_else(|_|Err(anyhow::anyhow!("verification worker panic")));
            verification=verification.and(done);
        }
        verification.and(work)
    });
    if s.host_flow.is_some_and(HostFlow::k2){
        let e=&live.eco;
        trace!("[ADA_ECO_SUM] ahead_attempts={} ahead_accepted={} ahead_disabled={} ahead_restore_failed={} verify_attempts={} verify_api_ok={} verify_disabled={} verify_restore_failed={}",
            e.ahead_attempts.load(Ordering::Relaxed),e.ahead_ok.load(Ordering::Relaxed),e.ahead_off.load(Ordering::Acquire),e.ahead_restore_failed.load(Ordering::Acquire),
            e.verify_attempts.load(Ordering::Relaxed),e.verify_ok.load(Ordering::Relaxed),
            e.verify_off.load(Ordering::Acquire),e.verify_restore_failed.load(Ordering::Acquire));
    }
    stats.settlement(false);
    wire.pipeline_epoch=None;
    result
}

#[cfg(test)]
mod ahead_tests{
    use super::{one_use,fixed_pair_gate,work};
    #[test]fn fixed_native_gate_requires_both_a_and_each_uncached_b(){
        let hit=work::SampleTimes{b_hit:true,rank_calls:1,rank_fast:1,..Default::default()};
        let miss=work::SampleTimes{b_hit:false,rank_calls:2,rank_fast:2,..hit};
        assert!(fixed_pair_gate(&[hit,miss]).is_ok());
        for bad in [
            work::SampleTimes{b_hit:false,..hit},
            work::SampleTimes{rank_rejected:true,..miss},
            work::SampleTimes{rank_fast:0,..hit},
            Default::default(),
        ]{
            assert!(fixed_pair_gate(&[hit,bad]).is_err());
            assert!(fixed_pair_gate(&[bad,miss]).is_err());
        }
    }
    #[test]fn ahead_slot_moves_once_and_rejects_wrong_epoch_target_or_comparison_arm(){
        let mut slot=Some((2,11,5,String::from("unbound")));
        assert_eq!(one_use(&mut slot,2,11,5).as_deref(),Some("unbound"));
        assert!(one_use(&mut slot,2,11,5).is_none());
        for (e,b,g) in [(3,11,5),(2,12,5),(2,11,6)]{
            let mut slot=Some((2,11,5,String::from("unbound")));
            assert!(one_use(&mut slot,e,b,g).is_none());assert!(slot.is_none());
        }
    }
}
