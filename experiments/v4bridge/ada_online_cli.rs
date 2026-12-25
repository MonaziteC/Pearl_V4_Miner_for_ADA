//! Windows Ada cert-v4 miner with a version-neutral CUDA SM89 pipe-v1 contract.
use anyhow::{Context,Result,ensure,bail};
use base64::{Engine as _,engine::general_purpose::STANDARD};
use serde_json::{Value,json};
use rand::{TryRngCore,rngs::OsRng};
use std::{
    collections::BTreeSet,
    ffi::OsString,
    fs,
    io::{self,BufRead,BufReader,Read,Write},
    net::{TcpStream,ToSocketAddrs},
    path::{Path,PathBuf},
    process::{Child,ChildStdin,ChildStdout,Command,Stdio},
    sync::{Arc,Mutex,mpsc,atomic::{AtomicU64,Ordering}},
    thread,
    time::{Duration,Instant},
};
use zk_pow::v4::api::{
    noise::OperandNoise,
    primitives::{BlockHeader,IncompleteBlockHeader},
    proof_utils::nbits_to_difficulty,
    verify::ada_online_support::{self as work,MACS,TILES,K},
};

#[path="ada_online_console/mod.rs"]
mod ui;
macro_rules! trace {
    ($($arg:tt)*)=>{ui::detail(format_args!($($arg)*))}
}

#[path="ada_online_pipeline/state.rs"]
mod pipeline_state;
#[path="ada_online_pipeline/abba.rs"]
mod pipeline_abba;
#[path = "ada_online_pipeline/cpu86.rs"]
mod v86_cpu;
#[path = "ada_online_pipeline/trial86.rs"]
mod v86_trial;
#[path="ada_online_pipeline/watchdog87.rs"]
mod watchdog87;
#[path="ada_online_pipeline/trial87.rs"]
mod trial87;
#[path="ada_online_pipeline/thread_cpu87.rs"]
mod thread_cpu87;
#[path="ada_online_pipeline/run.rs"]
mod pipeline;

const POOL:&str="prl-test.suprnova.cc:3390";
const MAX_READ:usize=256*1024;
const MAX_WRITE:usize=2*1024*1024;
const ACK:Duration=Duration::from_secs(30);
const IO_DEADLINE:Duration=Duration::from_secs(30);

#[derive(Debug)]
struct PoolFault{
    stage:&'static str,
    reason:&'static str,
    elapsed_us:u128,
    kind:Option<io::ErrorKind>,
    os_code:Option<i32>,
}
impl PoolFault{
    fn event(stage:&'static str,reason:&'static str,start:Instant)->Self{
        Self{stage,reason,elapsed_us:start.elapsed().as_micros(),kind:None,os_code:None}
    }
    fn io(stage:&'static str,reason:&'static str,start:Instant,e:io::Error)->Self{
        Self{kind:Some(e.kind()),os_code:e.raw_os_error(),..Self::event(stage,reason,start)}
    }
}
impl std::fmt::Display for PoolFault{
    fn fmt(&self,f:&mut std::fmt::Formatter<'_>)->std::fmt::Result{
        write!(f,"stage={} reason={} elapsed_us={} io_kind={:?} os_code={:?}",
            self.stage,self.reason,self.elapsed_us,self.kind,self.os_code)
    }
}
impl std::error::Error for PoolFault{}

// Absent and JSON-null method are both response frames. Notifications never
// become acknowledgements even if a pool sends an unexpected numeric id.
fn matches_reply(v:&Value,id:u64)->bool{
    v["id"].as_u64()==Some(id)&&matches!(v.get("method"),None|Some(Value::Null))
}

#[cfg(test)]
mod wire_reply_tests{
    use super::*;
    #[test]
    fn distinguishes_replies_from_notifications(){
        for (raw,want) in [
            (r#"{"id":1,"result":true,"error":null}"#, true),
            (r#"{"id":1,"method":null,"result":true,"error":null}"#, true),
            (r#"{"id":1,"method":null,"result":false,"error":{"code":21}}"#, true),
            (r#"{"id":2,"method":null,"result":true}"#, false),
            (r#"{"id":"1","result":true}"#, false),
            (r#"{"id":1,"method":"mining.notify","params":{}}"#, false),
            (r#"{"id":1,"method":false,"result":true}"#, false),
            (r#"{"method":null,"result":true}"#, false),
        ]{
            let parsed:Value=serde_json::from_str(raw).unwrap();
            assert_eq!(matches_reply(&parsed,1),want);
        }
    }
}

#[derive(Clone)]
struct Job{ id:String, header:IncompleteBlockHeader, parent:BlockHeader, bits:u32 }
impl Job{
    fn same(&self,r:&Self)->bool{
        self.id==r.id&&self.header.to_bytes()==r.header.to_bytes()&&self.parent.to_bytes()==r.parent.to_bytes()&&self.bits==r.bits
    }
    fn match_id(&self)->String{
        // Comparable across fresh processes when the authenticated pool
        // work and effective target really match. Never log raw Job values.
        let mut h=blake3::Hasher::new_derive_key("Pearl Ada performance match fingerprint v1");
        h.update(&(self.id.len() as u32).to_le_bytes());
        h.update(self.id.as_bytes());
        h.update(&self.header.to_bytes());
        h.update(&self.parent.to_bytes());
        h.update(&self.bits.to_le_bytes());
        h.finalize().to_hex()[..32].to_owned()
    }
    fn parse(v:&Value)->Result<Self>{
        ensure!(v.is_object(),"expected named V4 mining.notify");
        let versions=[v.get("required_cert_version"),v.get("cert_version")];
        let version=|x:&Value|x.as_u64().or_else(||x.as_str()?.parse().ok());
        ensure!(versions.iter().any(Option::is_some)&&versions.into_iter().flatten().all(|x|version(x)==Some(4)),"missing or non-V4 certificate version");
        let id=v["job_id"].as_str().context("missing job id")?;
        ensure!(!id.is_empty()&&id.len()<=128&&id.bytes().all(|b|b.is_ascii_graphic()),"invalid job id");
        let header=IncompleteBlockHeader::from_bytes(&hex(v["header"].as_str().context("missing header")?,76)?)?;
        let bits=target_to_bits(&hex(v["target"].as_str().context("missing share target")?,32)?)?;
        let ancestors=v["ancestor_headers"].as_array().context("missing ancestor chain")?;
        ensure!(!ancestors.is_empty()&&ancestors.len()<=4,"invalid number of ancestors");
        let mut child=header;
        let mut parent=None;
        for x in ancestors{
            let s=x.as_str().context("ancestor not string")?;
            let b=if s.len()==216 {hex(s,108)?} else {STANDARD.decode(s).context("invalid ancestor encoding")?};
            ensure!(b.len()==108,"invalid ancestor byte length");
            let p=BlockHeader::from_bytes(&b)?;
            ensure!(child.prev_block==p.block_hash(),"ancestor linkage mismatch");
            if parent.is_none(){parent=Some(p);}
            child=p.incomplete;
        }
        Ok(Self{id:id.into(),header,parent:parent.context("missing parent")?,bits})
    }
}
fn hex(s:&str,n:usize)->Result<Vec<u8>>{
    ensure!(s.is_ascii()&&s.len()==2*n,"invalid hex length");
    (0..n).map(|i|u8::from_str_radix(&s[i*2..i*2+2],16).context("invalid hex")).collect()
}
fn target_to_bits(t:&[u8])->Result<u32>{
    ensure!(t.len()==32,"wrong share target length");
    let p=t.iter().position(|&x|x!=0).context("zero target")?;
    let mut size=32-p;
    let mut m=0u32;
    for j in 0..3{m=(m<<8)|u32::from(t.get(p+j).copied().unwrap_or(0));}
    if m&0x800000!=0{m>>=8;size+=1;}
    let bits=((size as u32)<<24)|m;
    ensure!(!nbits_to_difficulty(bits).is_zero(),"zero compact target");
    Ok(bits)
}
fn compact(v:&Value)->Option<u32>{
    let b=if let Some(n)=v.as_u64(){u32::try_from(n).ok()?}
         else{u32::from_str_radix(v.as_str()?.trim_start_matches("0x"),16).ok()?};
    if b>>24>33 || b&0x00800000!=0 || nbits_to_difficulty(b).is_zero(){None}else{Some(b)}
}
fn explicit_difficulty(v:&Value)->Option<u32>{
    if let Some(s)=v.get("target").and_then(Value::as_str){
        return hex(s,32).ok().and_then(|v|target_to_bits(&v).ok());
    }
    if let Some(x)=v.get("share_bits").or_else(||v.get("nbits")){return compact(x);}
    // Upstream Stratum calls this "difficulty", but documents [compact nbits].
    // Never guess a float/human difficulty or interpret a generic integer field.
    v.as_array().filter(|a|a.len()==1).and_then(|a|compact(&a[0]))
}
// Only the controller ever owns a socket. The authenticated session owns
// one monotonic request-id sequence: authorize=1, submissions=2 onward.
type Progress<'a>=dyn FnMut(&mut Wire,&mut Stats,bool)->Result<()>+'a;
struct SubmitTicket{session:u64,id:u64,epoch:u64,seq:u32,sent:Instant}
enum Drain{Ready(bool),Reply(Value,io::Result<()>)}
struct Wire{ ack_mode:bool,session:u64,awaiting:Option<u64>,socket:TcpStream, rx:Vec<u8>, next_id:u64, epoch:u64, last_valid_epoch:Option<u64>, current:Option<Job>, pipeline_epoch:Option<Arc<AtomicU64>> }
impl Wire{
    fn open(pool:&str)->Result<Self>{
        ui::phase(ui::Phase::Connecting);
        trace!("[ADA_NET] stage=dns status=begin");
        let dns=Instant::now();
        let addrs:Vec<_>=pool.to_socket_addrs().map_err(|e|PoolFault::io("dns","resolution_failed",dns,e))?.collect();
        let n4=addrs.iter().filter(|a|a.is_ipv4()).count();
        trace!("[ADA_NET] stage=dns status=ok elapsed_us={} ipv4={} ipv6={} attempt_limit=8",dns.elapsed().as_micros(),n4,addrs.len()-n4);
        let started=Instant::now();
        let mut last=None;
        let mut stream=None;
        // Preserve the resolver's mixed IPv4/IPv6 order and the original bound.
        for (index,addr) in addrs.into_iter().take(8).enumerate(){
            ensure!(!ui::stopping(),"shutdown requested");
            let family=if addr.is_ipv4(){"ipv4"}else{"ipv6"};
            let attempt=index+1;
            trace!("[ADA_NET] stage=tcp status=begin family={family} attempt={attempt}");
            let t=Instant::now();
            match TcpStream::connect_timeout(&addr,Duration::from_secs(5)){
                Ok(s)=>{
                    trace!("[ADA_NET] stage=tcp status=ok family={family} attempt={attempt} elapsed_us={}",t.elapsed().as_micros());
                    stream=Some(s);break;
                }
                Err(e)=>{
                    let fault=PoolFault::io("tcp","connect_failed",t,e);
                    trace!("[ADA_NET] status=error family={family} attempt={attempt} {fault}");
                    last=Some(fault);
                }
            }
        }
        let socket=stream.ok_or_else(||last.unwrap_or_else(||PoolFault::event("tcp","no_addresses",started)))?;
        let t=Instant::now();
        let setup=(||->io::Result<()>{
            socket.set_nodelay(true)?;
            socket.set_read_timeout(Some(Duration::from_millis(10)))?;
            socket.set_write_timeout(Some(Duration::from_secs(5)))?;
            Ok(())
        })();
        if let Err(e)=setup{
            let fault=PoolFault::io("tcp_options","socket_setup_failed",t,e);
            // Same fatal outcome as V1 rather than introducing retries here.
            trace!("[ADA_NET] status=error {fault}");
            bail!("{fault}");
        }
        Ok(Self{ack_mode:false,session:0,awaiting:None,socket,rx:Vec::new(),next_id:0,epoch:0,last_valid_epoch:None,current:None,pipeline_epoch:None})
    }
    fn send(&mut self,method:&str,params:Value)->Result<u64>{
        ensure!(self.awaiting.is_none(),"second request before share acknowledgement");
        self.next_id=self.next_id.checked_add(1).context("request id overflow")?;
        let mut out=serde_json::to_vec(&json!({"id":self.next_id,"method":method,"params":params}))?;
        ensure!(out.len()<MAX_WRITE,"outgoing frame exceeds limit");
        out.push(b'\n');
        let auth=method=="mining.authorize";
        let stage=if auth{"authorize_write"}else{"submit_write"};
        if auth{trace!("[ADA_NET] stage=authorize_write status=begin");}
        let t=Instant::now();
        self.socket.write_all(&out).map_err(|e|PoolFault::io(stage,"socket_write_failed",t,e))?;
        if auth{trace!("[ADA_NET] stage=authorize_write status=ok elapsed_us={}",t.elapsed().as_micros());}
        if self.ack_mode&&!auth{self.awaiting=Some(self.next_id);}
        Ok(self.next_id)
    }
    fn pop(&mut self)->Result<Option<Value>>{
        if let Some(i)=self.rx.iter().position(|&b|b==b'\n'){
            ensure!(i<=MAX_READ,"oversize pool frame");
            let line:Vec<_>=self.rx.drain(..=i).collect();
            let v=serde_json::from_slice::<Value>(&line).map_err(|_|anyhow::anyhow!("invalid pool JSON frame"))?;
            ensure!(v.is_object(),"pool frame is not an object");
            return Ok(Some(v));
        }
        ensure!(self.rx.len()<=MAX_READ,"oversize partial pool frame"); Ok(None)
    }
    fn read(&mut self,stage:&'static str,started:Instant)->Result<Option<Value>>{
        if let Some(v)=self.pop()?{return Ok(Some(v));}
        let mut b=[0u8;8192];
        match self.socket.read(&mut b){
            Ok(0)=>Err(PoolFault::event(stage,"remote_eof",started).into()),
            Ok(n)=>{self.rx.extend_from_slice(&b[..n]);self.pop()},
            Err(e) if matches!(e.kind(),io::ErrorKind::WouldBlock|io::ErrorKind::TimedOut)=>Ok(None),
            Err(e)=>Err(PoolFault::io(stage,"socket_read_failed",started,e).into())
        }
    }
    fn advance(&mut self,reason:&str)->Result<()>{
        if let Some(gate)=&self.pipeline_epoch{gate.store(0,Ordering::Release);}
        self.epoch=self.epoch.checked_add(1).context("epoch overflow")?;
        ensure!(!self.ack_mode||self.epoch>>32==self.session,"session epoch exhausted");
        if let Some(j)=&self.current{
            self.last_valid_epoch=Some(self.epoch);
            // Never print the raw job ID, which is an untrusted server string.
            trace!("[ADA_JOB] epoch={} cert=4 share_nbits={:08x} match_id={} reason={reason}",self.epoch,j.bits,j.match_id());
        }else{trace!("[ADA_JOB_WAIT] epoch={} reason={reason}",self.epoch);}
        Ok(())
    }
    fn notice(&mut self,v:&Value)->Result<()>{
        match v["method"].as_str(){
            Some("mining.notify")=>{
                match Job::parse(&v["params"]){
                    Ok(j)=>{
                        if self.current.as_ref().is_none_or(|old|!old.same(&j)){
                            self.current=Some(j);self.advance("notify")?;
                        }
                    }
                    Err(e)=>{self.current=None;self.advance("invalid_notify")?;trace!("[ADA_NOTIFY_REJECT] {e}");}
                }
            }
            Some("mining.set_difficulty"|"mining.set_target")=>{
                let new=explicit_difficulty(&v["params"]);
                match (new,&mut self.current){
                    (Some(bits),Some(j)) if j.bits!=bits=>{j.bits=bits;self.advance("share_target")?;}
                    (Some(_),_)=>{}
                    (None,_)=>{self.current=None;self.advance("unknown_target_wait_notify")?;}
                }
            }
            Some("client.reconnect"|"mining.reconnect")=>return Err(PoolFault::event("notify","pool_requested_reconnect",Instant::now()).into()),
            _=>{}
        }
        Ok(())
    }
    fn ack(&mut self,id:u64,stage:&'static str)->Result<Value>{
        let t=Instant::now();
        let auth=stage=="authorize_read";
        ensure!(!self.ack_mode||auth,"unexpected blocking submission acknowledgement");
        if auth{trace!("[ADA_NET] stage=authorize_read status=begin deadline_ms={}",ACK.as_millis());}
        while t.elapsed()<ACK{
            ensure!(!ui::stopping(),"shutdown requested");
            if let Some(v)=self.read(stage,t)?{
                if matches_reply(&v,id){
                    if auth{trace!("[ADA_NET] stage=authorize_read status=received elapsed_us={}",t.elapsed().as_micros());}
                    return Ok(v);
                }
                self.notice(&v)?;
            }
        }
        Err(PoolFault::event(stage,"ack_deadline",t).into())
    }
    fn ready(&mut self)->Result<bool>{
        match self.drain(None)?{
            Drain::Ready(r)=>Ok(r),
            Drain::Reply(..)=>bail!("unsolicited share acknowledgement"),
        }
    }
    fn drain(&mut self,ticket:Option<&SubmitTicket>)->Result<Drain>{
        ensure!(self.awaiting==ticket.map(|t|t.id),"wrong outstanding request owner");
        if let Some(t)=ticket{
            ensure!(self.ack_mode&&t.id>=2&&t.id==self.next_id&&t.session==self.session&&
                t.epoch>>32==self.session,"share request lost its session");
        }
        // One nonblocking reader even while the next job/target arrives.
        // Exactly one matching response ends this pass, preserving the order
        // before any trailing frame (which ready() must drain before credit).
        self.socket.set_nonblocking(true)?;
        let started=Instant::now();
        let r=(||{
            for _ in 0..128{
                if let Some(v)=self.pop()?{
                    if let Some(t)=ticket.filter(|t|matches_reply(&v,t.id)){
                        if t.sent.elapsed()>=ACK{return Err(PoolFault::event("submit_read","ack_deadline",t.sent).into());}
                        return Ok(Drain::Reply(v,Ok(())));
                    }
                    if self.ack_mode&&v["id"].as_u64().is_some_and(|id|
                        (2..=self.next_id).contains(&id)&&matches_reply(&v,id)){
                        bail!("duplicate submission response");
                    }
                    self.notice(&v)?;
                    continue;
                }
                let mut b=[0u8;8192];
                let (stage,t)=ticket.map_or(("job_poll",started),|t|("submit_read",t.sent));
                match self.socket.read(&mut b){
                    Ok(0)=>return Err(PoolFault::event(stage,"remote_eof",t).into()),
                    Ok(n)=>self.rx.extend_from_slice(&b[..n]),
                    Err(e) if e.kind()==io::ErrorKind::WouldBlock=>return Ok(Drain::Ready(self.rx.is_empty())),
                    Err(e)=>return Err(PoolFault::io(stage,"socket_read_failed",t,e).into()),
                }
            }
            Ok(Drain::Ready(false))
        })();
        let restore=self.socket.set_nonblocking(false);
        // Never turn a parsed terminal reply into unknown if restoring socket
        // mode fails. Classify the actual reply first, then stop; no credit.
        if let Ok(Drain::Reply(v,_))=r{return Ok(Drain::Reply(v,restore));}
        restore?;
        if let Some(gate)=&self.pipeline_epoch{
            gate.store(if matches!(&r,Ok(Drain::Ready(true)))&&self.current.is_some(){self.epoch}else{0},Ordering::Release);
        }
        r
    }
    fn wait_submit(&mut self,t:&SubmitTicket,stats:&mut Stats,step:&mut Progress<'_>,
        stopped:&mut Option<anyhow::Error>)->Result<Value>{
        loop{
            ensure!(!ui::stopping(),"shutdown requested");
            if t.sent.elapsed()>=ACK{return Err(PoolFault::event("submit_read","ack_deadline",t.sent).into());}
            match self.drain(Some(t))?{
                Drain::Reply(v,restore)=>{
                    if let Err(e)=restore{
                        if stopped.is_none(){*stopped=Some(anyhow::Error::new(e).context("restore socket after submit reply"));}
                    }
                    self.awaiting=None;
                    trace!("[ADA_ACK_REPLY] session={} epoch={} seq={} id={} wait_us={} current_epoch={}",
                        t.session,t.epoch,t.seq,t.id,t.sent.elapsed().as_micros(),self.epoch);
                    return Ok(v);
                }
                Drain::Ready(ready)=>{
                    if t.sent.elapsed()>=ACK{return Err(PoolFault::event("submit_read","ack_deadline",t.sent).into());}
                    if stopped.is_none(){
                        if let Err(e)=step(self,stats,ready){*stopped=Some(e);}
                    }else{
                        // The proof was sent before a worker failed. Account
                        // exactly its one response; no new work or credits.
                        thread::sleep(Duration::from_millis(1));
                    }
                }
            }
        }
    }
}
#[derive(Clone)]
struct Settings{pool:String,wallet:String,worker:String,password:String,gpu:u32,seconds:u64,host_flow:Option<pipeline::HostFlow>,ack_mode:bool,proof_flow:bool}
const HELP:&str="Pearl-Ada.exe --wallet ADDRESS [--worker NAME] [--pool HOST:PORT] [--gpu ORDINAL] [--seconds N] [--host-flow staged-pair2-v1|staged-pair2-l4-v1|staged-pair2-l4-io-v1|staged-pair2-l4-io-ab-v1|staged-pair2-l4-io-ab-next-v1|staged-pair2-l4-io-ab-next-frame-v1|staged-pair2-l4-io-ab-next-k2-io-v1] [--submit-flow ack-v1|proof-ack-v1]\nDefault: prl-test.suprnova.cc:3390; SM89 + AVX2 only. No flow flags needed: default K2 + proof-ack-v1. Explicit K2 also defaults to proof-ack-v1; other host flows default to synchronous submission. ack-v1 requires the explicit frame-v1 host; proof-ack-v1 accepts K2 or frame-v1. PEARL_WALLET and PEARL_POOL_PASS can be set instead of putting secrets on the command line. Use Ctrl+C to stop.";
fn settings()->Result<Option<Settings>>{
    let mut args=std::env::args().skip(1);
    let mut s=Settings{pool:POOL.into(),wallet:std::env::var("PEARL_WALLET").unwrap_or_default(),
        worker:"Ada-FP8".into(),password:std::env::var("PEARL_POOL_PASS").unwrap_or_else(|_|"x".into()),gpu:0,seconds:0,host_flow:None,ack_mode:false,proof_flow:false};
    while let Some(k)=args.next(){
        if k=="--help"||k=="-h"{println!("{HELP}");return Ok(None);}
        if k=="--version"{println!("Pearl-Ada-Online 1.3.0-compatible host=V121 (V92-base, CUDA SM89, payload ABI 1 / pipe v1, rev 83|100|101|102|103|104|105|106|107|108|109|110|111|112|113|114|115|116|117|118|119|120|121, cert=4)");return Ok(None);}
        if k=="--check-pipe-contract"{
            let path=args.next().context("contract fixture path missing")?;
            ensure!(args.next().is_none(),"only one contract fixture path is permitted");
            let mut bytes=Vec::with_capacity(41);
            fs::File::open(path)?.take(41).read_to_end(&mut bytes)?;
            let pin=PayloadContract::parse(&bytes)?;
            println!("PIPE_CONTRACT PASS pipe=1 revision={} gates=0x{:x} scope=frame_only",pin.revision,pin.gates);
            return Ok(None);
        }
        if k=="--serial"{bail!("fixed V92 requires the Ahead pipeline; --serial is not supported");}
        let v=args.next().context("option value missing")?;
        match k.as_str(){
            "--wallet"=>s.wallet=v,"--worker"=>s.worker=v,"--pool"=>s.pool=v,
            "--submit-flow"=>{
                ensure!(!s.ack_mode&&matches!(v.as_str(),"ack-v1"|"proof-ack-v1"),"unsupported or duplicate submit flow");
                s.ack_mode=true;
                s.proof_flow=v=="proof-ack-v1";
            }
            "--host-flow"=>{
                ensure!(s.host_flow.is_none(),"duplicate host flow");
                s.host_flow=Some(pipeline::HostFlow::parse(&v)?);
            }
            "--gpu"=>s.gpu=v.parse().context("invalid GPU ordinal")?,
            "--seconds"=>s.seconds=v.parse().context("invalid duration")?,
            _=>bail!("unknown option; see --help"),
        }
    }
    let ascii=|x:&str,n:usize|!x.is_empty()&&x.len()<=n&&x.bytes().all(|b|b.is_ascii_graphic());
    ensure!(ascii(&s.wallet,256),"set a valid testnet wallet using PEARL_WALLET or --wallet");
    ensure!(ascii(&s.worker,64)&&ascii(&s.password,256),"invalid worker or pool password");
    ensure!(ascii(&s.pool,255)&&!s.pool.contains("://")&&s.pool.rsplit_once(':').is_some_and(|(h,p)|!h.is_empty()&&p.parse::<u16>().is_ok_and(|v|v>0)),"pool must be the named-parameter V4 testnet endpoint HOST:PORT");
    ensure!(s.gpu<=31&&s.seconds<=86400,"GPU index or session duration out of range");
    // Resolve defaults only after parsing: no flag is both a default and
    // an explicit selection. The order of the two flags is immaterial.
    let flow=*s.host_flow.get_or_insert(pipeline::HostFlow::K2IoV1);
    if flow.k2()&&!s.ack_mode{
        s.ack_mode=true;
        s.proof_flow=true;
    }
    ensure!(!s.ack_mode||matches!(s.host_flow,Some(pipeline::HostFlow::StagedPair2L4IoAbNextFrameV1))
        ||(s.proof_flow&&s.host_flow.is_some_and(pipeline::HostFlow::k2)),
        "ack-v1 requires J1; proof-ack-v1 requires J1 or K2");
    Ok(Some(s))
}
struct Scratch(PathBuf);
impl Scratch{
    fn create()->Result<Self>{
        let base=std::env::temp_dir();
        for _ in 0..8{
            let mut n=[0;16];OsRng.try_fill_bytes(&mut n).context("OS entropy unavailable")?;
            let dir=base.join(format!("pearl-ada-{:032x}",u128::from_le_bytes(n)));
            match fs::create_dir(&dir){
                Ok(())=>return Ok(Self(dir)),
                Err(e) if e.kind()==io::ErrorKind::AlreadyExists=>continue,
                Err(e)=>return Err(e.into())
            }
        }bail!("could not allocate private work directory")
    }
}
impl Drop for Scratch{fn drop(&mut self){let _=fs::remove_dir_all(&self.0);}}
// The original hash-bound engine checks C ABI 1 before creating the child
// GPU context. P0 authenticates the separate wire/geometry/capability contract.
#[derive(Copy,Clone,Debug,PartialEq,Eq)]
struct PayloadContract{revision:u32,gates:u32}
impl PayloadContract{
    fn parse(receipt:&[u8])->Result<Self>{
        ensure!(receipt.len()==40&&&receipt[..8]==b"ADAPONL1","wrong CUDA online protocol magic or width");
        let field=|i:usize|u32::from_le_bytes(receipt[8+4*i..12+4*i].try_into().expect("fixed handshake width"));
        ensure!(field(0)==1&&field(1)!=0&&[field(2),field(3),field(4),field(5),field(6)]==[1600,10240,4096,16,32]&&field(7)&7==7,
            "incompatible CUDA production payload: pipe/geometry/admission capabilities");
        Ok(Self{revision:field(1),gates:field(7)})
    }
    fn verify_stable(self,reported:Self)->Result<()>{
        ensure!(self==reported,"active CUDA revision or capabilities changed within a session");
        Ok(())
    }
}
fn pin_backend(current:&mut Option<String>,next:String,admission:bool)->Result<()>{
    ensure!(!next.is_empty()&&next.len()<=96&&next.bytes().all(|b|b.is_ascii_alphanumeric()||b"_.-".contains(&b)),
        "invalid CUDA backend identifier");
    if admission{
        ensure!(current.is_none(),"backend already pinned in this session");
        *current=Some(next);
    }else{ensure!(current.as_ref()==Some(&next),"active CUDA backend changed after admission");}
    Ok(())
}
#[derive(Default,Clone,Copy)]
struct IoPhases{calls:u32,arm_us:u128,finish_us:u128,arm_max_us:u128,finish_max_us:u128}
impl IoPhases{
    fn add(&mut self,arm:u128,finish:u128){
        self.calls+=1;self.arm_us+=arm;self.finish_us+=finish;
        self.arm_max_us=self.arm_max_us.max(arm);self.finish_max_us=self.finish_max_us.max(finish);
    }
}
const NEXT_A_CAP:u32=0x4000_0000;
const SAMPLE_FRAME_CAP:u32=0x2000_0000;
const K2_IO_CAP:u32=0x1000_0000;
const K2_GATES:u32=7|NEXT_A_CAP|SAMPLE_FRAME_CAP|K2_IO_CAP;
const K2_BACKEND:&str="SCAN32_4x2_V82_B_LUT_TRANSPOSE";
#[derive(Clone,Copy)]
enum ScanInput<'a>{Files(&'a Path),K2(&'a [u8;157])}

struct K2Tail{hits:Vec<u8>,ms:f32}
impl K2Tail{
    // Only the four variable-width markers use line reads here. A missing
    // LF or oversized marker is fatal; never search for a framing byte.
    fn marker(r:&mut BufReader<ChildStdout>)->Result<String>{
        let mut s=String::new();
        let n=(&mut *r).take(97).read_line(&mut s)?;
        ensure!(n<=96&&s.pop()==Some('\n')&&s.bytes().all(|b|(32..=126).contains(&b)),
            "invalid K2 frame marker");
        Ok(s)
    }
    fn number(s:&str,max:usize)->Result<usize>{
        ensure!(s=="0"||(!s.starts_with('0')&&!s.is_empty()&&s.bytes().all(|b|b.is_ascii_digit())),
            "noncanonical K2 number");
        let n=s.parse::<usize>()?;
        ensure!(n<=max,"K2 number exceeds its bound");
        Ok(n)
    }
    fn read(r:&mut BufReader<ChildStdout>,seq:u32,request:&[u8;157],records:&[u8;72])->Result<Self>{
        let header=Self::marker(r)?;
        let (count,len)=header.strip_prefix(&format!("[ADA_HITS1] {seq} "))
            .and_then(|s|s.split_once(' ')).context("wrong K2 hits header")?;
        let count=Self::number(count,TILES)?;
        let len=Self::number(len,36*TILES)?;
        ensure!(len==36*count,"K2 hits width does not match count");
        // count <= 32000 even before multiplication, and an empty set
        // must still carry its own two markers, stats, DONE and quote.
        let mut hits=vec![0;len];
        r.read_exact(&mut hits)?;
        ensure!(Self::marker(r)?==format!("[ADA_HITS_END1] {seq}"),"wrong K2 hits tail");
        let meta=Self::marker(r)?;
        let size=Self::number(meta.strip_prefix(&format!("[ADA_STATS1] {seq} "))
            .context("wrong K2 stats header")?,128)?;
        ensure!(size!=0,"empty K2 stats");
        let mut text=[0;128];
        r.read_exact(&mut text[..size])?;
        ensure!(Self::marker(r)?==format!("[ADA_STATS_END1] {seq}"),"wrong K2 stats tail");
        let value=std::str::from_utf8(&text[..size])?.strip_prefix(K2_BACKEND)
            .and_then(|s|s.strip_prefix(' ')).and_then(|s|s.strip_suffix('\n'))
            .context("wrong K2 stats backend or delimiter")?;
        ensure!(value.as_bytes().first().is_some_and(u8::is_ascii_digit) &&
            value.bytes().all(|c|c.is_ascii_digit()||b".e+-".contains(&c)),"invalid K2 stats");
        let ms=value.parse::<f32>()?;
        ensure!(ms.is_finite()&&ms>0.0,"invalid K2 stats time");

        // Same little-endian comparison as the CUDA host's full-set gate.
        // This is additional transport validation, NOT the official proof.
        let in_bound=|rec:&[u8]|rec[4..].iter().rev().cmp(request[52..84].iter().rev()).is_le();
        let mut prior=None;
        let mut seen=[false;2];
        for hit in hits.chunks_exact(36){
            let id=u32::from_le_bytes(hit[..4].try_into()?) as usize;
            ensure!(id<TILES&&prior.is_none_or(|p|p<id)&&in_bound(hit),
                "unsorted, duplicate, out-of-range or above-target K2 hit");
            prior=Some(id);
            for (i,rec) in records.chunks_exact(36).enumerate(){
                if rec[..4]==hit[..4]{
                    ensure!(rec==hit,"K2 hit differs from sample");
                    seen[i]=true;
                }
            }
        }
        for (i,rec) in records.chunks_exact(36).enumerate(){
            ensure!(rec[..4]==request[84+i*36..88+i*36]&&seen[i]==in_bound(rec),
                "wrong K2 record owner or sample hit membership");
        }
        Ok(Self{hits,ms})
    }
}
// K2-specific exact field order. Split on one space, not whitespace:
// no missing or duplicated fields, ignored suffixes, CR or extra LF.
struct K2Fields<'a>(std::str::Split<'a,char>);
impl<'a> K2Fields<'a>{
    fn new(line:&'a str,prefix:&str)->Result<Self>{
        let body=line.strip_prefix(prefix).and_then(|s|s.strip_suffix('\n'))
            .context("K2 summary identity mismatch")?;
        Ok(Self(body.split(' ')))
    }
    fn literal(&mut self,s:&str)->Result<()>{
        ensure!(self.0.next()==Some(s),"missing or wrong K2 summary field");
        Ok(())
    }
    fn decimal(&mut self,label:&str,digits:usize)->Result<f64>{
        let text=self.0.next().and_then(|s|s.strip_prefix(label)).context("K2 timing missing")?;
        let (a,b)=text.split_once('.').context("invalid K2 timing")?;
        ensure!(!a.is_empty()&&(a=="0"||!a.starts_with('0'))&&b.len()==digits&&
            a.bytes().chain(b.bytes()).all(|c|c.is_ascii_digit()),"invalid K2 timing shape");
        let v=text.parse::<f64>()?;
        ensure!(v.is_finite(),"invalid K2 timing");
        Ok(v)
    }
    fn finish(mut self)->Result<()>{
        ensure!(self.0.next().is_none(),"unexpected K2 summary fields");
        Ok(())
    }
}
// File telemetry only. Never trim the wire, bypass field checks or parse
// a second copy of stdout. Buffer the four validated rows plus printable
// DONE. On any subsequent error, keep those diagnostics as originally read.
#[derive(Default)]
struct K2Timing([String;5]);
impl K2Timing{
    fn publish(&mut self,seq:u32){
        // C09(12), V64(3), SCAN(5), QUEUE(3). Copy the original text,
        // without conversion or rounding. The omitted V64 scan and
        // B_pack_reuse are cross-checked by K2Prep, not inferred by logging.
        let mut data=String::with_capacity(192);
        for (line,(skip,n)) in self.0.iter().zip([(3,12),(2,3),(4,5),(4,3)]){
            let mut fields=line.split_ascii_whitespace().skip(skip);
            for _ in 0..n{
                let Some((_,v))=fields.next().and_then(|s|s.split_once('=')) else{return};
                data.push(' ');data.push_str(v);
            }
        }
        if data.len()>8100{return;} // retain the individual originals instead
        trace!("[KG2] {seq}{data}");
        for line in &mut self.0{line.clear();}
    }
}
impl Drop for K2Timing{
    fn drop(&mut self){
        for line in &self.0{if !line.is_empty(){trace!("{}",line.trim_end());}}
    }
}
struct K2Prep{rebuilt:bool,scan:f64}
impl K2Prep{
    fn c09(line:&str,seq:u32)->Result<()>{
        let mut f=K2Fields::new(line,&format!("[ADA_C09] seq={seq} c091_split=1 "))?;
        for label in ["pre_next_strip_enqueue_us=","after_next_submit_us=","open_us=",
            "strip_wait_us=","strip_write_us=","scan_fence_us=","digest_wait_us=",
            "exact_gate_us=","result_write_us="]{f.decimal(label,1)?;}
        for label in ["strip_interval_ms=","intersect_ms=","digest_interval_ms="]{f.decimal(label,6)?;}
        f.finish()
    }
    fn v64(line:&str,seq:u32)->Result<Self>{
        let mut f=K2Fields::new(line,&format!("[ADA_V64_PREP] seq={seq} "))?;
        f.decimal("A_ms=",6)?;
        f.decimal("B_ms=",6)?;
        let rebuilt=match f.0.next(){
            Some("B_rebuilt=0")=>false,Some("B_rebuilt=1")=>true,
            _=>bail!("invalid K2 B rebuild receipt"),
        };
        let scan=f.decimal("scan_ms=",6)?;
        f.literal("bytes_A=36044800")?;
        f.literal("bytes_B=230686720")?;
        f.finish()?;
        Ok(Self{rebuilt,scan})
    }
    fn check_queue(&self,line:&str,device:u32)->Result<()>{
        let mut f=K2Fields::new(line,&format!("[QUEUE_BATCH28] device={device} jobs=1 "))?;
        f.literal(if self.rebuilt{"B_pack_reuse=0"}else{"B_pack_reuse=1"})?;
        for label in ["gpu_span_ms=","collect_s=","wall_s="]{f.decimal(label,6)?;}
        f.finish()
    }
    fn check_scan(&self,line:&str,seq:u32,device:u32,tail:&K2Tail)->Result<()>{
        let prefix=format!("[SCAN_QUEUE28] device={device} seq={seq} backend={K2_BACKEND} ");
        let mut f=K2Fields::new(line,&prefix)?;
        f.decimal("pack_ms=",6)?;
        ensure!(f.decimal("scan_ms=",6)?==self.scan,"inconsistent K2 scan timing");
        // precision(10) recovers the original f32; allow printf's last
        // half decimal unit including an exact tie on either CRT.
        let full=f.decimal("full_ms=",6)?;
        ensure!((full-f64::from(tail.ms)).abs()<=0.000000500001,"K2 stats mismatch");
        f.decimal("full_TMAC_s=",6)?;
        f.literal(&format!("hits={}",tail.hits.len()/36))?;
        f.literal("all_digest_decisions=PASS")?;
        f.literal("deferred_samples=2")?;
        f.finish()
    }
}
// Owned by one scan only. No worker may see a partial packet or a
// packet preceding the parent's verified DONE + stable post-scan P0.
struct SampleFrame{
    seq:u32,records:[u8;72],strips:Box<[u8]>,k2:Option<K2Tail>,recycle:mpsc::SyncSender<Box<[u8]>>,
}
struct SamplePool{free:mpsc::Receiver<Box<[u8]>>,recycle:mpsc::SyncSender<Box<[u8]>>}
impl SamplePool{
    fn new()->Result<Self>{
        let (recycle,free)=mpsc::sync_channel(pipeline_state::STAGED_LEASES);
        for _ in 0..pipeline_state::STAGED_LEASES{
            recycle.try_send(vec![0;2*(16+32)*K].into_boxed_slice())
                .map_err(|_|anyhow::anyhow!("invalid J buffer capacity"))?;
        }
        Ok(Self{free,recycle})
    }
    fn checkout(&self,seq:u32)->Result<SampleFrame>{
        let strips=self.free.try_recv().context("J buffer lost before scan")?;
        Ok(SampleFrame{seq,records:[0;72],strips,k2:None,recycle:self.recycle.clone()})
    }
}
impl Drop for SampleFrame{
    fn drop(&mut self){
        // One unique owner per box. Disconnection is normal on shutdown.
        // No blocking return or allocation fallback, even on a failed read.
        let _=self.recycle.try_send(std::mem::take(&mut self.strips));
    }
}
impl SampleFrame{
    fn read(mut self,r:&mut BufReader<ChildStdout>)->Result<Self>{
        fn expect(r:&mut BufReader<ChildStdout>,text:String)->Result<()>{
            let mut b=[0;64];
            ensure!(text.len()<=b.len(),"J marker width");
            r.read_exact(&mut b[..text.len()])?;
            ensure!(&b[..text.len()]==text.as_bytes(),"wrong J marker, parent or byte count");
            Ok(())
        }
        let seq=self.seq;
        // This reader may already hold bytes following ACK1. Do not use
        // get_mut, line reads, or untrusted sizes for either binary payload.
        for (tag,out) in [("STRIP",self.strips.as_mut()),("REC",&mut self.records[..])]{
            expect(r,format!("[ADA_{tag}1] {seq} {}\n",out.len()))?;
            r.read_exact(out)?;
            expect(r,format!("[ADA_{tag}_END1] {seq}\n"))?;
        }
        Ok(self)
    }
}
// Diagnostic stderr is a different pipe, with no ordering relative to
// stdout. Never wait for another row. A shortened row has *exactly* one
// grammar. Unknown, partial, non-ASCII or malformed input takes the old
// print path including the original credential sanitizer.
fn k2_detail(row:&[u8],device:u32,active:&mut bool)->Option<()>{
    fn num(s:&str)->Option<u32>{
        if s.is_empty()||(s.len()>1&&s.starts_with('0'))||!s.bytes().all(|b|b.is_ascii_digit()){return None;}
        s.parse().ok()
    }
    fn us(s:&str)->Option<&str>{
        let (a,b)=s.split_once('.')?;
        num(a)?;
        (b.len()==3&&b.bytes().all(|c|c.is_ascii_digit())).then_some(s)
    }
    if row.len()>256{return None;}
    let line=std::str::from_utf8(row).ok()?.strip_suffix('\n')?;
    let line=line.strip_suffix('\r').unwrap_or(line);
    if !line.bytes().all(|b|(32..=126).contains(&b)){return None;}
    let (tag,data)=line.split_once(' ')?;
    if tag=="[QUANT26_GPU]"&&*active{
        let d=num(data.strip_prefix("device=")?.strip_suffix(" rows=1600 cols=4096 cached_F=1 exact_cells=64 PASS")?)?;
        if d!=device{return None;}
        trace!("[KP2] {d}");
        return Some(());
    }
    let (id,rest)=data.strip_prefix("seq=")?.split_once(' ')?;
    let seq=num(id)?;
    if seq==0{return None;}
    match tag{
        "[ADA_L_RANK_Q2_EXACT]" if rest=="compact=1 full_ef=1"=>{
            trace!("[KR2] {seq} 1 1");
            *active=true;
        }
        "[ADA_L_COMM]"=>{
            let (next,t)=rest.strip_prefix("next=")?.split_once(" invite_us=")?;
            let next=num(next)?;
            if next!=0&&next<=seq{return None;}
            let (first,second)=t.split_once(" next_q_us=")?;
            let (invite,quant)=(us(first)?,us(second)?);
            trace!("[KL2] {seq} {next} {invite} {quant}");
        }
        "[ADA_L_WAIT]"=>{
            let wait=us(rest.strip_prefix("post_q_wait_us=")?.strip_suffix(" scope=wall_includes_c09_not_gpu_overlap")?)?;
            trace!("[KD2] {seq} {wait}");
        }
        _=>return None,
    }
    Some(())
}
type OfferNext<'a>=dyn FnMut(&mut ChildStdin,&mut BufReader<ChildStdout>)->Result<u32>+'a;
struct Gpu{ device:u32, child:Arc<Mutex<Child>>, watchdog:Option<watchdog87::Watchdog>, watchdog_active:bool, io_phases:Option<IoPhases>, input:ChildStdin, output:BufReader<ChildStdout>, contract:Option<PayloadContract>, backend:Option<String>, stderr_join:Option<thread::JoinHandle<()>> }
impl Gpu{
    fn start(exe:&Path,idx:u32,k2:bool)->Result<Self>{
        let mut child=Command::new(exe).arg("--gpu-loop-online89").arg(idx.to_string())
            .env_remove("PEARL_WALLET").env_remove("PEARL_POOL_PASS")
            .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn()
            .context("could not start packaged CUDA host adapter")?;
        let input=child.stdin.take().context("missing CUDA stdin")?;
        let output=BufReader::new(child.stdout.take().context("missing CUDA stdout")?);
        let stderr=child.stderr.take().context("missing CUDA stderr")?;
        let stderr_join=thread::spawn(move||{
            let mut r=BufReader::new(stderr);
            let mut active=false;
            let mut row=Vec::new();
            loop{
                row.clear();
                match r.read_until(b'\n',&mut row){
                    Ok(0)=>break,
                    Ok(_) if k2&&k2_detail(&row,idx,&mut active).is_some()=>{},
                    Ok(_)=>trace!("{}",String::from_utf8_lossy(&row).trim_end_matches(['\n','\r'])),
                    Err(e)=>{trace!("[ADA_CUDA_LOG_ERROR] kind={:?} os_code={:?}",e.kind(),e.raw_os_error());break;}
                }
            }
        });
        let child=Arc::new(Mutex::new(child));
        let owned=child.clone();
        let watchdog=watchdog87::Watchdog::start(Duration::from_millis(100),ui::stopping,move|why|{
            trace!("[ADA_CUDA_CHILD_STOP] reason={} target=miner_only",match why{watchdog87::Why::Cancel=>"user_cancel",watchdog87::Why::Deadline=>"io_timeout"});
            if let Ok(mut c)=owned.lock(){let _=c.kill();}
        }).map_err(|e|trace!("[ADA_V87_WATCHDOG_UNAVAILABLE] errno={:?}",e.raw_os_error())).ok();
        Ok(Self{device:idx,child,watchdog,watchdog_active:false,io_phases:None,input,output,contract:None,backend:None,stderr_join:Some(stderr_join)})
    }
    fn io<T>(&mut self, f:impl FnOnce(&mut ChildStdin,&mut BufReader<ChildStdout>)->Result<T>)->Result<T>{
        let profile=self.io_phases.is_some();
        let start=profile.then(Instant::now);
        if self.watchdog_active{
            let ticket=self.watchdog.as_ref().context("missing protected CUDA watchdog")?.arm(IO_DEADLINE)?;
            let arm=start.map_or(0,|t|t.elapsed().as_micros());
            let result=f(&mut self.input,&mut self.output);
            let end=profile.then(Instant::now);
            let status=ticket.finish();
            if let Some(p)=&mut self.io_phases{p.add(arm,end.map_or(0,|t|t.elapsed().as_micros()));}
            if status==watchdog87::Finish::Deadline||ui::stopping(){
                trace!("[ADA_CUDA_CHILD_STOP] reason={} target=miner_only",if ui::stopping(){"user_cancel"}else{"io_timeout_completion"});
                if let Ok(mut child)=self.child.lock(){let _=child.kill();}
                bail!("CUDA operation cancelled or exceeded original watchdog");
            }
            ensure!(status==watchdog87::Finish::Ready,"CUDA operation cancelled or exceeded original watchdog");
            return result;
        }
        let child=self.child.clone();
        let (tx,rx)=mpsc::sync_channel(1);
        let (mut arm,mut finish)=(0,None);
        let result=thread::scope(|s|{
            s.spawn(move||{
                let deadline=Instant::now()+IO_DEADLINE;
                loop{
                    let left=deadline.saturating_duration_since(Instant::now());
                    if ui::stopping()||left.is_zero(){
                        trace!("[ADA_CUDA_CHILD_STOP] reason={} target=miner_only",if ui::stopping(){"user_cancel"}else{"io_timeout"});
                        if let Ok(mut child)=child.lock(){let _=child.kill();}
                        break;
                    }
                    match rx.recv_timeout(left.min(Duration::from_millis(100))){
                        Ok(())|Err(mpsc::RecvTimeoutError::Disconnected)=>break,
                        Err(mpsc::RecvTimeoutError::Timeout)=>{}
                    }
                }
            });
            arm=start.map_or(0,|t|t.elapsed().as_micros());
            let r=f(&mut self.input,&mut self.output);
            finish=profile.then(Instant::now);
            let _=tx.send(()); r
        });
        if let Some(p)=&mut self.io_phases{p.add(arm,finish.map_or(0,|t|t.elapsed().as_micros()));}
        result
    }
    fn exchange_contract(w:&mut ChildStdin,r:&mut BufReader<ChildStdout>)->Result<PayloadContract>{
        w.write_all(b"P 0\n")?;w.flush()?;
        let mut receipt=[0u8;40];
        r.read_exact(&mut receipt).context("payload is missing the online v1 capability handshake")?;
        PayloadContract::parse(&receipt)
    }
    fn handshake(&mut self,flow:pipeline::HostFlow)->Result<()>{
        use pipeline::HostFlow::*;
        ensure!(self.contract.is_none(),"CUDA session already negotiated");
        let pin=self.io(Self::exchange_contract)?;
        trace!("[ADA_PAYLOAD] c_abi=1 pipe=1 algorithm={} sm=89 geometry=1600x10240x4096 tile=16x32 gates=0x{:x}",pin.revision,pin.gates);
        // This is a capability check, not a claim about the selected
        // CUDA variant. Its build marker comes from actual job admission.
        ensure!(pin.revision==83||pin.revision==100||pin.revision==101||pin.revision==102||pin.revision==103||pin.revision==104||pin.revision==105||pin.revision==106||pin.revision==107||pin.revision==108||pin.revision==109||pin.revision==110||pin.revision==111||pin.revision==112||pin.revision==113||pin.revision==114||pin.revision==115||pin.revision==116||pin.revision==117||pin.revision==118||pin.revision==119||pin.revision==120||pin.revision==121,"payload revision {} is not supported; expected 83, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, or 121",pin.revision);
        match flow{
            K2IoV1=>{
                ensure!(pin.gates==K2_GATES,"K2 requires gates=0x{K2_GATES:08x}; got 0x{:08x}",pin.gates);
                ensure!(self.output.buffer().is_empty(),"unexpected data after initial K2 handshake");
            }
            StagedPair2L4IoAbNextFrameV1=>{
                let need=NEXT_A_CAP|SAMPLE_FRAME_CAP;
                ensure!(pin.gates&need==need,"frame-v1 requires both NEXT-A and sample frames; got gates=0x{:08x}",pin.gates);
            }
            StagedPair2L4IoAbNextV1=>ensure!(pin.gates&NEXT_A_CAP!=0,
                "next-v1 requires NEXT-A; got gates=0x{:08x}",pin.gates),
            StagedPair2V1|StagedPair2L4V1|StagedPair2L4IoV1|StagedPair2L4IoAbV1=>{}
        }
        self.contract=Some(pin);
        Ok(())
    }
    fn active(&self)->Result<(u32,&str)>{
        Ok((self.contract.context("CUDA session has no contract")?.revision,
            self.backend.as_deref().context("CUDA session has no admitted backend")?))
    }
    fn quant(&mut self,seq:u32,rows:usize,raw:&[u8],no:&OperandNoise,meta:&[[u32;3]],admission:bool)->Result<Vec<u8>>{
        ensure!(raw.len()==rows*K&&no.e.len()==rows*32&&no.f.len()==K*32&&meta.len()==rows,"CUDA quantization input length mismatch");
        let payload:Vec<u8>=meta.iter().flat_map(|r|r.iter().flat_map(|x|x.to_le_bytes())).collect();
        self.io(|w,r|Self::write_quant(w,r,seq,rows,raw,no,&payload,admission))
    }
    fn write_quant(w:&mut ChildStdin,r:&mut BufReader<ChildStdout>,seq:u32,rows:usize,
        raw:&[u8],no:&OperandNoise,payload:&[u8],admission:bool)->Result<Vec<u8>>{
            ensure!(raw.len()==rows*K&&no.e.len()==rows*32&&no.f.len()==K*32&&payload.len()==rows*12,"invalid Q frame");
            writeln!(w,"Q {rows} {seq} {}",u8::from(admission))?;
            w.write_all(&no.e)?;w.write_all(&no.f)?;w.write_all(raw)?;w.write_all(payload)?;w.flush()?;
            if admission{let mut out=vec![0;rows*K];r.read_exact(&mut out)?;Ok(out)}
            else{Self::ack_io(r)?;Ok(Vec::new())}
    }
    fn ack_io(r:&mut BufReader<ChildStdout>)->Result<()>{
        let mut b=[0u8];r.read_exact(&mut b)?;
        ensure!(b[0]==0xa7,"incorrect CUDA resident acknowledgement");Ok(())
    }
    fn stage(&mut self,cmd:char,seq:u32)->Result<()>{
        self.io(|w,r|{writeln!(w,"{cmd} {seq}")?;w.flush()?;Self::ack_io(r)})
    }
    fn scan(&mut self,seq:u32,path:&Path,admission:bool)->Result<()>{
        self.scan_with(seq,ScanInput::Files(path),admission,None,None).map(|_|())
    }
    fn scan_with(&mut self,seq:u32,request:ScanInput<'_>,admission:bool,mut offer:Option<&mut OfferNext<'_>>,pool:Option<&SamplePool>)->Result<Option<SampleFrame>>{
        let device=self.device;
        let k2=matches!(request,ScanInput::K2(_));
        let pin=self.contract.context("CUDA scan without a negotiated contract")?;
        let window=offer.is_some();
        ensure!(!window||(!admission&&(pin.revision==83||pin.revision==100||pin.revision==101||pin.revision==102||pin.revision==103||pin.revision==104||pin.revision==105||pin.revision==106||pin.revision==107||pin.revision==108||pin.revision==109||pin.revision==110||pin.revision==111||pin.revision==112||pin.revision==113||pin.revision==114||pin.revision==115||pin.revision==116||pin.revision==117||pin.revision==118||pin.revision==119||pin.revision==120||pin.revision==121)&&(pin.gates&NEXT_A_CAP)!=0&&self.backend.is_some()),
            "unnegotiated A window");
        let framed=pool.is_some();
        ensure!(!framed||(window&&pin.gates&SAMPLE_FRAME_CAP!=0),"unnegotiated J samples");
        enum Command<'a>{Files(char,&'a str),K2(Vec<u8>)}
        let command=match request{
            ScanInput::Files(path)=>{
                let path=path.to_str().context("Windows temporary path is not Unicode; choose an ASCII TEMP path")?;
                ensure!(path.is_ascii()&&!path.contains(['\r','\n']),"set TEMP to an ASCII Windows path");
                ensure!(!framed||(!path.is_empty()&&!path.contains('\0')&&
                    seq.to_string().len()+2+path.len()<=32767),"invalid J parent path or line width");
                let kind=if framed{'J'}else if window{'L'}else{'B'};
                Command::Files(kind,path)
            }
            ScanInput::K2(raw)=>{
                ensure!(framed&&pin.gates==K2_GATES&&self.backend.as_deref()==Some(K2_BACKEND)&&seq!=0,
                    "unnegotiated K2 transport");
                let mut bytes=Vec::with_capacity(184);
                writeln!(&mut bytes,"K 1\nC {seq} 157")?;
                bytes.extend_from_slice(raw);
                Command::K2(bytes)
            }
        };
        // Obtain capacity before any command bytes leave. A missing slot
        // is a fatal ownership violation, never a reason to use L or B.
        let mut slot=pool.map(|p|p.checkout(seq)).transpose()?;
        let started=framed.then(Instant::now);
        let mut timing=K2Timing::default();
        let (mode,packet)=self.io(|w,r|{
            let mut packet:Option<SampleFrame>=None;
            let mut delayed=[String::new(),String::new(),String::new()];
            let mut prep=None;
            match command{
                Command::Files(kind,path)=>writeln!(w,"{kind} 1\n{seq} {path}")?,
                Command::K2(bytes)=>w.write_all(&bytes)?,
            }
            w.flush()?;
            let mut pending=None;
            let mut closed=!window;
            let mut admitted=false;
            for receipt in 0..128{
                let mut line=String::new();
                ensure!((&mut *r).take(8193).read_line(&mut line)?>0&&line.len()<=8192&&line.ends_with('\n'),"CUDA worker ended or returned an invalid receipt");
                if framed{
                    // ACK1 is followed immediately by J samples, plus K2 hits and stats if selected.
                    // After them accept only the bounded parent completion sequence.
                    const ORDER:[&str;8]=["[GPU_BATCH28] ","[ADA_NEXT_A1] ","[ADA_NEXT_ACK1] ",
                        "[ADA_C09] ","[ADA_V64_PREP] ","[SCAN_QUEUE28] ","[QUEUE_BATCH28] ","[ADA_DONE_V1] "];
                    ensure!(ORDER.get(receipt).is_some_and(|s|line.starts_with(*s))&&
                        line.trim_end_matches('\n').bytes().all(|b|(32..=126).contains(&b)),
                        "unexpected J receipt");
                    match receipt{
                        0 if k2=>ensure!(line==format!("[GPU_BATCH28] device={device} independent_jobs=1\n"),
                            "invalid K2 device or batch size"),
                        3 if k2=>K2Prep::c09(&line,seq)?,
                        4 if k2=>prep=Some(K2Prep::v64(&line,seq)?),
                        5 if k2=>prep.as_ref().context("missing K2 preparation receipt")?.check_scan(
                            &line,seq,device,packet.as_ref().and_then(|p|p.k2.as_ref())
                                .context("incomplete K2 hits and stats")?)?,
                        6 if k2=>prep.take().context("missing K2 scan receipt")?.check_queue(&line,device)?,
                        0=>ensure!(line.ends_with(" independent_jobs=1\n"),"invalid J batch size"),
                        3|4=>ensure!(line.starts_with(&format!("{}seq={seq} ",ORDER[receipt])),
                            "J summary from wrong parent"),
                        5=>ensure!(line.contains(&format!(" seq={seq} backend=SCAN32_4x2_V82_B_LUT_TRANSPOSE "))&&
                            line.ends_with(" all_digest_decisions=PASS deferred_samples=2\n"),
                            "J missing parent digest gate"),
                        6=>ensure!(line.contains(" jobs=1 "),"invalid J completion count"),
                        _=>{},
                    }
                }else{
                    ensure!(!line.starts_with("[ADA_STRIP")&&!line.starts_with("[ADA_REC"),
                        "sample frame on legacy command");
                }
                let line=if framed&&receipt<3{
                    delayed[receipt]=line;
                    delayed[receipt].as_str()
                }else if k2&&(3..8).contains(&receipt){
                    timing.0[receipt-3]=line;
                    timing.0[receipt-3].as_str()
                }else{
                    trace!("{}",line.trim_end_matches(['\n','\r']));
                    line.as_str()
                };
                if line.starts_with("[ADA_NEXT_A1]"){
                    ensure!(window&&!closed&&pending.is_none()&&line==format!("[ADA_NEXT_A1] {seq}\n"),
                        "out-of-order A invitation");
                    let next=offer.take().context("duplicate A invitation")?(w,r)?;
                    ensure!(next==0||next>seq,"non-increasing nested A sequence");
                    pending=Some(next);
                    continue;
                }
                if line.starts_with("[ADA_NEXT_ACK1]"){
                    let next=pending.take().context("unpaired A receipt")?;
                    ensure!(!closed&&line==format!("[ADA_NEXT_ACK1] {seq} {next}\n"),"wrong A receipt");
                    closed=true;
                    if framed{
                        let mut received=slot.take().context("duplicate J packet")?.read(r)?;
                        if let ScanInput::K2(raw)=request{
                            received.k2=Some(K2Tail::read(r,seq,raw,&received.records)?);
                        }
                        packet=Some(received);
                        // Device/batch and invitation are fixed and fully
                        // checked for K2; preserve the actual ACK1 on disk.
                        for log in &delayed[if k2{2}else{0}..]{trace!("{}",log.trim_end());}
                    }
                    continue;
                }
                if line.starts_with("[ADA_CUDA_ADMISSION] "){
                    let fields:Vec<_>=line.split_whitespace().collect();
                    admitted=fields.last()==Some(&"PASS")&&fields.contains(&"all_tiles=32000")&&fields.contains(&"official_samples=16")&&fields.contains(&"exact_hit_sets=1")&&fields.contains(&"digest_disabled_hits=1");
                }
                if let Some(mode)=line.trim_end().strip_prefix("[ADA_DONE_V1] "){
                    ensure!(closed&&pending.is_none()&&offer.is_none(),"incomplete A window");
                    ensure!(!mode.is_empty()&&mode.len()<=96&&mode.bytes().all(|b|b.is_ascii_alphanumeric()||b"_.-".contains(&b))&&(!admission||admitted),
                        "invalid CUDA production backend receipt or missing real-job gate");
                    // Quote the same child after completion and before any
                    // result can reach workers, within the original I/O deadline.
                    ensure!(framed==packet.is_some()&&(!framed||line==format!("[ADA_DONE_V1] {mode}\n")),
                        "incomplete J transaction");
                    ensure!(!k2||(mode==K2_BACKEND && r.buffer().is_empty() &&
                        packet.as_ref().is_some_and(|p|p.k2.is_some())),"unexpected K2 data before P0");
                    pin.verify_stable(Self::exchange_contract(w,r)?)?;
                    // Persistent pipe: never wait for EOF or read a future ACK.
                    ensure!(!k2||r.buffer().is_empty(),"unexpected K2 data after P0");
                    return Ok((mode.to_owned(),packet));
                }

            }
            bail!("CUDA worker produced no bounded completion receipt")
        })?;
        if let Some(t)=started{
            ensure!(t.elapsed()<IO_DEADLINE&&!ui::stopping(),"cancelled or late J transaction");
        }
        pin_backend(&mut self.backend,mode,admission)?;
        if k2{timing.publish(seq);} // only after complete DONE, P0 and deadline
        if admission{
            let (revision,backend)=self.active()?;
            trace!("[ADA_BACKEND] revision={revision} name={backend}");
        }
        Ok(packet)
    }
}
impl Drop for Gpu{
    fn drop(&mut self){
        if let Ok(mut c)=self.child.lock(){let _=c.kill();let _=c.wait();}
        if let Some(reader)=self.stderr_join.take(){let _=reader.join();}
    }
}
#[derive(Default)]
struct Stats{k2_start:Option<Instant>,computed:Option<u64>,work:u64,stale_jobs:u64,hits:u64,policy:u64,verified:u64,stale_shares:u64,limited:u64,sent:u64,accepted:u64,rejected:u64,unknown:u64,last_valid_epoch:Option<u64>}
impl Stats{
    // Pair-verified computation is not settlement, acceptance or proof credit.
    fn computed(&mut self,waiting:bool){
        if let Some(n)=self.computed.as_mut(){*n+=1;ui::settlement(*n,waiting);}
    }
    fn settlement(&self,waiting:bool){
        if let Some(n)=self.computed{ui::settlement(n,waiting);}
    }
    fn update_console(&self){ui::counters(self.work,self.accepted,self.rejected);}
    fn log(&self,secs:f64,current_epoch:Option<u64>){
        if let Some(n)=self.computed{
            trace!("[ADA_PAIR_COMPUTE] pairs={n} settled={} pair_TMAC_s={:.6} wall_s={secs:.3} scope=current_at_retire_not_credit",
                self.work,n as f64*MACS as f64/1e12/secs.max(0.001));
        }
        let last=current_epoch.or(self.last_valid_epoch);
        let epoch=last.unwrap_or(0);
        let job_seen=u8::from(last.is_some());
        trace!("[ADA_LIVE] epoch={epoch} job_seen={job_seen} wall_s={secs:.3} online_TMAC_s={:.6} valid_groups={} stale_groups={} digest_hits={} policy_skips={} locally_verified={} stale_shares={} rate_limited={} submitted={} accepted={} rejected={} unknown={}",self.work as f64*MACS as f64/1e12/secs.max(0.001),self.work,self.stale_jobs,self.hits,self.policy,self.verified,self.stale_shares,self.limited,self.sent,self.accepted,self.rejected,self.unknown);
    }
}
fn code(r:&Value)->Option<i64>{r["error"]["code"].as_i64().or_else(||r["error"].get(0)?.as_i64())}
fn hit_file(path:&Path,idx:u32)->Result<Vec<u8>>{
    let p=path.join(format!("gpu-{idx}.bin"));
    ensure!(fs::metadata(&p)?.len()<=36*TILES as u64,"oversize CUDA hit file");
    let r=fs::read(p)?;ensure!(r.len()%36==0&&r.len()<=36*TILES,"invalid CUDA hit file");
    let mut seen=BTreeSet::new();
    for hit in r.chunks_exact(36){
        let id=u32::from_le_bytes(hit[..4].try_into()?) as usize;
        ensure!(id<TILES&&seen.insert(id),"CUDA duplicate or out-of-range hit");
    }
    Ok(r)
}
// Only the controller drives the network and controller queues. A proof may
// borrow the exact Work and digest only until this call joins. No credential,
// socket, rate limiter, callbacks or ledger reference reaches the worker.
fn proof_with_progress(committed:&work::Work,id:usize,got:&[u8],wire:&mut Wire,
    stats:&mut Stats,open:&impl Fn()->bool,quit:&std::sync::atomic::AtomicBool,step:&mut Progress<'_>,sequence:u32,epoch:u64)
    ->Result<Option<Vec<u8>>>{
    ensure!(id<TILES && got.len()==32,"invalid share proof request");
    let begin=Instant::now();
    thread::scope(|scope|->Result<Option<Vec<u8>>>{
        let owner=thread::Builder::new().name("ada-proof".into()).spawn_scoped(scope,move||{
            let t=Instant::now();
            let result=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||
                committed.proof_bytes(id,got)))
                .unwrap_or_else(|_|Err(anyhow::anyhow!("official proof owner panicked")));
            if result.is_err(){quit.store(true,Ordering::Release);}
            (result,t.elapsed().as_micros())
        }).context("start official proof owner")?;
        let mut ticks=0u64;
        let pumping=(||->Result<()>{
            while !owner.is_finished() && open(){
                // There is no pending ACK while proving. The ACK owner, if
                // used later, must instead drive its own reply-aware drain.
                let ready=wire.ready()?;
                if owner.is_finished() || !open(){break;}
                step(wire,stats,ready)?;
                ticks+=1;
            }
            Ok(())
        })();
        // Never detach. A started proof disagreement is fatal even if the
        // epoch changed or pump failed. Ctrl+C stops dispatch, not join.
        let (result,worker_us)=owner.join().map_err(|_|anyhow::anyhow!("official proof owner panicked"))?;
        let bytes=result.context("official hit proof")?;
        pumping?;
        trace!("[ADA_SHARE_PROOF] epoch={epoch} seq={sequence} worker_us={worker_us} owner_wall_us={} ticks={ticks} joined=1",begin.elapsed().as_micros());
        Ok(bytes)
    })
}
struct GroupWall{prepare_us:u128,gpu_batch_us:u128,verify_samples_us:u128}
fn settle(cfg:&Settings,wire:&mut Wire,stats:&mut Stats,start:Instant,epoch:u64,sequence:u32,job:&Job,
    committed:&work::Work,hits:Vec<u8>,quit:&std::sync::atomic::AtomicBool,wall:GroupWall,next_send:&mut Option<Instant>,
    mut progress:Option<&mut Progress<'_>>)->Result<()>{
    ensure!(wire.ack_mode==progress.is_some(),"wrong share settlement route");

    // A parallel official-check failure blocks new sends and credits. An
    // already sent share still consumes its one original ACK, never retries.
    let open=||!quit.load(Ordering::Acquire)&&!ui::stopping()&&(cfg.seconds==0||start.elapsed()<Duration::from_secs(cfg.seconds));
    let live=|wire:&mut Wire|->Result<bool>{
        Ok(wire.ready()?&&wire.epoch==epoch&&wire.current.as_ref().is_some_and(|now|now.same(job)))
    };
    let count=hits.len()/36;
    stats.hits+=count as u64;
    if !live(wire)?{
        stats.stale_jobs+=1;stats.stale_shares+=count as u64;
        trace!("[ADA_STALE] epoch={epoch} stage=post_scan hits={count} credited=0");
        return Ok(());
    }
    stats.computed(count!=0);
    let mut verify_shares_us=0u128;
    let mut submit_us=0u128;
    for rec in hits.chunks_exact(36){
        if !open(){break;}
        if !live(wire)?{stats.stale_shares+=1;continue;}
        let id=u32::from_le_bytes(rec[..4].try_into()?) as usize;
        let t=Instant::now();
        let bytes=if cfg.proof_flow{
            ensure!(wire.awaiting.is_none(),"proof attempted while another share is pending");
            let step=progress.as_deref_mut().context("scoped proof without a controller")?;
            proof_with_progress(committed,id,&rec[4..],wire,stats,&open,quit,step,sequence,epoch)?
        }else{committed.proof_bytes(id,&rec[4..])?};
        verify_shares_us+=t.elapsed().as_micros();
        let Some(bytes)=bytes else{stats.policy+=1;continue;};
        stats.verified+=1;
        if next_send.is_some_and(|d|Instant::now()<d){stats.limited+=1;continue;}
        let params=json!({"job_id":job.id,"plain_proof":STANDARD.encode(bytes)});
        if !open(){break;}
        if !live(wire)?{stats.stale_shares+=1;continue;}
        if !open(){break;}
        let t=Instant::now();
        let rid=match wire.send("mining.submit",params){Ok(id)=>id,Err(e)=>{stats.unknown+=1;return Err(e);}};
        let sent=Instant::now();
        *next_send=Some(sent+Duration::from_secs(2));
        stats.sent+=1;
        let mut stopped=None;
        let result=if let Some(step)=progress.as_deref_mut(){
            let ticket=SubmitTicket{session:wire.session,id:rid,epoch,seq:sequence,sent};
            trace!("[ADA_ACK_BEGIN] session={} epoch={epoch} seq={sequence} id={rid} write_us={} bound_ms=30000",
                ticket.session,t.elapsed().as_micros());
            wire.wait_submit(&ticket,stats,step,&mut stopped)
        }else{wire.ack(rid,"submit_read")};
        let reply=match result{
            Ok(x)=>x,
            Err(e)=>{
                stats.unknown+=1;
                if wire.ack_mode{trace!("[ADA_ACK_UNKNOWN] epoch={epoch} seq={sequence} id={rid} replay=0");}
                // Worker mismatch wins over a subsequent transport failure.
                return Err(stopped.unwrap_or(e));
            }
        };
        submit_us+=t.elapsed().as_micros();
        if reply["result"]==true&&reply["error"].is_null(){
            stats.accepted+=1;stats.update_console();trace!("[ADA_SHARE] epoch={epoch} result=accepted");
        }else{
            stats.rejected+=1;stats.update_console();let c=code(&reply);
            trace!("[ADA_SHARE] epoch={epoch} result=rejected code={c:?}");
            ensure!(c==Some(21),"locally verified share rejected by pool (non-stale code)");
        }
        if let Some(e)=stopped{return Err(e);}
    }
    if !open(){return Ok(());}
    if !live(wire)?{
        stats.stale_jobs+=1;
        trace!("[ADA_STALE] epoch={epoch} stage=post_verification credited=0");
        return Ok(());
    }
    if cfg.ack_mode&&!open(){return Ok(());}
    credit(stats,epoch,sequence,count,wall,verify_shares_us,submit_us,quit)
}
fn credit(stats:&mut Stats,epoch:u64,sequence:u32,count:usize,wall:GroupWall,
    verify_shares_us:u128,submit_us:u128,quit:&std::sync::atomic::AtomicBool)->Result<()>{
    let GroupWall{prepare_us,gpu_batch_us,verify_samples_us}=wall;
    ensure!(!quit.load(Ordering::Acquire),"verification stopped before credit");
    stats.work+=1;
    // Capture credit *here*, never infer it from a queue, verified count,
    // or later timeline. Retain the original detailed share line too.
    let credited_at=stats.k2_start.map(|origin|origin.elapsed().as_micros());
    stats.update_console();
    if let Some(at)=credited_at{
        trace!("[KC2] {epoch} {sequence} {} {at} {count} {prepare_us} {gpu_batch_us} {verify_samples_us} {verify_shares_us} {submit_us}",stats.work);
    }
    if credited_at.is_none()||count!=0{
        trace!("[ADA_GROUP] epoch={epoch} seq={sequence} macs={MACS} hits={count} prepare_us={prepare_us} gpu_batch_us={gpu_batch_us} verify_samples_us={verify_samples_us} verify_shares_us={verify_shares_us} submit_us={submit_us}");
    }
    Ok(())
}
fn session(s:&Settings,engine:&Path,start:Instant,session_id:u64,stats:&mut Stats)->Result<()>{
        ui::phase(ui::Phase::Starting);
        let mut gpu=Gpu::start(engine,s.gpu,s.host_flow.is_some_and(pipeline::HostFlow::k2))?;
        if let Err(e)=gpu.handshake(s.host_flow.context("unresolved host flow")?){
            if !ui::stopping(){
                eprintln!("CUDA handshake failed before pool login: {e}. Use the matching fp8-engine.exe and fp8-payload.dll.");
            }
            return Err(e);
        }
        let mut wire=Wire::open(&s.pool)?;
        wire.ack_mode=s.ack_mode;
        wire.session=session_id;
        wire.epoch=session_id.checked_mul(1u64<<32).context("session epoch overflow")?;
        let result=(||->Result<()>{
        let rid=wire.send("mining.authorize",json!({"wallet":s.wallet,"worker":s.worker,"pass":s.password,"agent":"Pearl-Ada-Online/1","encoding":["plain"]}))?;
        let ack=wire.ack(rid,"authorize_read")?;
        ensure!(ack["result"]==true&&ack["error"].is_null(),"pool authorization rejected; code={:?}",code(&ack));
        ensure!(ack["encoding"].is_null()||ack["encoding"]=="plain","pool chose unsupported proof encoding");
        trace!("[ADA_POOL_READY] cert=4 encoding=plain network=testnet");
        ui::phase(ui::Phase::Waiting);
        let mut cache=work::Resident::default();
        let mut sequence=0u32;
        let mut last_job=Instant::now();
        while !ui::stopping()&&(s.seconds==0||start.elapsed()<Duration::from_secs(s.seconds)){
            if !wire.ready()?||wire.current.is_none(){
                if let Some(v)=wire.read("job_read",last_job)?{wire.notice(&v)?;}
                ensure!(last_job.elapsed()<Duration::from_secs(90),"no valid V4 work available");
                continue;
            }
            let job=wire.current.clone().context("missing authorized V4 job")?;
            let epoch=wire.epoch;
            ui::phase(ui::Phase::Qualifying);
            last_job=Instant::now();
            sequence=sequence.checked_add(1).context("worker sequence overflow")?;
            let dir=Scratch::create()?;
            if s.host_flow.is_some_and(pipeline::HostFlow::k2){cache.request_pair8();}
            let _committed=work::prepare(job.header,job.parent,job.bits,&dir.0,true,&mut cache,
                |m,raw,no,meta,cal|gpu.quant(sequence,m,raw,no,meta,cal),|message|trace!("{message}"))?;
            gpu.stage('F',sequence)?;
            if !wire.ready()?||wire.epoch!=epoch{
                gpu.stage('D',sequence)?;
                stats.stale_jobs+=1;
                trace!("[ADA_STALE] epoch={epoch} stage=post_prepare credited=0");
                continue;
            }
            gpu.scan(sequence,&dir.0,true)?;
            let (revision,backend)=gpu.active()?;
            ensure!((revision==83||revision==100||revision==101||revision==102||revision==103||revision==104||revision==105||revision==106||revision==107||revision==108||revision==109||revision==110||revision==111||revision==112||revision==113||revision==114||revision==115||revision==116||revision==117||revision==118||revision==119||revision==120||revision==121)&&backend=="SCAN32_4x2_V82_B_LUT_TRANSPOSE",
                "fixed V121/V92 requires admitted V82/V121 backend, payload ABI revision 83, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, or 121");
            ui::phase(ui::Phase::Mining);
            trace!("[ADA_ADMISSION] epoch={epoch} gpu_all_tiles={TILES} official_samples=16 credit=0 PASS");
            return pipeline::run(s,&mut wire,stats,start,gpu,cache,sequence,None);
        }
        stats.log(start.elapsed().as_secs_f64(),wire.last_valid_epoch);Ok(())
        })();
        stats.last_valid_epoch=wire.last_valid_epoch.or(stats.last_valid_epoch);
        result
}
fn run(s:Settings,engine:PathBuf)->Result<()>{
    let start=Instant::now();
    let deadline=(s.seconds!=0).then(||start+Duration::from_secs(s.seconds));
    let mut stats=Stats{k2_start:s.host_flow.is_some_and(pipeline::HostFlow::k2).then_some(start),computed:s.ack_mode.then_some(0),..Stats::default()};
    stats.settlement(false);
    let mut session_id=0u64;
    let mut delay=1;
    loop{
        if ui::stopping(){return Ok(());}
        let previous=stats.work;
        match session(&s,&engine,start,session_id,&mut stats){
            Ok(())=>return Ok(()),
            Err(e) if e.is::<PoolFault>()=>{
                if ui::stopping(){return Ok(());}
                ui::phase(ui::Phase::Reconnecting);
                trace!("[ADA_NET] status=retry session={session_id} {e}");
                if stats.work>previous{delay=1;}
                let Some(next_id)=session_id.checked_add(1) else{bail!("session number overflow")};
                ensure!(next_id<=u32::MAX as u64,"session number overflow");
                session_id=next_id;
                stats.log(start.elapsed().as_secs_f64(),None);
                let mut pause=Duration::from_secs(delay);
                if let Some(d)=deadline{
                    pause=pause.min(d.saturating_duration_since(Instant::now()));
                    if pause.is_zero(){return Ok(());}
                }
                trace!("[ADA_RECONNECT] session={session_id} delay_s={} unacknowledged_proofs_not_replayed=1",pause.as_secs());
                ui::sleep_cancelable(pause);
                if deadline.is_some_and(|d|Instant::now()>=d){return Ok(());}
                delay=(delay*2).min(15);
            }
            Err(e)=>{stats.log(start.elapsed().as_secs_f64(),None);return Err(e);}
        }
    }
}
fn real_main()->Result<bool>{
    let Some(s)=settings()? else{return Ok(true);};
    ensure!(cfg!(target_os="windows"),"online release requires Windows x64 mode");
    ensure!(work::v86_has_avx2(),"fixed V92 requires AVX2; refusing a scalar fallback");
    let parent=std::env::current_exe()?.parent().context("standalone miner must have a home directory")?.to_path_buf();
    let exe=parent.join(OsString::from("fp8-engine.exe"));
    ensure!(exe.is_file()&&parent.join("fp8-payload.dll").is_file(),"extract all three binaries together");
    let ui=ui::Console::open(s.gpu,&s.wallet,&s.password,MACS).context("cannot open diagnostic log")?;
    let result=run(s,exe);
    let ok=result.is_ok()||ui::stopping();
    if let Err(e)=result{trace!("[ADA_SESSION_END] user_cancelled={} detail={e:#}",u8::from(ui::stopping()));}
    ui.finish(ok,MACS);
    Ok(ok)
}
fn main()->std::process::ExitCode{
    match real_main(){
        Ok(true)=>std::process::ExitCode::SUCCESS,
        Ok(false)=>std::process::ExitCode::FAILURE,
        Err(e)=>{eprintln!("Could not start: {e}");std::process::ExitCode::FAILURE}
    }
}

#[cfg(test)]
mod pipeline_wire_tests{
    use super::*;
    use std::net::TcpListener;
    #[test]
    fn half_frame_blocks_gating_and_new_target_invalidates_old_lease(){
        let listener=TcpListener::bind("127.0.0.1:0").unwrap();
        let socket=TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (mut peer,_)=listener.accept().unwrap();
        let gate=Arc::new(AtomicU64::new(0));
        let job=Job{id:"test-only".into(),header:IncompleteBlockHeader::default(),
            parent:BlockHeader::default(),bits:0x1d00ffff};
        let old=pipeline_state::Key{seq:1,epoch:11,bits:job.bits};
        let mut w=Wire{ack_mode:false,session:0,awaiting:None,socket,rx:Vec::new(),next_id:0,epoch:11,last_valid_epoch:Some(11),current:Some(job),
            pipeline_epoch:Some(gate.clone())};
        assert!(w.ready().unwrap());assert_eq!(gate.load(Ordering::Acquire),11);
        peer.write_all(br#"{"method":"mining.set_difficulty","params":{"share_bits":"#).unwrap();
        let end=Instant::now()+Duration::from_secs(2);
        while w.ready().unwrap(){assert!(Instant::now()<end);thread::sleep(Duration::from_millis(1));}
        assert_eq!(w.epoch,11);assert_eq!(gate.load(Ordering::Acquire),0);
        assert!(!old.current(w.epoch,w.current.as_ref().unwrap().bits,false));
        peer.write_all(b"486604735}}\n").unwrap(); // 0x1d00ffbf: changed effective target
        let end=Instant::now()+Duration::from_secs(2);
        while !w.ready().unwrap(){assert!(Instant::now()<end);thread::sleep(Duration::from_millis(1));}
        assert_eq!(w.epoch,12);assert_eq!(gate.load(Ordering::Acquire),12);
        assert_ne!(w.current.as_ref().unwrap().bits,old.bits);
        assert!(!old.current(w.epoch,w.current.as_ref().unwrap().bits,true));
    }
}

#[cfg(test)]
mod payload_contract_tests{
    use super::*;
    fn receipt(revision:u32,pipe:u32,gates:u32,m:u32)->Vec<u8>{
        b"ADAPONL1".iter().copied().chain([pipe,revision,m,10240,4096,16,32,gates].into_iter().flat_map(u32::to_le_bytes)).collect()
    }
    #[test]
    fn arbitrary_positive_revision_and_additional_stable_caps_are_accepted(){
        for r in [60,64,2147483648,u32::MAX]{
            let raw=receipt(r,1,0x80000007,1600);
            let got=PayloadContract::parse(&raw).unwrap();
            assert_eq!(got,PayloadContract{revision:r,gates:0x80000007});
            assert!(got.verify_stable(PayloadContract::parse(&raw).unwrap()).is_ok());
        }
    }
    #[test]
    fn wrong_pipe_geometry_required_capabilities_width_or_magic_fail(){
        for raw in [receipt(0,1,7,1600),receipt(64,2,7,1600),receipt(64,1,3,1600),receipt(64,1,7,1599)]{
            assert!(PayloadContract::parse(&raw).is_err());
        }
        let mut raw=receipt(64,1,7,1600);
        assert!(PayloadContract::parse(&raw[..39]).is_err());
        raw[0]=b'X';assert!(PayloadContract::parse(&raw).is_err());
    }
    #[test]
    fn revision_caps_and_backend_must_not_drift_after_admission(){
        let accepted=PayloadContract::parse(&receipt(64,1,7,1600)).unwrap();
        assert!(accepted.verify_stable(PayloadContract::parse(&receipt(65,1,7,1600)).unwrap()).is_err());
        assert!(accepted.verify_stable(PayloadContract::parse(&receipt(64,1,15,1600)).unwrap()).is_err());
        let mut pin=None;
        assert!(pin_backend(&mut pin,"Blaze99.experimental".into(),false).is_err());
        assert!(pin_backend(&mut pin,"Blaze99.experimental".into(),true).is_ok());
        assert!(pin_backend(&mut pin,"Blaze99.experimental".into(),false).is_ok());
        assert!(pin_backend(&mut pin,"Blaze99.experimental".into(),true).is_err());
        assert!(pin_backend(&mut pin,"Else".into(),false).is_err());
        assert!(pin_backend(&mut None,"unsafe\nmode".into(),true).is_err());
    }
}

#[cfg(test)]
#[test]
fn production_match_fingerprint_includes_effective_target_and_job_identity(){
    let a=Job{id:"fixture".into(),header:IncompleteBlockHeader::default(),parent:BlockHeader::default(),bits:0x1d00ffff};
    let mut b=a.clone();
    assert_eq!(a.match_id(),b.match_id());
    assert_eq!(a.match_id().len(),32);
    assert!(a.match_id().bytes().all(|v|v.is_ascii_hexdigit()));
    b.bits^=1;assert_ne!(a.match_id(),b.match_id());
    b.bits=a.bits;b.id.push('x');assert_ne!(a.match_id(),b.match_id());
}
