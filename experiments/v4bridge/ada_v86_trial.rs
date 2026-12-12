//! Rank32-only CPU trial. Arms are genuine normal groups, never repeated or
//! re-credited. Qualification compares candidate and c205 on the same bytes.
use super::v86_cpu::{Point,TickDiff};
use super::work::V86Mode as Mode;
const WARM:usize=6;
pub const N:usize=32;
const TOTAL:usize=WARM+N;
const QUAL_MAX:usize=8;
const LIMIT_US:u128=45_000_000;
const MIN_SEQ:u32=224;
const ATTEMPTS:u8=2;
type Job=(u64,u32);
#[derive(Clone,Copy,Debug,Default)]
pub struct Stamp{pub generation:u32,pub mode:Mode}
#[derive(Clone,Copy,Debug,Default)]
pub struct Sample{
    pub seq:u32,pub end:u128,pub verify:u128,pub rank_us:u128,pub point:Option<Point>,
    pub calls:u32,pub fast:u32,pub qa:u32,pub qb:u32,pub rejected:bool,
}
#[derive(Clone,Copy,Debug,Default)]
pub struct Arm{pub wall:u128,pub rank_us:u128,pub p95:u128,pub ticks:TickDiff}
#[derive(Debug)]
pub enum Event{
    None, Begin(u8), Qualifies, Arms, Next(usize), Discard(&'static str),
    Retain(&'static str), Choose{fast:bool,tail_ok:bool,arms:[Arm;4]},
}
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
enum Stage{Idle,Drain,Qualify,Between,Arms,Done}
pub struct Trial{
    ready:bool,stage:Stage,fast:bool,attempts:u8,until:u128,job:Option<Job>,
    generation:u32,issued:usize,received:usize,qual_seen:usize,arm:usize,
    a_ok:u32,b_ok:u32,last_seq:u32,last_end:u128,
    first:Option<Point>,verify:[u128;N],arms:[Arm;4],
}
impl Trial{
 pub fn new(now:u128,gpu_v82_and_cpu_available:bool)->Self{
    Self{ready:gpu_v82_and_cpu_available,stage:if gpu_v82_and_cpu_available{Stage::Idle}else{Stage::Done},
        fast:false,attempts:0,until:now+LIMIT_US,job:None,generation:1,issued:0,received:0,
        qual_seen:0,arm:0,a_ok:0,b_ok:0,last_seq:0,last_end:0,
        first:None,verify:[0;N],arms:[Arm::default();4]}
 }
 fn active(&self)->bool{matches!(self.stage,Stage::Qualify|Stage::Between|Stage::Arms)}
 pub fn resolved(&self)->bool{self.stage==Stage::Done}
 pub fn measuring(&self)->bool{self.active()||self.stage==Stage::Drain}
 pub fn sync(&mut self,now:u128,id:Option<Job>,host_done:bool,drained:bool,seq:u32)->Event{
    if self.stage==Stage::Done{return Event::None;}
    if now>=self.until{return self.stop("deadline");}
    if self.job!=id{
        let in_trial=self.active();
        self.job=id;self.stage=Stage::Idle;self.generation+=1;self.last_seq=0;self.last_end=0;
        if in_trial{return Event::Discard("job_header_or_target_changed");}
    }
    if self.ready&&host_done&&id.is_some()&&seq>=MIN_SEQ&&self.stage==Stage::Idle{
        if self.attempts>=ATTEMPTS{return self.stop("retry_bound");}
        self.stage=Stage::Drain;
    }
    if self.stage==Stage::Drain&&drained{
        self.attempts+=1;self.stage=Stage::Qualify;self.generation+=1;
        self.issued=0;self.received=0;self.qual_seen=0;self.a_ok=0;self.b_ok=0;
        return Event::Begin(self.attempts);
    }
    if self.stage==Stage::Between&&drained{
        self.stage=Stage::Arms;self.arm=0;self.arms=[Arm::default();4];self.next_arm();
        return Event::Arms;
    }
    Event::None
 }
 fn stop(&mut self,why:&'static str)->Event{
    self.stage=Stage::Done;self.fast=false;
    Event::Retain(why)
 }
 fn next_arm(&mut self){
    self.first=None;self.issued=0;self.received=0;self.generation+=1;self.verify.fill(0);
 }
 fn arm_mode(&self)->Mode{if self.arm==1||self.arm==2{Mode::Fast}else{Mode::Scalar}}
 pub fn preview(&self,id:Job)->Option<Stamp>{
    if self.job!=Some(id)&&self.stage!=Stage::Done{return Some(Stamp::scalar());}
    match self.stage{
        Stage::Idle=>Some(Stamp::scalar()),
        Stage::Done=>Some(Stamp{generation:0,mode:if self.fast{Mode::Fast}else{Mode::Scalar}}),
        Stage::Drain|Stage::Between=>None,
        Stage::Qualify if self.issued==self.received=>Some(Stamp{generation:self.generation,mode:Mode::Qualify}),
        Stage::Arms if self.issued<TOTAL=>Some(Stamp{generation:self.generation,mode:self.arm_mode()}),
        _=>None,
    }
 }
 pub fn issue(&mut self, stamp:Stamp){
    if self.active()&&stamp.generation==self.generation{self.issued+=1;}
 }
 pub fn points_needed(&self,stamp:Stamp)->bool{
    self.stage==Stage::Arms&&self.generation==stamp.generation&&
        (self.received+1==WARM||self.received+1==TOTAL)
 }
 pub fn discard(&mut self,why:&'static str)->Event{
    if !self.active(){return Event::None;}
    self.stage=Stage::Idle;self.generation+=1;
    Event::Discard(why)
 }
 pub fn unexpected_scalar(&mut self)->Event{self.stop("rank32_runtime_scalar_fallback")}
 pub fn finish(&mut self)->Event{
    if self.stage==Stage::Done{Event::None}else{self.stop("incomplete_session")}
 }
 pub fn observe(&mut self,id:Job,stamp:Stamp,s:Sample)->Event{
    if !self.active()||self.job!=Some(id)||self.generation!=stamp.generation{return Event::None;}
    if s.rejected{return self.stop("rank32_candidate_not_exact_or_not_executed");}
    if s.seq<=self.last_seq||s.end<=self.last_end||s.calls<2||s.verify==0||self.received>=self.issued{
        return self.discard("invalid_credit_order_or_samples");
    }
    self.last_seq=s.seq;self.last_end=s.end;self.received+=1;
    if self.stage==Stage::Qualify{
        if stamp.mode!=Mode::Qualify||s.qa!=2{return self.stop("qualification_not_both_official_A_samples");}
        self.qual_seen+=1;self.a_ok+=s.qa;self.b_ok+=s.qb;
        if self.a_ok>=2 && self.b_ok>=1 {
            self.stage=Stage::Between;
            return Event::Qualifies;
        }
        if self.qual_seen>=QUAL_MAX{return self.stop("canonical_B_miss_not_observed");}
        return Event::None;
    }
    if self.stage!=Stage::Arms||stamp.mode!=self.arm_mode()||
       (stamp.mode==Mode::Fast&&s.fast!=s.calls)||(stamp.mode==Mode::Scalar&&s.fast!=0){
        return self.stop("wrong_native_dispatch");
    }
    if self.received==WARM {
        self.first=s.point;
        if self.first.is_none(){return self.stop("missing_cpu_meter");}
    }
    if self.received>WARM {
        self.arms[self.arm].rank_us+=s.rank_us;self.verify[self.received-WARM-1]=s.verify;
    }
    if self.received<TOTAL{return Event::None;}
    let Some((credit,wall,ticks))=self.first.and_then(|a|s.point.and_then(|p|a.between(p))) else{
        return self.stop("missing_or_recycled_cpu_process");
    };
    if credit!=N as u64||ticks.total()==0{return self.discard("not_equal_real_credited_groups");}
    let a=&mut self.arms[self.arm];a.wall=wall;a.ticks=ticks;
    self.verify.sort_unstable();a.p95=self.verify[(N*95).div_ceil(100)-1];
    if self.arm<3{self.arm+=1;self.next_arm();return Event::Next(self.arm);}
    let [a,b,c,d]=self.arms;
    let ta=a.ticks.total();let tb=b.ticks.total();let tc=c.ticks.total();let td=d.ticks.total();
    let tail_ok=b.p95<=a.p95+1000&&c.p95<=d.p95+1000;
    // CPU goal is actual process execution at equal credits. No slow winner,
    // no CPU throttling gate, and no promotion from wall-stage samples alone.
    self.fast=tail_ok&&b.wall<=a.wall&&c.wall<=d.wall&&tb<ta&&tc<td&&
        (tb+tc)*100 <= (ta+td)*85;
    self.stage=Stage::Done;
    Event::Choose{fast:self.fast,tail_ok,arms:self.arms}
 }
}
impl Stamp{fn scalar()->Self{Self{generation:0,mode:Mode::Scalar}}}

#[cfg(test)]
mod tests{
 use super::*;
 use super::super::v86_cpu::{Pair,ProcessTicks};
 fn point(j:Job,q:u32,t:u128,k:u64)->Point{
    Point{job:j,credit:q as u64,elapsed_us:t,ticks:Pair{host:ProcessTicks{creation:1,user:k,kernel:k},engine:ProcessTicks{creation:2,user:k/2,kernel:k/2}}}
 }
 fn qualify(x:&mut Trial,j:Job,q:&mut u32,t:&mut u128){
    assert!(matches!(x.sync(*t,Some(j),true,false,*q),Event::None));
    assert!(x.preview(j).is_none()); // barrier while in-flight work retires
    assert!(matches!(x.sync(*t,Some(j),true,true,*q),Event::Begin(1)));
    let tag=x.preview(j).unwrap();assert_eq!(tag.mode,Mode::Qualify);x.issue(tag);
    *q+=1;*t+=1;
    assert!(matches!(x.observe(j,tag,Sample{seq:*q,end:*t,verify:9,calls:3,qa:2,qb:1,..Sample::default()}),Event::Qualifies));
    assert!(matches!(x.sync(*t,Some(j),true,true,*q),Event::Arms));
 }
 fn arm(x:&mut Trial,j:Job,q:&mut u32,t:&mut u128,cpu:&mut u64,wall:u128,actual:u64)->Event{
    let mut end=Event::None;
    for _ in 0..TOTAL{
        let tag=x.preview(j).unwrap();x.issue(tag);*q+=1;*t+=wall;*cpu+=actual;
        let endpoint=x.points_needed(tag).then(||point(j,*q,*t,*cpu));
        end=x.observe(j,tag,Sample{seq:*q,end:*t,verify:11000,calls:3,fast:if tag.mode==Mode::Fast{3}else{0},point:endpoint,..Sample::default()});
    }
    end
 }
 #[test]fn chooses_only_actual_cpu_win_with_both_complete_equal_throughput_pairs(){
    let (j,mut q,mut t,mut cpu)=((7,3),MIN_SEQ,10,1000);
    let mut a=Trial::new(0,true);qualify(&mut a,j,&mut q,&mut t);
    for i in 0..4{
        let b=i==1||i==2;
        let z=arm(&mut a,j,&mut q,&mut t,&mut cpu,25000,if b{50}else{100});
        if i==3{assert!(matches!(z,Event::Choose{fast:true,tail_ok:true,..}));}
    }
    assert_eq!(a.preview(j).unwrap().mode,Mode::Fast);
 }
 #[test]fn faster_cpu_cannot_win_with_slower_settlement(){
    let (j,mut q,mut t,mut cpu)=((7,3),MIN_SEQ,10,1000);
    let mut a=Trial::new(0,true);qualify(&mut a,j,&mut q,&mut t);
    for i in 0..4{
        let b=i==1||i==2;
        let z=arm(&mut a,j,&mut q,&mut t,&mut cpu,if b{25100}else{25000},if b{50}else{100});
        if i==3{assert!(matches!(z,Event::Choose{fast:false,..}));}
    }
    assert_eq!(a.preview(j).unwrap().mode,Mode::Scalar);
 }
 #[test]fn mixed_epoch_invalidates_and_unsupported_defaults_to_scalar(){
    let (j,mut q,mut t)=((7,3),MIN_SEQ,10);
    let mut a=Trial::new(0,true);qualify(&mut a,j,&mut q,&mut t);
    assert!(matches!(a.sync(20,Some((7,4)),true,false,q),Event::Discard(_)));
    let b=Trial::new(0,false);
    assert_eq!(b.preview(j).unwrap().mode,Mode::Scalar);
 }
}
