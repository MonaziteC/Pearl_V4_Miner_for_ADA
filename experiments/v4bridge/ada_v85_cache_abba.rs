//! Production cache-capacity comparison, serial to the original Host Ahead trial.
use super::work::V85Mode as Mode;
const WARM:usize=6;
pub const GROUPS:usize=32;
const TOTAL:usize=WARM+GROUPS;
const LEARN:usize=64;
// Released V83 trial wrapper may run its one audit at seq=194. No trial arm
// includes that event; original native V82 shares the same warm boundary.
const MIN_SEQ:u32=224;
const LIMIT:u128=45_000_000;
const ATTEMPTS:u8=2;
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub struct Stamp{pub generation:u32,pub mode:Mode}
#[derive(Clone,Copy,Debug,Default)]
pub struct Sample{
 pub seq:u32,pub end:u128,pub verify:u128,pub work:u128,
 pub fixed:[u32;3],pub random:[u32;3],pub entries:usize,pub bytes:usize,
}
#[derive(Clone,Copy,Debug,Default)]
pub struct Arm{
 pub wall:u128,pub p95:u128,pub work:u128,
 pub fixed:[u32;3],pub random:[u32;3],pub entries:usize,pub bytes:usize,
}
#[derive(Debug)]
pub enum Event{
 None, Start{attempt:u8}, Invalid(&'static str), Next(usize),
 Complete{arms:[Arm;4],expanded:bool,tail_ok:bool},
 Retain(&'static str),
}
type Job=(u64,u32);
pub struct Trial{
 allowed:bool, until:u128, id:Option<Job>, learned:usize, attempts:u8,
 active:bool, draining:bool, generation:u32, choice:Option<bool>, arm:usize, issued:usize, received:usize,
 last_seq:u32,last_end:u128, first:u128, verify:[u128;GROUPS], arms:[Arm;4],
}
impl Trial{
 pub fn new(now:u128,allowed:bool)->Self{Self{allowed,until:now+LIMIT,id:None,learned:0,attempts:0,
  active:false,draining:false,generation:0,choice:if allowed{None}else{Some(false)},arm:0,issued:0,received:0,last_seq:0,
  last_end:0,first:0,verify:[0;GROUPS],arms:[Arm::default();4]}}
 pub fn sync(&mut self,now:u128,id:Option<Job>,host_final:bool,drained:bool,seq:u32)->Event{
  if self.choice.is_some(){return Event::None;}
  if now>=self.until{self.choice=Some(false);self.active=false;self.draining=false;return Event::Retain("deadline");}
  if self.id!=id{
   let old=self.active;
   self.id=id;
   self.learned=0;
   self.active=false;
   self.draining=false;
   self.generation+=1;
   self.last_seq=0;
   if old{return Event::Invalid("job_header_or_target_changed");}
  }
  if self.allowed&&host_final&&id.is_some()&&!self.active&&seq>=MIN_SEQ&&self.learned>=LEARN{
   // With two moving leases the book may never drain by itself. Stop
   // reserving new work after the heat gate, then start only from empty.
   self.draining=true;
   if !drained{return Event::None;}
   self.draining=false;
   if self.attempts>=ATTEMPTS{self.choice=Some(false);return Event::Retain("retry_bound");}
   self.attempts+=1;self.active=true;self.arm=0;self.arms=[Arm::default();4];self.reset_arm();
   return Event::Start{attempt:self.attempts};
  }
  Event::None
 }
 fn reset_arm(&mut self){
  self.generation+=1;self.issued=0;self.received=0;self.first=0;self.last_end=0;self.verify.fill(0);
 }
 pub fn preview(&self,id:Job,host_final:bool)->Option<Stamp>{
  if let Some(large)=self.choice{return Some(Stamp{generation:0,mode:if large{Mode::Expanded}else{Mode::Control}});}
  if self.draining&&self.id==Some(id){return None;}
  if self.active&&self.id==Some(id){
   if self.issued==TOTAL{return None;}
   return Some(Stamp{generation:self.generation,mode:if self.arm==1||self.arm==2{Mode::Expanded}else{Mode::LearnControl}});
  }
  Some(Stamp{generation:0,mode:if host_final{Mode::LearnControl}else{Mode::Control}})
 }
 pub fn note_issue(&mut self,entry:Stamp){
  if self.active&&entry.generation==self.generation{self.issued+=1;}
 }
 pub fn invalidate(&mut self,reason:&'static str)->Event{
  if !self.active{return Event::None;}
  self.generation+=1;self.active=false;self.draining=false;self.learned=0;
  Event::Invalid(reason)
 }
 pub fn finish(&mut self)->Event{
  if self.choice.is_some(){Event::None}
  else{self.choice=Some(false);self.active=false;self.draining=false;Event::Retain("incomplete_session")}
 }
 pub fn observed(&mut self,id:Job,entry:Stamp,s:Sample)->Event{
  if self.choice.is_some()||self.id!=Some(id){return Event::None;}
  if !self.active{
   if entry.generation==0&&entry.mode==Mode::LearnControl{self.learned=self.learned.saturating_add(1);}
   return Event::None;
  }
  if entry.generation!=self.generation{return Event::None;}
  let expected=if self.arm==1||self.arm==2{Mode::Expanded}else{Mode::LearnControl};
  if entry.mode!=expected||self.received>=self.issued||s.seq<=self.last_seq||s.end<=self.last_end||s.verify==0||s.work==0
    ||s.fixed.into_iter().sum::<u32>()!=1||s.random.into_iter().sum::<u32>()!=1{
   return self.invalidate("invalid_lease_order_or_samples");
  }
  self.received+=1;self.last_seq=s.seq;self.last_end=s.end;
  if self.received==WARM{self.first=s.end;}
  if self.received>WARM{
   self.verify[self.received-WARM-1]=s.verify;
   let arm=&mut self.arms[self.arm];arm.work+=s.work;
   for i in 0..3{arm.fixed[i]+=s.fixed[i];arm.random[i]+=s.random[i];}
   arm.entries=arm.entries.max(s.entries);arm.bytes=arm.bytes.max(s.bytes);
  }
  if self.received<TOTAL{return Event::None;}
  let arm=&mut self.arms[self.arm];arm.wall=s.end-self.first;
  self.verify.sort_unstable();arm.p95=self.verify[(GROUPS*95).div_ceil(100)-1];
  if self.arm<3{self.arm+=1;self.reset_arm();return Event::Next(self.arm);}
  let [a1,b1,b2,a2]=self.arms;
  let tail_ok=b1.p95<=a1.p95+1000&&b2.p95<=a2.p95+1000;
  let expanded=tail_ok&&b1.wall<a1.wall&&b2.wall<a2.wall&&b1.work<a1.work&&b2.work<a2.work
   &&b1.random[1]<a1.random[1]&&b2.random[1]<a2.random[1]
   &&(a1.wall+a2.wall)*100>=(b1.wall+b2.wall)*105;
  self.choice=Some(expanded);self.active=false;
  Event::Complete{arms:self.arms,expanded,tail_ok}
 }
}

#[cfg(test)]
mod tests{
 use super::*;
 fn heat(t:&mut Trial,j:Job,c:&mut u128,seq:&mut u32){
  t.sync(1,Some(j),true,true,0);
  for _ in 0..LEARN{
   *c+=1;*seq+=1;
   let tag=t.preview(j,true).unwrap();
   assert_eq!(tag.mode,Mode::LearnControl);
   assert!(matches!(t.observed(j,tag,Sample{seq:*seq,end:*c,verify:1,work:2,..Sample::default()}),Event::None));
  }
 }
 fn arm(t:&mut Trial,j:Job,c:&mut u128,seq:&mut u32,wall:u128,verify:u128,repeat:bool)->Event{
  let mut event=Event::None;
  let n=t.preview(j,true).unwrap().mode;
  for _ in 0..TOTAL{
   let tag=t.preview(j,true).unwrap();assert_eq!(tag.mode,n);
   t.note_issue(tag);*seq+=1;*c+=wall;
   event=t.observed(j,tag,Sample{seq:*seq,end:*c,verify,work:verify+10_000,
    fixed:[0,0,1],random:if repeat{[0,1,0]}else{[0,0,1]},entries:10,bytes:20});
  }
  event
 }
 #[test] fn matched_separate_abba_selects_only_faster_lower_work_same_job(){
  let j=(1,3);let mut t=Trial::new(0,true);let (mut c,mut seq)=(0,MIN_SEQ);
  assert_eq!(t.preview(j,false).unwrap().mode,Mode::Control);
  heat(&mut t,j,&mut c,&mut seq);
  assert!(matches!(t.sync(c,Some(j),true,false,seq),Event::None));
  assert!(t.preview(j,true).is_none()); // bounded barrier with active leases
  assert!(matches!(t.sync(c,Some(j),true,true,seq),Event::Start{attempt:1}));
  for i in 0..4{
   let expanded=i==1||i==2;
   let e=arm(&mut t,j,&mut c,&mut seq,if expanded{24000}else{27000},if expanded{17000}else{23000},!expanded);
   if i<3{assert!(matches!(e,Event::Next(_)));}
   else{assert!(matches!(e,Event::Complete{expanded:true,tail_ok:true,..}));}
  }
  assert_eq!(t.preview(j,true).unwrap().mode,Mode::Expanded);
 }
 #[test] fn verify_tail_or_mixed_identity_cannot_win(){
  let j=(1,3);let mut t=Trial::new(0,true);let (mut c,mut seq)=(0,MIN_SEQ);
  heat(&mut t,j,&mut c,&mut seq);t.sync(c,Some(j),true,true,seq);
  let old=t.preview(j,true).unwrap();t.note_issue(old);
  assert!(matches!(t.sync(c,Some((1,4)),true,false,seq),Event::Invalid(_)));
  assert!(matches!(t.observed(j,old,Sample::default()),Event::None));
  assert!(matches!(t.sync(LIMIT,Some((1,4)),true,true,seq),Event::Retain("deadline")));
  assert_eq!(t.preview((1,4),true).unwrap().mode,Mode::Control);
  let mut t=Trial::new(0,true);let (mut c,mut seq)=(0,MIN_SEQ);
  heat(&mut t,j,&mut c,&mut seq);t.sync(c,Some(j),true,true,seq);
  for i in 0..4{
   let large=i==1||i==2;
   let e=arm(&mut t,j,&mut c,&mut seq,if large{24000}else{27000},if large{24500}else{23000},!large);
   if i==3{assert!(matches!(e,Event::Complete{expanded:false,tail_ok:false,..}));}
  }
  assert_eq!(t.preview(j,true).unwrap().mode,Mode::Control);
 }
 #[test] fn issuance_is_bounded_and_stale_completion_invalidates(){
  let j=(1,3);let mut t=Trial::new(0,true);let (mut c,mut seq)=(0,MIN_SEQ);
  heat(&mut t,j,&mut c,&mut seq);t.sync(c,Some(j),true,true,seq);
  let old=t.preview(j,true).unwrap();
  for _ in 0..TOTAL{t.note_issue(t.preview(j,true).unwrap());}
  assert!(t.preview(j,true).is_none());
  assert!(matches!(t.invalidate("stale_lease"),Event::Invalid("stale_lease")));
  assert!(matches!(t.observed(j,old,Sample::default()),Event::None));
  assert!(matches!(t.finish(),Event::Retain("incomplete_session")));
  assert_eq!(t.preview(j,true).unwrap().mode,Mode::Control);
 }
}
