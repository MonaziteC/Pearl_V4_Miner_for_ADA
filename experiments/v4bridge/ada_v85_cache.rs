// One authenticated backing table. A 64-slot logical miss still recomputes.
use std::sync::Arc;
pub const SMALL:usize=64;
pub const FULL:usize=320;
#[derive(Clone,Copy,Debug,Default,PartialEq,Eq)]
pub enum Mode{#[default] Control,LearnControl,Expanded}
impl Mode{
 pub fn keep_full(self)->bool{self!=Self::Control}
 pub fn full_service(self)->bool{self==Self::Expanded}
}
#[derive(Clone,Copy,Debug,Default,PartialEq,Eq)]
pub enum Class{#[default] Cold,Repeat,Hit}
impl Class{
 pub fn index(self)->usize{match self{Self::Cold=>0,Self::Repeat=>1,Self::Hit=>2}}
 pub fn name(self)->&'static str{match self{Self::Cold=>"cold",Self::Repeat=>"repeat",Self::Hit=>"hit"}}
}
struct Entry<T>{v:Arc<T>,bytes:usize}
pub struct Store<T>{
 plane:[Option<Entry<T>>;FULL], old:[Option<usize>;SMALL],
 seen:[bool;FULL], bytes:usize, entries:usize,
}
impl<T> Default for Store<T>{
 fn default()->Self{Self{plane:std::array::from_fn(|_|None),old:[None;SMALL],
  seen:[false;FULL],bytes:0,entries:0}}
}
impl<T> Store<T>{
 pub fn lookup(&self,i:usize,m:Mode)->(Class,Option<Arc<T>>){
  if i>=FULL{return (Class::Cold,None);}
  let v=if m.full_service()||self.old[i%SMALL]==Some(i){self.plane[i].as_ref().map(|e|e.v.clone())}else{None};
  (if v.is_some(){Class::Hit}else if self.seen[i]{Class::Repeat}else{Class::Cold},v)
 }
 fn evict(&mut self,i:usize){if let Some(e)=self.plane[i].take(){self.bytes-=e.bytes;self.entries-=1;}}
 // Only called after the *entire* independently computed sample compares.
 pub fn passed(&mut self,i:usize,new:Option<(Arc<T>,usize)>,m:Mode)->bool{
  if i>=FULL || (new.is_none()&&self.plane[i].is_none()){return false;}
  self.seen[i]=true;
  let slot=i%SMALL;
  let small_admit=slot!=0||i==0; // exact V84 fixed-0 protection.
  if small_admit{
   let old=self.old[slot].replace(i);
   if !m.keep_full(){if let Some(other)=old.filter(|&other|other!=i){self.evict(other);}}
  }
  if let Some((v,bytes))=new{
   if (m.keep_full()||small_admit) && self.plane[i].is_none(){
    self.plane[i]=Some(Entry{v,bytes});self.entries+=1;self.bytes+=bytes;
   }
  }
  true
 }
 #[cfg(test)]
 pub fn replace_for_test(&mut self,i:usize,v:Arc<T>,bytes:usize){self.evict(i);self.plane[i]=Some(Entry{v,bytes});self.bytes+=bytes;self.entries+=1;}
 pub fn retain_small(&mut self){for i in 0..FULL{if self.old[i%SMALL]!=Some(i){self.evict(i);}}}
 pub fn occupied(&self)->(usize,usize){(self.entries,self.bytes)}
}
#[cfg(test)]
mod tests{
 use super::*;
 fn put(s:&mut Store<usize>,i:usize,m:Mode){assert!(s.passed(i,Some((Arc::new(i),8)),m));}
 #[test] fn trial_control_never_gets_a_shadow_hit_and_fixed_zero_is_pinned(){
  let mut s=Store::default();
  for i in [0,1,65,64]{put(&mut s,i,Mode::LearnControl);}
  assert_eq!(s.occupied(),(4,32));
  assert_eq!(s.lookup(1,Mode::LearnControl).0,Class::Repeat);
  assert_eq!(s.lookup(64,Mode::LearnControl).0,Class::Repeat);
  assert_eq!(*s.lookup(1,Mode::Expanded).1.unwrap(),1);
  assert_eq!(s.lookup(0,Mode::LearnControl).0,Class::Hit);
  assert_eq!(s.lookup(2,Mode::Expanded).0,Class::Cold);
  assert!(!s.passed(2,None,Mode::Expanded));
  assert_eq!(s.lookup(2,Mode::Expanded).0,Class::Cold);
  s.retain_small();
  assert_eq!(s.occupied(),(2,16));
  assert_eq!(s.lookup(1,Mode::Control).0,Class::Repeat);
  assert_eq!(s.lookup(65,Mode::Control).0,Class::Hit);
 }
 #[test] fn expanded_success_advances_virtual_control_and_switchback_fails_closed(){
  let mut s=Store::default();
  put(&mut s,4,Mode::LearnControl);put(&mut s,68,Mode::LearnControl);
  assert_eq!(s.lookup(4,Mode::LearnControl).0,Class::Repeat);
  assert_eq!(s.lookup(4,Mode::Expanded).0,Class::Hit);
  assert!(s.passed(4,None,Mode::Expanded));
  assert_eq!(s.lookup(4,Mode::LearnControl).0,Class::Hit);
  assert_eq!(s.lookup(68,Mode::LearnControl).0,Class::Repeat);
  s.retain_small();assert_eq!(s.occupied(),(1,8));
  assert!(s.lookup(FULL,Mode::Expanded).1.is_none());
  assert!(!s.passed(FULL,Some((Arc::new(1),8)),Mode::Expanded));
 }
 #[test] fn actual_vector_capacities_for_both_sizes_increase_by_72_mib(){
  fn fill(m:Mode)->Store<(Vec<u8>,Vec<u8>,Vec<u8>)>{
   let mut s=Store::default();
   for i in 0..FULL{
    let x=(vec![i as u8;131072],vec![i as u8;32768],vec![i as u8;131072]);
    let bytes=x.0.capacity()+x.1.capacity()+x.2.capacity();
    assert!(s.passed(i,Some((Arc::new(x),bytes)),m));
   }
   s
  }
  let small=fill(Mode::Control);let mut large=fill(Mode::LearnControl);
  assert_eq!(small.occupied(),(64,18*1024*1024));
  assert_eq!(large.occupied(),(320,90*1024*1024));
  assert_eq!(large.occupied().1-small.occupied().1,72*1024*1024);
  large.retain_small();assert_eq!(large.occupied(),(64,18*1024*1024));
 }
}
