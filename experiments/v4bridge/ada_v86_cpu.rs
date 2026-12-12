//! CPU execution accounting, not host wall-time and not system/driver DPCs.
use std::process::Child;
#[derive(Clone,Copy,Debug,Default,PartialEq,Eq)]
pub struct ProcessTicks{pub creation:u64,pub user:u64,pub kernel:u64}
impl ProcessTicks{
    pub fn us_since(self,b:Self)->Option<(u64,u64)>{
        if self.creation==0||self.creation!=b.creation{return None;}
        Some((self.user.checked_sub(b.user)?/10,self.kernel.checked_sub(b.kernel)?/10))
    }
}
#[derive(Clone,Copy,Debug,Default,PartialEq,Eq)]
pub struct Pair{pub host:ProcessTicks,pub engine:ProcessTicks}
#[derive(Clone,Copy,Debug,Default,PartialEq,Eq)]
pub struct TickDiff{pub hu:u64,pub hk:u64,pub eu:u64,pub ek:u64}
impl TickDiff{
    pub fn total(self)->u128{self.hu as u128+self.hk as u128+self.eu as u128+self.ek as u128}
    pub fn per_thousand(self,n:u64)->[f64;4]{
        let scale=0.1/n as f64; // 100 ns unit × 1000 groups => 0.1 millis per tick/n.
        [self.hu,self.hk,self.eu,self.ek].map(|x|x as f64*scale)
    }
}
#[derive(Clone,Copy,Debug)]
pub struct Point{pub job:(u64,u32),pub credit:u64,pub elapsed_us:u128,pub ticks:Pair}
impl Point{
    pub fn between(self, later:Self)->Option<(u64,u128,TickDiff)>{
        if self.job!=later.job || self.ticks.host.creation!=later.ticks.host.creation ||
            self.ticks.engine.creation!=later.ticks.engine.creation ||
            self.ticks.host.creation==0||self.ticks.engine.creation==0{return None;}
        let n=later.credit.checked_sub(self.credit)?;
        let wall=later.elapsed_us.checked_sub(self.elapsed_us)?;
        if n==0||wall==0{return None;}
        let x=TickDiff{
            hu:later.ticks.host.user.checked_sub(self.ticks.host.user)?,
            hk:later.ticks.host.kernel.checked_sub(self.ticks.host.kernel)?,
            eu:later.ticks.engine.user.checked_sub(self.ticks.engine.user)?,
            ek:later.ticks.engine.kernel.checked_sub(self.ticks.engine.kernel)?,
        };
        Some((n,wall,x))
    }
}
#[derive(Default)]
pub struct Windows{
    #[cfg(windows)]
    process:Option<std::os::windows::io::OwnedHandle>,
}
impl Windows{
    #[cfg(not(windows))]
    pub fn attach(_: &Child)->Self{Self::default()}
    #[cfg(not(windows))]
    pub fn snapshot(&self)->Option<Pair>{None}
    #[cfg(not(windows))]
    pub fn engine_snapshot(&self)->Option<ProcessTicks>{None}
}
#[cfg(windows)]
mod windows{
    use super::*;
    use std::ffi::c_void;
    use std::os::windows::io::{AsRawHandle,FromRawHandle,OwnedHandle};
    type Handle=*mut c_void;
    #[repr(C)]
    #[derive(Default)]
    struct FileTime{lo:u32,hi:u32}
    impl FileTime{fn value(&self)->u64{((self.hi as u64)<<32)|self.lo as u64}}
    #[link(name="kernel32")]
    unsafe extern "system"{
        fn GetCurrentProcess()->Handle;
        fn GetProcessTimes(p:Handle,c:*mut FileTime,x:*mut FileTime,k:*mut FileTime,u:*mut FileTime)->i32;
        fn DuplicateHandle(src:Handle,p:Handle,dst:Handle,out:*mut Handle,access:u32,inherit:i32,options:u32)->i32;
    }
    fn times(p:Handle)->Option<ProcessTicks>{
        let (mut c,mut x,mut k,mut u)=(FileTime::default(),FileTime::default(),FileTime::default(),FileTime::default());
        if unsafe{GetProcessTimes(p,&mut c,&mut x,&mut k,&mut u)}==0||c.value()==0{return None;}
        Some(ProcessTicks{creation:c.value(),user:u.value(),kernel:k.value()})
    }
    impl Windows{
        pub fn attach(child:&Child)->Self{
            // The live Child handle, not a PID. A duplicate remains bound to
            // the same kernel process object even if that PID later recycles.
            let owner=unsafe{GetCurrentProcess()};
            let mut h=std::ptr::null_mut();
            let ok=unsafe{DuplicateHandle(owner,child.as_raw_handle().cast(),owner,&mut h,0,0,2)}!=0;
            Self{process:if ok&&!h.is_null(){Some(unsafe{OwnedHandle::from_raw_handle(h.cast())})}else{None}}
        }
        pub fn engine_snapshot(&self)->Option<ProcessTicks>{times(self.process.as_ref()?.as_raw_handle().cast())}
        pub fn snapshot(&self)->Option<Pair>{
            Some(Pair{host:times(unsafe{GetCurrentProcess()})?,engine:self.engine_snapshot()?})
        }
    }
}

#[cfg(test)]
mod tests{
 use super::*;
 fn snap(job:(u64,u32),crt:u64,start:u64,ticks:u64)->Point{
  let p=ProcessTicks{creation:crt,user:ticks,kernel:ticks*2};
  Point{job,credit:start,elapsed_us:start as u128*1000,ticks:Pair{host:p,engine:ProcessTicks{creation:crt+1,..p}}}
 }
 #[test]fn official_cpu_units_and_credit_deltas_are_exact(){
  let a=snap((2,5),10,100,1020);
  let b=snap((2,5),10,200,2020);
  let (n,wall,r)=a.between(b).unwrap();
  assert_eq!((n,wall,r.total()),(100,100000,6000));
  assert_eq!(r.per_thousand(n),[1.0,2.0,1.0,2.0]);
 }
 #[test]fn refuses_recycled_process_changed_epoch_target_and_rewound_counters(){
  let a=snap((2,5),10,100,1020);
  for b in [snap((2,5),11,200,2020),snap((2,6),10,200,2020),
            snap((3,5),10,200,2020),snap((2,5),10,100,2020),
            snap((2,5),10,200,20)]{assert!(a.between(b).is_none());}
 }
}
