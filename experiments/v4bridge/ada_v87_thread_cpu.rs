//! Optional 100ns Windows user/kernel execution, not wall time.
#[derive(Clone,Copy,Debug,Default,PartialEq,Eq)]
pub(crate) struct Cpu{pub user:u64,pub kernel:u64}
impl Cpu{
    pub fn since(self, before:Self)->Option<Self>{
        Some(Self{user:self.user.checked_sub(before.user)?,kernel:self.kernel.checked_sub(before.kernel)?})
    }
    pub fn us(self)->(u64,u64){(self.user/10,self.kernel/10)}
}
#[derive(Clone,Copy,Debug,Default)]
pub(crate) struct Sample(Option<(u64,Cpu)>);
impl Sample{
    #[inline]
    pub fn start(enabled:bool)->Self{Self(if enabled{snapshot()}else{None})}
    #[inline]
    pub fn stop(self)->Option<Cpu>{
        let (id,old)=self.0?;
        let (end,new)=snapshot()?;
        if id!=end{return None;}
        new.since(old)
    }
}
#[cfg(not(windows))]
fn snapshot()->Option<(u64,Cpu)>{None}
pub(crate) const fn sampled(seq:u32)->bool{seq&7==3}
#[cfg(windows)]
fn snapshot()->Option<(u64,Cpu)>{
    use std::ffi::c_void;
    #[repr(C)]
    #[derive(Default)]
    struct Ft{lo:u32,hi:u32}
    impl Ft{fn ticks(&self)->u64{((self.hi as u64)<<32)|self.lo as u64}}
    #[link(name="kernel32")]
    unsafe extern "system"{
        fn GetCurrentThread()->*mut c_void;
        fn GetThreadTimes(t:*mut c_void,c:*mut Ft,e:*mut Ft,k:*mut Ft,u:*mut Ft)->i32;
    }
    let (mut c,mut e,mut k,mut u)=(Ft::default(),Ft::default(),Ft::default(),Ft::default());
    if unsafe{GetThreadTimes(GetCurrentThread(),&mut c,&mut e,&mut k,&mut u)}==0||c.ticks()==0{return None;}
    Some((c.ticks(),Cpu{user:u.ticks(),kernel:k.ticks()}))
}
#[cfg(test)]
mod tests{
    use super::*;
    #[test]fn exact_units_and_counter_rewind(){let a=Cpu{user:21,kernel:41};let b=Cpu{user:31,kernel:71};assert_eq!(b.since(a).unwrap().us(),(1,3));assert!(a.since(b).is_none());}
    #[test]fn sampler_one_per_eight_and_no_synthetic_zeros(){assert_eq!((100..132).filter(|&s|sampled(s)).count(),4);assert!(Sample::start(false).stop().is_none());}
    #[cfg(windows)]
    #[test]fn native_thread_clock_real(){assert!(Sample::start(true).stop().is_some());}
}
