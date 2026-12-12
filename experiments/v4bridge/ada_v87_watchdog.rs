//! Single GPU owner, same operation deadline, no disposable OS thread per pipe call.
use std::{
    io,
    sync::{Arc, Condvar, Mutex, MutexGuard},
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Why { Cancel, Deadline }
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Finish { Ready, Terminated, Deadline }
#[derive(Clone, Copy)]
struct Flight { id:u64, until:Instant, fired:bool }
#[derive(Default)]
struct State { next:u64, active:Option<Flight>, closing:bool }
#[derive(Default)]
struct Inner { state:Mutex<State>, wake:Condvar }
pub struct Watchdog { inner:Arc<Inner>, worker:Option<JoinHandle<()>> }
pub struct Ticket<'a> { owner:&'a Watchdog, id:Option<u64> }

impl Inner {
    fn locked(&self)->MutexGuard<'_,State>{ self.state.lock().unwrap_or_else(|p|p.into_inner()) }
}
impl Watchdog {
    pub fn start(poll:Duration,stopping:impl Fn()->bool+Send+'static,mut kill:impl FnMut(Why)+Send+'static)->io::Result<Self>{
        assert!(!poll.is_zero());
        let inner=Arc::new(Inner::default());
        let w=inner.clone();
        let worker=thread::Builder::new().name("ada-gpu-watchdog".into()).spawn(move||{
            let mut s=w.locked();
            loop{
                if s.closing{break;}
                if let Some(f)=s.active.filter(|f|!f.fired){
                    let left=f.until.saturating_duration_since(Instant::now());
                    let why=if stopping(){Some(Why::Cancel)}else if left.is_zero(){Some(Why::Deadline)}else{None};
                    if let Some(why)=why{
                        // Under the same lock as release and next arm: an old
                        // generation can never fire after a newer I/O starts.
                        s.active.as_mut().expect("active ticket").fired=true;
                        kill(why);
                        continue;
                    }
                    let (next,_)=w.wake.wait_timeout(s,left.min(poll)).unwrap_or_else(|p|p.into_inner());
                    s=next;
                }else{
                    s=w.wake.wait(s).unwrap_or_else(|p|p.into_inner());
                }
            }
        })?;
        Ok(Self{inner,worker:Some(worker)})
    }
    pub fn arm(&self,timeout:Duration)->io::Result<Ticket<'_>>{
        let until=Instant::now().checked_add(timeout).ok_or_else(||io::Error::other("invalid CUDA I/O deadline"))?;
        let mut s=self.inner.locked();
        if s.closing||s.active.is_some()||self.worker.as_ref().is_none_or(|w|w.is_finished()){
            return Err(io::Error::other("CUDA watchdog not available or already armed"));
        }
        s.next=s.next.checked_add(1).ok_or_else(||io::Error::other("CUDA watchdog ticket overflow"))?;
        let id=s.next;
        s.active=Some(Flight{id,until,fired:false});
        self.inner.wake.notify_one();
        Ok(Ticket{owner:self,id:Some(id)})
    }
}
impl Ticket<'_>{
    /// Returns whether the protected operation was cancelled or timed out.
    /// No receipt may be trusted after a terminal action has won the race.
    pub fn finish(mut self)->Finish{
        self.release()
    }
    fn release(&mut self)->Finish{
        // Only the first path releases; consumed finish(self) must not
        // reacquire the mutex when its automatic Drop runs.
        let Some(id)=self.id.take() else{return Finish::Ready;};
        let mut s=self.owner.inner.locked();
        match s.active{
            Some(f) if f.id==id=>{
                // A disarm needs no wake. Armed waits are capped by poll;
                // new arms and shutdown still notify the worker immediately.
                s.active=None;
                if f.fired{Finish::Terminated}
                else if Instant::now()>=f.until{Finish::Deadline}
                else{Finish::Ready}
            }
            _=>Finish::Ready,
        }
    }
}
impl Drop for Ticket<'_>{ fn drop(&mut self){let _=self.release();} }
impl Drop for Watchdog{
    fn drop(&mut self){
        {let mut s=self.inner.locked();s.closing=true;self.inner.wake.notify_one();}
        if let Some(w)=self.worker.take(){let _=w.join();}
    }
}
#[cfg(test)]
mod tests{
    use super::*;
    use std::sync::{atomic::{AtomicBool,Ordering},mpsc};
    #[test]fn waits_idle_and_accepts_only_one_generation(){
        let (tx,rx)=mpsc::channel();
        let w=Watchdog::start(Duration::from_millis(2),||false,move|v|{tx.send(v).unwrap();}).unwrap();
        let a=w.arm(Duration::from_secs(1)).unwrap();
        assert!(w.arm(Duration::from_secs(1)).is_err());
        assert_eq!(a.finish(),Finish::Ready);
        let b=w.arm(Duration::from_secs(1)).unwrap();
        assert!(rx.recv_timeout(Duration::from_millis(20)).is_err());
        assert_eq!(b.finish(),Finish::Ready);
    }
    #[test]fn expiry_and_cancel_each_fire_once_and_poison_receipt(){
        let (tx,rx)=mpsc::channel();
        let cancel=Arc::new(AtomicBool::new(false));
        let c=cancel.clone();
        let w=Watchdog::start(Duration::from_millis(1),move||c.load(Ordering::Acquire),move|v|{tx.send(v).unwrap();}).unwrap();
        let a=w.arm(Duration::ZERO).unwrap();
        assert_eq!(rx.recv_timeout(Duration::from_secs(1)),Ok(Why::Deadline));
        assert_eq!(a.finish(),Finish::Terminated);
        let b=w.arm(Duration::from_secs(1)).unwrap();
        cancel.store(true,Ordering::Release);
        assert_eq!(rx.recv_timeout(Duration::from_millis(500)),Ok(Why::Cancel));
        assert!(rx.try_recv().is_err());
        assert_eq!(b.finish(),Finish::Terminated);
    }
    #[test]fn queued_earlier_deadline_cannot_poison_rearmed_pipe(){
        let (tx,rx)=mpsc::channel();
        let w=Watchdog::start(Duration::from_millis(1),||false,move|v|{tx.send(v).unwrap();}).unwrap();
        for _ in 0..32{drop(w.arm(Duration::from_secs(1)).unwrap());}
        let b=w.arm(Duration::from_millis(20)).unwrap();
        assert_eq!(rx.recv_timeout(Duration::from_secs(1)),Ok(Why::Deadline));
        assert_eq!(b.finish(),Finish::Terminated);
        assert!(rx.try_recv().is_err());
    }
    #[test]fn silent_disarm_still_notifies_on_rearm_and_shutdown(){
        let (seen_tx,seen_rx)=mpsc::channel();
        let (kill_tx,kill_rx)=mpsc::channel();
        let w=Watchdog::start(Duration::from_secs(5),move||{let _=seen_tx.send(());false},move|v|{kill_tx.send(v).unwrap();}).unwrap();
        let a=w.arm(Duration::from_secs(15)).unwrap();
        seen_rx.recv_timeout(Duration::from_secs(1)).unwrap(); // worker has observed the long old request
        assert_eq!(a.finish(),Finish::Ready);
        let b=w.arm(Duration::from_millis(20)).unwrap();
        assert_eq!(kill_rx.recv_timeout(Duration::from_secs(1)),Ok(Why::Deadline));
        assert_eq!(b.finish(),Finish::Terminated);
        drop(w); // joins an idle worker without waiting for poll
    }
    #[test]fn actual_kill_unblocks_child_stdout_and_late_stdout_cannot_win(){
        use std::{io::Read,process::{Command,Stdio}};
        #[cfg(unix)]
        let child=Command::new("sh").args(["-c","exec sleep 15"]).stdout(Stdio::piped()).spawn().unwrap();
        #[cfg(windows)]
        let child=Command::new("powershell").args(["-NoProfile","-Command","Start-Sleep -Seconds 15"]).stdout(Stdio::piped()).spawn().unwrap();
        #[cfg(any(unix,windows))]
        {
            let child=Arc::new(Mutex::new(child));
            let mut out=child.lock().unwrap().stdout.take().unwrap();
            let c=child.clone();
            let w=Watchdog::start(Duration::from_millis(1),||false,move|_|{c.lock().unwrap().kill().unwrap();}).unwrap();
            let t=w.arm(Duration::from_millis(50)).unwrap();
            let mut buf=Vec::new();
            assert_eq!(out.read_to_end(&mut buf).unwrap(),0);
            assert_eq!(t.finish(),Finish::Terminated);
            assert!(!child.lock().unwrap().wait().unwrap().success());
        }
    }
}
