//! Test only the process-lifetime I/O watchdog, after the original V86 trial.
//! Same job, normal fresh work once, two samples, no change to GPU math.
use super::v86_cpu::{Point,TickDiff};
pub const N:usize=32;
const WARM:usize=6;
type Job=(u64,u32);
#[derive(Clone,Copy,Debug,Default)]
pub struct Stamp{generation:u32,pub persistent:bool}
#[derive(Clone,Copy,Debug,Default)]
pub struct Arm{pub wall:u128,pub p95:u128,pub ticks:TickDiff}
#[derive(Clone,Copy,Debug)]
pub enum Event{None,Begin,Discard(&'static str),Control(&'static str),Choice{persistent:bool,arms:[Arm;4],tail_ok:bool}}
pub struct Trial{
    enabled:bool,done:bool,winner:bool,active:bool,draining:bool,attempts:u8,until:u128,
    job:Option<Job>,generation:u32,arm:usize,issue_n:usize,seen:usize,last_seq:u32,
    first:Option<Point>,tail:[u128;N],arms:[Arm;4],
}
impl Trial{
    pub fn new(now:u128,enabled:bool)->Self{
        Self{enabled,done:!enabled,winner:false,active:false,draining:false,attempts:0,until:now.saturating_add(75_000_000),job:None,
             generation:1,arm:0,issue_n:0,seen:0,last_seq:0,first:None,tail:[0;N],arms:[Arm::default();4]}
    }
    pub fn measuring(&self)->bool{self.active||self.draining}
    pub fn sync(&mut self,now:u128,job:Option<Job>,prereqs:bool,drained:bool)->Event{
        if self.done{return Event::None;}
        if now>=self.until{return self.stop("deadline");}
        if self.active&&self.job!=job{return self.discard("job_or_target_changed");}
        if self.draining&&(!prereqs||self.job!=job){self.draining=false;self.job=None;}
        if self.enabled&&!self.active&&prereqs&&job.is_some(){
            if self.attempts>=2{return self.stop("retry_bound");}
            self.job=job;self.draining=true;
        }
        if self.draining&&drained{
            self.draining=false;self.active=true;self.attempts+=1;self.arm=0;self.last_seq=0;
            self.arms=[Arm::default();4];self.next();
            return Event::Begin;
        }
        Event::None
    }
    fn next(&mut self){
        self.generation+=1;self.first=None;self.seen=0;self.issue_n=0;self.tail.fill(0);
    }
    fn mode(&self)->bool{self.arm==1||self.arm==2}
    pub fn preview(&self,j:Job)->Option<Stamp>{
        if self.draining{return None;}
        if !self.active{return Some(Stamp{generation:0,persistent:self.done&&self.winner});}
        if self.job!=Some(j)||self.issue_n>=WARM+N{return None;}
        Some(Stamp{generation:self.generation,persistent:self.mode()})
    }
    pub fn issue(&mut self,s:Stamp){if self.active&&s.generation==self.generation{self.issue_n+=1;}}
    pub fn points_needed(&self,s:Stamp)->bool{
        self.active&&s.generation==self.generation&&(self.seen+1==WARM||self.seen+1==WARM+N)
    }
    fn stop(&mut self,why:&'static str)->Event{
        self.active=false;self.draining=false;self.done=true;self.winner=false;
        Event::Control(why)
    }
    pub fn invalidate(&mut self)->Event{self.stop("v86_backend_changed")}
    pub fn finish(&mut self)->Event{if self.done{Event::None}else{self.stop("incomplete_session")}}
    pub fn discard(&mut self,why:&'static str)->Event{
        if !self.active&&!self.draining{return Event::None;}
        self.active=false;self.draining=false;self.next();
        Event::Discard(why)
    }
    pub fn observe(&mut self,s:Stamp,j:Job,seq:u32,verify:u128,point:Option<Point>)->Event{
        if !self.active||s.generation!=self.generation{return Event::None;}
        if self.job!=Some(j)||s.persistent!=self.mode()||seq<=self.last_seq||self.seen>=self.issue_n||verify==0{
            return self.discard("identity_order_or_sample");
        }
        self.last_seq=seq;self.seen+=1;
        if self.seen==WARM{
            self.first=point;
            if self.first.is_none(){return self.stop("missing_cpu_meter");}
        }else if self.seen>WARM{self.tail[self.seen-WARM-1]=verify;}
        if self.seen<WARM+N{return Event::None;}
        let Some((groups,wall,ticks))=self.first.and_then(|x|point.and_then(|y|x.between(y)))else{return self.stop("invalid_cpu_endpoint");};
        if groups!=N as u64||ticks.total()==0{return self.discard("not_equal_real_credits");}
        self.tail.sort_unstable();
        self.arms[self.arm]=Arm{wall,p95:self.tail[(N*95).div_ceil(100)-1],ticks};
        if self.arm<3{self.arm+=1;self.next();return Event::None;}
        let [a,b,c,d]=self.arms;
        let total=|x:Arm|x.ticks.total();
        let host=|x:Arm|x.ticks.hu as u128+x.ticks.hk as u128;
        let tail_ok=b.p95<=a.p95.saturating_add(1000)&&c.p95<=d.p95.saturating_add(1000);
        self.winner=tail_ok&&b.wall<=a.wall&&c.wall<=d.wall&&total(b)<total(a)&&total(c)<total(d)
            &&host(b)<host(a)&&host(c)<host(d)&&(total(b)+total(c))*100<=(total(a)+total(d))*97;
        self.active=false;self.done=true;
        Event::Choice{persistent:self.winner,arms:self.arms,tail_ok}
    }
}
#[cfg(test)]
mod tests{
    use super::*;
    use super::super::v86_cpu::{Pair,ProcessTicks};
    fn p(n:u32,w:u128,k:u64)->Point{
        Point{job:(1,9),credit:n as u64,elapsed_us:w,ticks:Pair{
            host:ProcessTicks{creation:1,user:k,kernel:k},
            engine:ProcessTicks{creation:2,user:k/2,kernel:k/2}}}
    }
    fn complete(candidate_wall:u128,candidate_cpu:u64)->Event{
        let mut t=Trial::new(0,true);assert!(matches!(t.sync(0,Some((1,9)),false,true),Event::None));
        assert!(matches!(t.sync(1,Some((1,9)),true,false),Event::None));
        assert!(t.preview((1,9)).is_none()); // no starvation waiting for an accidental empty queue
        assert!(matches!(t.sync(2,Some((1,9)),true,true),Event::Begin));
        let(mut q,mut w,mut k)=(0,100,200);
        let mut e=Event::None;
        for arm in [false,true,true,false]{
            for _ in 0..(WARM+N){
                let s=t.preview((1,9)).unwrap();assert_eq!(s.persistent,arm);t.issue(s);
                q+=1;w+=if arm{candidate_wall}else{26_000};k+=if arm{candidate_cpu}else{500};
                e=t.observe(s,(1,9),q,25_000,t.points_needed(s).then(||p(q,w,k)));
            }
        }
        e
    }
    #[test]fn actual_cpu_win_and_equal_throughput_required(){
        assert!(matches!(complete(26_000,450),Event::Choice{persistent:true,..}));
        assert!(matches!(complete(26_010,450),Event::Choice{persistent:false,..}));
        assert!(matches!(complete(26_000,497),Event::Choice{persistent:false,..}));
    }
    #[test]fn expired_job_and_controller_fallback(){
        let mut t=Trial::new(0,true);let j=(1,9);
        assert!(matches!(t.sync(0,Some(j),true,true),Event::Begin));
        assert!(matches!(t.sync(1,Some((1,10)),true,false),Event::Discard(_)));
        assert!(!t.preview((1,10)).unwrap().persistent);
        assert!(matches!(t.sync(75_000_001,Some(j),true,true),Event::Control(_)));
        assert!(!t.preview(j).unwrap().persistent);
    }
}
