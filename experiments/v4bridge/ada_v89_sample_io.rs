//! Read authenticated verifier inputs from the producer's retired scratch
//! generation. Only capacity is reused: both complete files must be replaced
//! on every call, before the independent official verifiers may see a slice.
use std::fs::File;
use std::io::{self,Read};
use std::path::Path;
use std::time::Instant;

#[derive(Default,Clone,Copy,Debug)]
pub struct ReadPhases{
    pub open_us:[u128;2],pub stat_us:[u128;2],
    pub read_us:[u128;2],pub eof_us:[u128;2],
}
pub struct SampleBuffers<const STRIPS:usize>{records:[u8;72],strips:Box<[u8]>}
impl<const STRIPS:usize> Default for SampleBuffers<STRIPS>{
    fn default()->Self{Self{records:[0;72],strips:vec![0;STRIPS].into_boxed_slice()}}
}
impl<const STRIPS:usize> SampleBuffers<STRIPS>{
    pub fn read<'a>(&'a mut self,dir:&Path,trace:bool)->io::Result<(&'a [u8],&'a [u8],ReadPhases)>{
        let mut phases=ReadPhases::default();
        file_into(&dir.join("gpu-samples.bin"),&mut self.records,0,trace,&mut phases)?;
        file_into(&dir.join("gpu-strips.bin"),&mut self.strips,1,trace,&mut phases)?;
        Ok((&self.records,&self.strips,phases))
    }
}
fn elapsed(t:Option<Instant>)->u128{t.map_or(0,|x|x.elapsed().as_micros())}
fn file_into(path:&Path,out:&mut [u8],slot:usize,trace:bool,p:&mut ReadPhases)->io::Result<()>{
    let t=trace.then(Instant::now);
    let mut f=File::open(path)?;
    p.open_us[slot]=elapsed(t);
    let t=trace.then(Instant::now);
    // Metadata belongs to this exact handle, never a separate pathname open.
    let meta=f.metadata()?;
    if !meta.is_file()||meta.len()!=out.len() as u64{
        return Err(io::Error::new(io::ErrorKind::InvalidData,"unexpected verifier sample file length or type"));
    }
    p.stat_us[slot]=elapsed(t);
    let t=trace.then(Instant::now);
    f.read_exact(out)?;
    p.read_us[slot]=elapsed(t);
    let t=trace.then(Instant::now);
    expect_eof(&mut f)?;
    p.eof_us[slot]=elapsed(t);
    Ok(())
}
fn expect_eof(r:&mut impl Read)->io::Result<()>{
    let mut b=[0u8;1];
    loop{
        match r.read(&mut b){
            Ok(0)=>return Ok(()),
            Ok(_)=>return Err(io::Error::new(io::ErrorKind::InvalidData,"sample file grew or has trailing bytes")),
            Err(e) if e.kind()==io::ErrorKind::Interrupted=>continue,
            Err(e)=>return Err(e),
        }
    }
}

#[cfg(test)]
mod tests{
    use super::*;
    use std::{fs,path::PathBuf,time::{SystemTime,UNIX_EPOCH}};
    const REAL:usize=393_216;
    struct Tmp(PathBuf);
    impl Tmp{
        fn new()->Self{
            let ns=SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
            let dir=std::env::temp_dir().join(format!("v89-sample-{}-{ns}",std::process::id()));
            fs::create_dir(&dir).unwrap();Self(dir)
        }
        fn put(&self,name:&str,d:impl AsRef<[u8]>){fs::write(self.0.join(name),d).unwrap();}
    }
    impl Drop for Tmp{fn drop(&mut self){let _=fs::remove_dir_all(&self.0);}}
    #[test]fn complete_samples_match_old_reader_and_capacity_never_reuses_contents(){
        let t=Tmp::new();
        let mut sb=SampleBuffers::<REAL>::default();
        let scratch=sb.strips.as_ptr();
        for n in [221u8,253,42]{
            let strips:Vec<_>=(0..REAL).map(|i|n.wrapping_add(i as u8)).collect();
            t.put("gpu-samples.bin",[n;72]);t.put("gpu-strips.bin",&strips);
            let legacy_a=fs::read(t.0.join("gpu-samples.bin")).unwrap();
            let legacy_b=fs::read(t.0.join("gpu-strips.bin")).unwrap();
            let (a,b,_)=sb.read(&t.0,true).unwrap();
            assert_eq!(a,legacy_a);assert_eq!(b,legacy_b);assert_eq!(b.as_ptr(),scratch);
        }
    }
    #[test]fn rejects_missing_short_oversized_or_directory_without_stale_success(){
        let t=Tmp::new();let mut sb=SampleBuffers::<REAL>::default();
        t.put("gpu-samples.bin",[3;72]);t.put("gpu-strips.bin",vec![4;REAL]);
        assert_eq!(sb.read(&t.0,false).unwrap().1[0],4);
        for n in [0,71,73]{t.put("gpu-samples.bin",vec![9;n]);assert!(sb.read(&t.0,false).is_err());}
        t.put("gpu-samples.bin",[7;72]);
        for n in [0,REAL-1,REAL+1]{t.put("gpu-strips.bin",vec![9;n]);assert!(sb.read(&t.0,false).is_err());}
        fs::remove_file(t.0.join("gpu-strips.bin")).unwrap();
        assert!(sb.read(&t.0,false).is_err());
        fs::create_dir(t.0.join("gpu-strips.bin")).unwrap();
        assert!(sb.read(&t.0,false).is_err());
        fs::remove_dir(t.0.join("gpu-strips.bin")).unwrap();
        t.put("gpu-strips.bin",vec![8;REAL]);let (a,b,_)=sb.read(&t.0,false).unwrap();
        assert_eq!(a,[7;72]);assert!(b.iter().all(|x|*x==8));
    }
    #[test]fn exact_read_and_trailing_byte_checks_fail_closed(){
        let mut dst=[0;2];
        assert_eq!(io::Cursor::new([1]).read_exact(&mut dst).unwrap_err().kind(),io::ErrorKind::UnexpectedEof);
        let mut more=io::Cursor::new([2,3,4]);more.read_exact(&mut dst).unwrap();
        assert_eq!(expect_eof(&mut more).unwrap_err().kind(),io::ErrorKind::InvalidData);
        let mut ok=io::Cursor::new([2,3]);ok.read_exact(&mut dst).unwrap();expect_eof(&mut ok).unwrap();
    }
}
