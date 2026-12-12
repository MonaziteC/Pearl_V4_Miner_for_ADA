//! Narrow dispatch for c205 noisy_quantize only. The reference remains default
//! for submitted proofs, initial admission and every noneligible shape.
use crate::v4::api::public_params::Device;
use anyhow::Result;
use std::{cell::Cell,time::Instant};
#[path="ada_v86_noise.rs"]
mod simd;
pub use self::simd::has_avx2;

#[derive(Clone,Copy,Debug,Default,PartialEq,Eq)]
pub enum Mode{#[default] Off,Scalar,Qualify,Fast}
#[derive(Clone,Copy,Debug,Default)]
pub struct RankStats{
    pub us:u128,pub calls:u32,pub fast:u32,pub qualified_a:u32,pub qualified_b:u32,pub rejected:bool,
}
thread_local!{static ACTIVE:Cell<(Mode,RankStats)>=Cell::new((Mode::Off,RankStats{
    us:0,calls:0,fast:0,qualified_a:0,qualified_b:0,rejected:false
}));}
pub fn scoped<T>(mode:Mode,run:impl FnOnce()->Result<T>)->Result<(T,RankStats)>{
    struct Restore((Mode,RankStats));
    impl Drop for Restore{
        fn drop(&mut self){ACTIVE.set(self.0);}
    }
    let _restore=Restore(ACTIVE.replace((mode,RankStats::default())));
    let x=run()?;
    Ok((x,ACTIVE.get().1))
}
pub(crate) fn noise(device:Device,e:&[u8],f:&[u8],rows:usize,n:usize,rank:usize)->Result<Vec<f32>>{
    let canonical=||device.matmul_fp8(e,f,None,rows,n,rank);
    let (mode,mut stats)=ACTIVE.get();
    if mode==Mode::Off || device!=Device::B200 || rank!=32 || n!=4096 || (rows!=16 && rows!=32){
        return canonical();
    }
    let t=Instant::now();
    stats.calls+=1;
    let out=match mode {
        Mode::Qualify=>{
            let reference=canonical()?;
            match simd::multiply(e,f,rows,n){
                Some(trial) if reference.len()==trial.len() &&
                    reference.iter().zip(trial.iter()).all(|(a,b)|a.to_bits()==b.to_bits())=>{
                    if rows==16{stats.qualified_a+=1;}else{stats.qualified_b+=1;}
                }
                _=>stats.rejected=true,
            }
            // Qualifying work uses the original output; a candidate mismatch
            // is an explicit rejection, never silently trusted.
            reference
        },
        Mode::Fast=>{
            if let Some(out)=simd::multiply(e,f,rows,n){stats.fast+=1;out}
            else{stats.rejected=true;canonical()?}
        },
        _=>canonical()?,
    };
    stats.us+=t.elapsed().as_micros();
    ACTIVE.set((mode,stats));
    Ok(out)
}
