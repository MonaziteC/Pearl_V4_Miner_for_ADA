#[path="ada_v87_thread_cpu.rs"]
mod v87_cpu;
// Narrow adapter compiled inside the pinned verifier module. No changes to verifier/policy.
use super::{prepare_policy_inputs, verify_plain_proof};
use anyhow::{Context, Result, ensure};
use pearl_blake3::MerkleTree;
use plonky2_maybe_rayon::*;
use primitive_types::U256;
use rand::{RngCore, TryRngCore, rngs::OsRng};
use std::{fs, path::Path, sync::Arc, thread, time::Instant};
use crate::v2::ffi::plain_proof::MatrixMerkleProof;
use crate::v4::api::{
    compute::bf16_max,
    dtype::{bf16_to_f32, f32_biased_exponent, f32_to_bf16, f32_to_fp8_e4m3},
    jackpot_policy::JackpotPolicy,
    layout::lane_assignment,
    noise::{OperandNoise, sample_noise},
    plain_proof::PlainProofV4,
    prequant::{BLOCK_SIZE, exact_norms},
    primitives::{BlockHeader, IncompleteBlockHeader, Sides},
    proof_utils::{check_jackpot_difficulty, nbits_to_difficulty},
    public_params::{CommonParams, Device, HashId, JobParams, OperandParams, Quant},
    quantization::{DOWNSCALE_MIN_SCALED_RMS, DOWNSCALING_OFFSET, Fp8E4M3Quant, NORM_FLOOR},
    transcript::{compute_jackpot_ticket, key_a, key_b},
    utils::{B200, E4M3_EXPONENT_BIAS, downscale_g, xor_fold_extract},
};

pub const M: usize = 1600;
pub const N: usize = 10240;
pub const K: usize = 4096;
#[path = "ada_pair8.rs"]
mod pair8;
#[path = "ada_v84_verify.rs"]
mod v84_verify;
pub fn total_probe_summary()->String{v84_verify::total_probe_summary()}
pub use v84_verify::{SampleMemo,SampleTimes,V88PairPhases,V89SampleBuffers};
#[path="ada_v89_sample_io.rs"]
mod v89_io;
#[path = "ada_v85_cache.rs"]
mod v85_cache;
pub use v85_cache::{Mode as V85Mode,Class as V85Class};
pub use crate::v4::api::utils::v86_rank32::{Mode as V86Mode,has_avx2 as v86_has_avx2};

const H: usize = 16;
const W: usize = 32;
const HASH: HashId = HashId::Blake3Chunk1024;
pub const TILES: usize = (M / H) * (N / W);
pub const MACS: u64 = (M as u64) * (N as u64) * (K as u64);
type Tree = Arc<MerkleTree>;
// Session-owned executors only; no Work, witness or result is cached here.
// A synchronous install from the ordinary host thread keeps c205's four
// indexed leaf passes on ONE local worker instead of the global Rayon pool.
struct OpeningLanes {
    bind: plonky2_maybe_rayon::rayon::ThreadPool,
    verify: [plonky2_maybe_rayon::rayon::ThreadPool;2],
}
impl OpeningLanes {
    fn new()->Result<Self>{
        let one=|name:&'static str|plonky2_maybe_rayon::rayon::ThreadPoolBuilder::new()
            .num_threads(1).thread_name(move |_|name.to_owned()).build()
            .context("creating K2 opening lane");
        Ok(Self{bind:one("ada-open-bind")?,verify:[one("ada-open-zero")?,one("ada-open-random")?]})
    }
}
#[derive(Default)]
pub struct Resident {
    parent: Option<[u8; 32]>,
    raw_b: Arc<Vec<u8>>,
    trees: Option<(Tree, Tree)>,
    device_seed: Option<[u8; 32]>,
    // Set only after a live all-opening comparison. Once is telemetry, not a witness.
    flat_a: Option<Arc<std::sync::Once>>,
    // None = legacy; Some(false) = K2 requested but not qualified.
    // This certifies a CPU implementation, never a strip or work result.
    pair8: Option<bool>,
    // Owned by the single bound prepare worker, not by any Work or proof.
    prepare_pool: Option<plonky2_maybe_rayon::rayon::ThreadPool>,
    opening_lanes: Option<Arc<OpeningLanes>>,
    e32: Option<Arc<E32Lut>>,
}
#[derive(Clone)]
pub struct DeviceBIdentity{parent:[u8;32],seed:[u8;32],raw:Arc<Vec<u8>>}
impl DeviceBIdentity{
    fn same(&self,other:&Self)->bool{
        self.parent==other.parent&&self.seed==other.seed&&Arc::ptr_eq(&self.raw,&other.raw)
    }
}
impl Resident {
    // Synchronous local dispatch. Keep the caller's TLS, proof and RNG outside;
    // never install a global pool or transfer a lease to the compute workers.
    fn prepare_a2<T:Send>(&mut self,hot_k2:bool,f:impl FnOnce()->Result<T>+Send)->Result<T>{
        if !hot_k2{return f();}
        if self.prepare_pool.is_none(){
            self.prepare_pool=Some(plonky2_maybe_rayon::rayon::ThreadPoolBuilder::new()
                .num_threads(2).build().context("creating K2 A preparation pool")?);
        }
        let pool=self.prepare_pool.as_ref().context("missing K2 A preparation pool")?;
        pool.install(f)
    }
    pub fn request_pair8(&mut self){self.pair8=Some(false);self.flat_a=None;}
    pub fn take_pipeline_b(&mut self)->Option<DeviceBIdentity>{
        Some(DeviceBIdentity{parent:self.parent?,seed:self.device_seed.take()?,raw:self.raw_b.clone()})
    }
}
pub struct Work {
    header: IncompleteBlockHeader,
    job: JobParams,
    av: AValues,
    av_scale: Tree,
    bv: Tree,
    bv_scale: Tree,
    bits: u32,
    key: [u8; 32],
    ids: Vec<usize>,
    // Only an explicitly bound K2 plan can carry these bytes through Q/F.
    k2: Option<Box<(u32,[u8;157])>>,
    opening_lanes: Option<Arc<OpeningLanes>>,
}
fn random_plane(rows: usize) -> Result<Vec<u8>> {
    random_plane_while(rows,||true).context("infallible live random A source unexpectedly cancelled")
}
fn random_plane_while(rows: usize, keep:impl Fn()->bool) -> Option<Vec<u8>> {
    // Same triangular int8 support as MODE18's original production-shaped path.
    if !keep(){return None;}
    let mut x = vec![0u8; rows*K];
    let mut rng = rand::rng();
    let mut entropy = [0u8; 16384];
    for dst in x.chunks_mut(entropy.len()/2) {
        if !keep(){return None;}
        rng.fill_bytes(&mut entropy[..dst.len()*2]);
        for (v, s) in dst.iter_mut().zip(entropy.chunks_exact(2)) {
            *v = (i16::from(s[0] & 127) + i16::from(s[1] & 127) - 127) as i8 as u8;
        }
    }
    if keep(){Some(x)}else{None}
}
fn tree(v: &[u8], key: [u8; 32]) -> Result<Tree> {
    Ok(Arc::new(MerkleTree::with_chunk_len(&HASH.pad(v), key, HASH.chunk_len())?))
}
fn scale_tree(rows: usize, key: [u8; 32]) -> Result<Tree> {
    let mut v = vec![0u8; 2*rows*K/BLOCK_SIZE];
    for x in v.chunks_exact_mut(2) { x.copy_from_slice(&0x3f80u16.to_le_bytes()); }
    tree(&v,key)
}
fn opening(t: &MerkleTree, rows: usize, width: usize, start: usize, count: usize) -> Result<MatrixMerkleProof> {
    let row_indices: Vec<_> = (start..(start+count)).collect();
    let leaves = MerkleTree::compute_leaf_indices_from_rows(&row_indices, (rows,width), HASH.chunk_len())?;
    Ok(MatrixMerkleProof{proof:t.get_multileaf_proof(&leaves),row_indices})
}
// Every K2 A opening is one aligned 16-row subtree. Preserve the entire
// original plane, but only materialize CVs from level 6 upwards.
struct FlatLevels {
    levels: Vec<Vec<[u8;32]>>,
    root: [u8;32],
}
impl FlatLevels {
    fn build(raw:&[u8],key:[u8;32])->Result<Self>{
        const _:()=assert!(M==1600 && H==16 && K==4096 && H*K==64*1024);
        ensure!(raw.len()==M*K && HASH.chunk_len()==1024 &&
            HASH.padded_len(raw.len())==raw.len(),"FlatA layout");
        let h=pearl_blake3::Blake3Hasher::with_key(key);
        // Absolute BLAKE3 chunk indices; these are NOT 100 standalone roots.
        let bottom:Vec<[u8;32]>=(0..M/H).into_par_iter().map(|r|{
            h.chunk_cv(&raw[r*H*K..(r+1)*H*K],(64*r) as u64)
        }).collect();
        let mut levels=Vec::with_capacity(7);
        levels.push(bottom);
        loop{
            let prev=levels.last().context("missing FlatA layer")?;
            if prev.len()==2{
                let root=h.root_cv(&prev[0],&prev[1]);
                return Ok(Self{levels,root});
            }
            ensure!(prev.len()>2,"bad FlatA layer");
            // 100,50,25,13,7,4,2. Promote an odd tail unchanged.
            let next=prev.chunks(2).map(|v|if v.len()==2{
                h.parent_cv(&v[0],&v[1])
            }else{v[0]}).collect();
            levels.push(next);
        }
    }
    fn open(&self,raw:&[u8],start:usize)->Result<MatrixMerkleProof>{
        ensure!(start<=M-H && start%H==0 && raw.len()==M*K,"FlatA row range");
        let mut i=start/H;
        let first=64*i;
        let mut siblings=Vec::with_capacity(7);
        for level in &self.levels{
            if let Some(&s)=level.get(i^1){siblings.push(s);}
            i>>=1;
        }
        // Fresh owned bytes for each bind, each verifier and each share.
        let proof=pearl_blake3::MerkleProof{
            leaf_data:raw[start*K..(start+H)*K].chunks_exact(1024).map(|x|x.to_vec()).collect(),
            leaf_indices:(first..first+64).collect(),total_leaves:M*K/1024,
            root:self.root,siblings,
        };
        Ok(MatrixMerkleProof{proof,row_indices:(start..start+H).collect()})
    }
    fn qualify(av:&AValues,raw:&[u8],key:[u8;32])->Result<()>{
        let AValues::Full(old)=av else{anyhow::bail!("expected canonical A");};
        let candidate=Self::build(raw,key)?;
        ensure!(old.key()==key && old.root()==candidate.root,"FlatA root");
        for start in (0..M).step_by(H){
            let a=candidate.open(raw,start)?;
            let b=opening(old,M,K,start,H)?;
            ensure!(a.row_indices==b.row_indices && a.proof.root==b.proof.root &&
                a.proof.total_leaves==b.proof.total_leaves && a.proof.leaf_indices==b.proof.leaf_indices &&
                a.proof.leaf_data==b.proof.leaf_data && a.proof.siblings==b.proof.siblings,"FlatA opening");
        }
        Ok(())
    }
}
struct FlatA {
    levels:FlatLevels,raw:Vec<u8>,recycle:Option<RawReturn>,reported:Arc<std::sync::Once>,
}
impl Drop for FlatA {
    fn drop(&mut self){
        // Armed only by a successful resident-B K2 Q. Keep raw until
        // the last Work owner (including verification/share) is gone.
        if let Some(tx)=self.recycle.take(){let _=tx.try_send(std::mem::take(&mut self.raw));}
    }
}
enum AValues { Full(Tree), Flat(Box<FlatA>) }
impl AValues {
    fn raw<'a>(&'a self,full:&'a [u8])->&'a [u8]{
        match self{Self::Full(_)=>full,Self::Flat(f)=>&f.raw}
    }
    fn open(&self,start:usize)->Result<MatrixMerkleProof>{
        match self{Self::Full(t)=>opening(t,M,K,start,H),Self::Flat(f)=>f.levels.open(&f.raw,start)}
    }
}
fn bound(bits:u32) -> [u8;32] {
    let t = nbits_to_difficulty(bits);
    let adj= (H*W*K) as u32;
    let b=if t > U256::MAX/adj {U256::MAX} else { t*adj };
    let mut bytes=[0u8;32]; b.to_little_endian(&mut bytes); bytes
}
fn metadata(v:&[u8],rows:usize)->Result<Vec<[u32;3]>>{
    let ints:Vec<i8>=v.iter().map(|&x|x as i8).collect();
    let ones=vec![0x3f80;rows*K/BLOCK_SIZE];
    let chunks:Result<Vec<_>>=(0..rows.div_ceil(32)).into_par_iter().map(|i|{
        let lo=i*32; let hi=(lo+32).min(rows);
        exact_norms(&ints[lo*K..hi*K],&ones[lo*K/BLOCK_SIZE..hi*K/BLOCK_SIZE],hi-lo,K,BLOCK_SIZE)
    }).collect();
    metadata_norms(chunks?.into_iter().flatten())
}
fn metadata_norms(norms:impl Iterator<Item=(u16,u16)>)->Result<Vec<[u32;3]>>{
    let floor=f32_to_bf16(NORM_FLOOR)?;
    let quant=Fp8E4M3Quant::new(Device::B200);
    let data:Result<Vec<_>>=norms.map(|(l2,linf)|{
        let l2=bf16_max(l2,floor);
        let (a,b)=quant.derive_row_scales(l2,bf16_max(linf,floor),32)?;
        let a=bf16_to_f32(a);
        Ok((a.to_bits(),bf16_to_f32(b).to_bits(),a*bf16_to_f32(l2)))
    }).collect();
    let data=data?;
    let gs=downscale_g(&data.iter().map(|v|v.2).collect::<Vec<_>>(),Device::B200);
    data.into_iter().zip(gs).map(|((a,b,x),g)|{
        ensure!(x.is_finite()&&x>=DOWNSCALE_MIN_SCALED_RMS,"invalid official scaled RMS");
        let exp=f32_biased_exponent(x) as i32-127-DOWNSCALING_OFFSET+E4M3_EXPONENT_BIAS;
        ensure!((0..=15).contains(&exp),"invalid official downscale exponent");
        let th=f32_to_fp8_e4m3(g*x)?;
        Ok([a,b,((exp as u32)<<8)|u32::from(th)])
    }).collect()
}
fn commit_host(
    header:IncompleteBlockHeader,parent:BlockHeader,bits:u32,cache:&mut Resident,
)->Result<(Work,Vec<u8>,Sides<[u8;32]>)>{
    commit_host_a(header,parent,bits,cache,None,None,false)
}
fn commit_host_a(
    header:IncompleteBlockHeader,parent:BlockHeader,bits:u32,cache:&mut Resident,raw_a:Option<Vec<u8>>,
    retained_scale:Option<&mut Option<ScaleA>>,hot_k2:bool,
)->Result<(Work,Vec<u8>,Sides<[u8;32]>)>{
    ensure!(header.prev_block==parent.block_hash(),"parent changed");
    let job=JobParams{ancestor_header:parent,common:CommonParams{k:K as u32,r:32,quant:Quant::Fp8E4M3Prequant,device:Device::B200},
        operands:Sides{a:OperandParams{num_rows:M as u32,hash_id:HASH,tile_size:H as u32},
                       b:OperandParams{num_rows:N as u32,hash_id:HASH,tile_size:W as u32}},moe:None};
    let a=match raw_a{Some(a)=>a,None=>random_plane(M)?};
    ensure!(a.len()==M*K,"bad raw A size");
    if cache.parent!=Some(parent.block_hash()){
        cache.raw_b=Arc::new(random_plane(N)?);
        let kb=key_b(&parent);
        cache.trees=Some((tree(&cache.raw_b,kb)?,scale_tree(N,kb)?));
        cache.parent=Some(parent.block_hash()); cache.device_seed=None;
    }
    let (bv,bv_scale)=cache.trees.as_ref().context("missing cached B commitments")?.clone();
    let ka=key_a(&header);
    let (av,a)=if let Some(reported)=cache.flat_a.clone().filter(|_|hot_k2){
        let levels=cache.prepare_a2(true,||FlatLevels::build(&a,ka))?;
        // No second raw copy. The legacy plan slot is empty only in this arm.
        (AValues::Flat(Box::new(FlatA{levels,raw:a,recycle:None,reported})),Vec::new())
    }else{
        let full=if retained_scale.is_some() && a.len()==M*K && HASH.chunk_len()==1024 &&
            HASH.padded_len(a.len())==a.len(){
            Arc::new(cache.prepare_a2(hot_k2,||MerkleTree::with_chunk_len(&a,ka,HASH.chunk_len()))?)
        }else{tree(&a,ka)?};
        (AValues::Full(full),a)
    };
    // The A value tree above stays per-work. The fixed scale bytes are
    // LE16(0x3f80) repeated M*K/BLOCK_SIZE times. Open each proof anew;
    // only the immutable, canonically built source tree is shared.
    let av_scale=if let Some(slot)=retained_scale{
        if let Some(s)=slot.as_ref().filter(|s|s.header==header && s.tree.key()==ka &&
            s.tree.num_leaves()==HASH.padded_len(2*M*K/BLOCK_SIZE)/HASH.chunk_len()){
            Arc::clone(&s.tree)
        }else{
            let t=scale_tree(M,ka)?;
            *slot=Some(ScaleA{header,tree:Arc::clone(&t)});
            t
        }
    }else{scale_tree(M,ka)?};
    let opening_lanes=if hot_k2{
        if cache.opening_lanes.is_none(){cache.opening_lanes=Some(Arc::new(OpeningLanes::new()?));}
        Some(Arc::clone(cache.opening_lanes.as_ref().context("missing K2 opening lanes")?))
    }else{None};
    let mut t=Work{header,job,av,av_scale,bv,bv_scale,bits,key:[0;32],ids:Vec::new(),k2:None,opening_lanes};
    let open=||t.proof(0)?.parse_proof(&header);
    let (_,pp)=match &t.opening_lanes{Some(lanes)=>lanes.bind.install(open)?,None=>open()?};
    let seeds=pp.noise_seeds(&header);
    t.key=pp.jackpot_key(&header);
    Ok((t,a,seeds))
}
pub fn prepare(
    header:IncompleteBlockHeader, parent:BlockHeader, bits:u32, path:&Path, admission:bool, cache:&mut Resident,
    mut quant:impl FnMut(usize,&[u8],&OperandNoise,&[[u32;3]],bool)->Result<Vec<u8>>,
    mut log:impl FnMut(&str),
)->Result<Work>{
    let started=std::time::Instant::now();
    let qualify_pair8=admission && cache.pair8.is_some();
    if qualify_pair8 {cache.pair8=Some(false);cache.e32=None;}
    let (mut t,a,seeds)=commit_host(header,parent,bits,cache)?;
    let seed_a=seeds.a;
    let seed_b=seeds.b;
    let reuse=cache.device_seed==Some(seed_b)&&!admission;
    let merkle_us=started.elapsed().as_micros();
    let mut seed=[0;8]; OsRng.try_fill_bytes(&mut seed).context("OS entropy unavailable")?;
    t.ids=if admission {(0..16).map(|i|i*(TILES-1)/15).collect()} else {vec![0,1+(u64::from_le_bytes(seed)%(TILES as u64-1)) as usize]};
    let ra:Vec<_>=(0..M as u32).collect();
    let rb:Vec<_>=if reuse{vec![]}else{(0..N as u32).collect()};
    let noise=sample_noise(K,32,seeds,&ra,&rb);
    let mut metadata_us=0u128;
    let mut gpu_quant_us=0u128;
    let mut prepare_plane=|rows,raw:&[u8],no:&OperandNoise|->Result<Vec<u8>>{
        let start=std::time::Instant::now(); let row=metadata(raw,rows)?;
        metadata_us+=start.elapsed().as_micros();
        let start=std::time::Instant::now();let q=quant(rows,raw,no,&row,admission)?;
        gpu_quant_us+=start.elapsed().as_micros();
        ensure!(if admission {q.len()==rows*K&&q.iter().all(|x|x&127!=127)} else {q.is_empty()},"GPU resident quantization receipt");
        Ok(q)
    };
    let qa=prepare_plane(M,&a,&noise.a)?;
    let qb=if reuse {Vec::new()} else {prepare_plane(N,&cache.raw_b,&noise.b)?};
    if admission{
        fs::write(path.join("a.bin"),&qa)?;
        fs::write(path.join("b.bin"),&qb)?;
    }else{fs::write(path.join("deferred26.flag"),b"1")?;}
    let mut params=Vec::from(*b"PRLSCN01");
    for v in [M,N,K]{params.extend_from_slice(&(v as u32).to_le_bytes());}
    params.extend_from_slice(&t.key);
    params.extend_from_slice(&bound(bits));
    let mut req=Vec::new();
    for (sample_ix,&id) in t.ids.iter().enumerate() {
        req.extend_from_slice(&(id as u32).to_le_bytes());
        if admission {
            let (a,b,dig)=if sample_ix<2{
                // The two first of the existing sixteen live, uncredited
                // admission samples run a bitwise Rank32 comparison. The
                // hook returns canonical values; neither GPU work nor data
                // selected by the protocol changes.
                let (sample,r)=crate::v4::api::utils::v86_rank32::scoped(V86Mode::Qualify,||t.sample_core(id,qualify_pair8))?;
                ensure!(!r.rejected&&r.calls==2&&r.fast==0&&r.qualified_a==1&&r.qualified_b==1,
                    "fixed V92: official AVX2 admission comparison failed on sample {}; no credit",sample_ix);
                sample
            }else{t.sample(id)?};
            let (tr,tc)=(id/(N/W),id%(N/W));
            ensure!(a==qa[tr*H*K..(tr+1)*H*K]&&b==qb[tc*W*K..(tc+1)*W*K],"independent official quantized strip mismatch");
            req.extend_from_slice(&dig);
        }else {req.extend_from_slice(&[0;32]);}
    }
    fs::write(path.join("params.bin"),params)?;
    fs::write(path.join("samples.bin"),req)?;
    cache.device_seed=Some(seed_b);
    if admission{log("[ADA_HOST_FIXED_RANK32] official_samples=2 exact_A=2 exact_B=2 timing_abba=0 credited=0 PASS");}
    if qualify_pair8 {
        ensure!(t.ids.len()==16,"Pair8 missing admission samples");
        // Existing uncredited admission only. The current Q and all
        // qualification checks consumed the canonical E_A, never this copy.
        // Only the optional table is disabled on rejection; do not catch
        // or override any failure from the original admission path.
        match E32Lut::build(){
            Err(_)=>log("[ADA_E32_LUT] hot=0 disabled=1 reason=build"),
            Ok(lut)=>match cache.prepare_a2(true,||Ok(lut.draw(&seed_a,&ra))){
                Ok(Some(check)) if check.len()==M*32 && check==noise.a.e=>{
                    cache.e32=Some(Arc::new(lut));
                }
                Ok(Some(_))=>log("[ADA_E32_LUT] hot=0 disabled=1 reason=bytes"),
                Ok(None)=>log("[ADA_E32_LUT] hot=0 disabled=1 reason=shape_or_range"),
                Err(_)=>log("[ADA_E32_LUT] hot=0 disabled=1 reason=dispatch"),
            },
        }
        cache.pair8=Some(true);
        log("[ADA_PAIR8_QUALIFIED] c205=1 avx2=1 samples=2 cells=512 prefixes=128 credited=0 PASS");
        // Once per uncredited admission, on the very same full canonical A.
        if FlatLevels::qualify(&t.av,&a,key_a(&t.header)).is_ok(){
            cache.flat_a=Some(Arc::new(std::sync::Once::new()));
            log("[ADA_FLATA_GATE] openings=100 leaves=6400 credited=0 PASS");
        }else{
            cache.flat_a=None;
            log("[ADA_FLATA_GATE] disabled=1 fallback=canonical");
        }
    }
    log(&format!("[ADA_PREP] merkle_rng_us={merkle_us} meta_us={metadata_us} quant_cuda_wire_us={gpu_quant_us} total_us={} reused_B={}",started.elapsed().as_micros(),u8::from(reuse)));
    Ok(t)
}
// The CPU stage does not update the GPU B seed. The GPU owner may reuse B
// only after the previous F acknowledgement, never from a queued CPU plan.
pub struct PipelinePlan{
    work:Work,a:Vec<u8>,b:Arc<Vec<u8>>,seeds:Sides<[u8;32]>,
    noise_a:OperandNoise,meta_a:Vec<[u32;3]>,
    recycle:Option<RawReturn>,
    used_e32:Option<Arc<E32Lut>>,
    merkle_us:u128,meta_us:u128,cpu_us:u128,
}
// A single ahead producer owns the receiver for its thread lifetime.
// At most four returned allocations, no worker, blocking operation or
// fallback to old data. Neither a request nor a Work travels this way.
type RawReturn=std::sync::mpsc::SyncSender<Vec<u8>>;
std::thread_local! {
    static RAW_A_SPARES:(RawReturn,std::sync::mpsc::Receiver<Vec<u8>>)=
        std::sync::mpsc::sync_channel(4);
}
// Intentionally no header/parent/target, transcript key, nonce, lease or files.
pub struct UnboundA { raw:Vec<u8>, meta:Vec<[u32;3]>, recycle:Option<RawReturn>,
    pub rng_us:u128, pub meta_us:u128, pub fused:bool }
pub fn prepare_unbound_a(keep:impl Fn()->bool)->Result<Option<UnboundA>>{
    let begin=Instant::now();
    let Some(raw)=random_plane_while(M,&keep) else{return Ok(None);};
    let rng_us=begin.elapsed().as_micros();
    if !keep(){return Ok(None);}
    let begin=Instant::now();
    let meta=metadata(&raw,M)?;
    let meta_us=begin.elapsed().as_micros();
    if !keep(){return Ok(None);}
    Ok(Some(UnboundA{raw,meta,recycle:None,rng_us,meta_us,fused:false}))
}
// J-only unbound A. The two integer reductions piggyback on the triangular
// conversion; no second traversal of the plane, extra draw, or new worker.
#[cfg(target_arch="x86_64")]
#[target_feature(enable="avx2")]
unsafe fn triangular_row(dst:&mut [u8;K],pairs:&[u8;2*K])->(u32,u8){
    use std::arch::x86_64::*;
    const _:()=assert!(K==4096 && K%32==0);
    let mask=_mm256_set1_epi8(127);
    let one=_mm256_set1_epi8(1);
    let bias=_mm256_set1_epi16(127);
    let mut acc=_mm256_setzero_si256();
    let mut peak=_mm256_setzero_si256();
    for i in (0..K).step_by(32){
        // Exactly 64 input bytes, 32 output bytes. The final iteration
        // ends at 2*K and K respectively; no alignment assumption.
        let x=unsafe{_mm256_loadu_si256(pairs.as_ptr().add(2*i).cast())};
        let y=unsafe{_mm256_loadu_si256(pairs.as_ptr().add(2*i+32).cast())};
        let a=_mm256_sub_epi16(_mm256_maddubs_epi16(_mm256_and_si256(x,mask),one),bias);
        let b=_mm256_sub_epi16(_mm256_maddubs_epi16(_mm256_and_si256(y,mask),one),bias);
        // 0..254 then -127..127; neither maddubs nor pack saturates.
        // Each dword adds four squares, at most 512*127^2 for the row.
        let sq=_mm256_add_epi32(_mm256_madd_epi16(a,a),_mm256_madd_epi16(b,b));
        acc=_mm256_add_epi32(acc,sq);
        let packed=_mm256_packs_epi16(a,b);
        peak=_mm256_max_epu8(peak,_mm256_abs_epi8(packed));
        // Lane-local pack interleaves groups [a0,b0,a1,b1] of eight.
        // 0xd8 selects qwords [0,2,1,3], restoring the RNG order.
        let ordered=_mm256_permute4x64_epi64::<0xd8>(packed);
        unsafe{_mm256_storeu_si256(dst.as_mut_ptr().add(i).cast(),ordered);}
    }
    let mut sums=[0u32;8];let mut maxima=[0u8;32];
    unsafe{
        _mm256_storeu_si256(sums.as_mut_ptr().cast(),acc);
        _mm256_storeu_si256(maxima.as_mut_ptr().cast(),peak);
    }
    (sums.into_iter().sum(),maxima.into_iter().max().unwrap())
}

#[cfg(target_arch="x86_64")]
fn unit_a_norms(stats:Vec<(u32,u8)>)->Result<Vec<(u16,u16)>>{
    use crate::v4::api::prequant::{l2_frame_width,round_l2_to_grid};
    use crate::v4::circuit::scale_stark::stark::rne_sqrt_hat;
    const _:()=assert!(BLOCK_SIZE==8 && K==4096);
    let wl2=l2_frame_width(K)?;
    ensure!(stats.len()==M && wl2==15,"bad unit-scale A shape");
    stats.into_iter().map(|(sum,peak)|{
        // c205 prequant::row_norms, all scale codes 0x3f80:
        // M=128, 2*E*=254 on every live block. The block shifts
        // vanish. Dead blocks add zero; an all-zero row skips sqrt.
        let s=u64::from(sum)<<(14+wl2);
        let l2=if s==0{0}else{
            let claim=rne_sqrt_hat(s,254,i64::from(wl2),K as u64);
            round_l2_to_grid(((claim.exp<<7)+claim.mantissa) as u16)
        };
        ensure!(l2<0x7f80,"A norm exceeds bfloat16 range");
        Ok((l2,f32_to_bf16(f32::from(peak))?))
    }).collect()
}
pub fn prepare_unbound_a_j1(keep:impl Fn()->bool)->Result<Option<UnboundA>>{
    #[cfg(target_arch="x86_64")]
    if v86_has_avx2(){
        const _:()=assert!(M==1600 && M%2==0 && 4*K==16384);
        let begin=Instant::now();
        if !keep(){return Ok(None);}
        // Treat every byte as stale until ALL rows have been freshly
        // generated. Every early exit drops this Vec instead of returning it.
        let (mut raw,recycle)=RAW_A_SPARES.with(|(tx,rx)|{
            let v=rx.try_recv().ok().filter(|v|v.len()==M*K)
                .unwrap_or_else(||vec![0u8;M*K]);
            (v,tx.clone())
        });
        let mut rng=rand::rng();
        let mut entropy=[0u8;16384];
        let mut stats=Vec::with_capacity(M);
        // Keep random_plane_while's thread-local stream, one cancellation
        // check and one 16384-byte fill per 8192 output bytes (two rows).
        for dst in raw.chunks_mut(entropy.len()/2){
            if !keep(){return Ok(None);}
            rng.fill_bytes(&mut entropy[..dst.len()*2]);
            for (row,pairs) in dst.chunks_exact_mut(K).zip(entropy.chunks_exact(2*K)){
                let row=<&mut [u8;K]>::try_from(row).expect("whole A row");
                let pairs=<&[u8;2*K]>::try_from(pairs).expect("whole entropy row");
                // AVX2 was checked above; immutable entropy and output do not alias.
                stats.push(unsafe{triangular_row(row,pairs)});
            }
        }
        if !keep(){return Ok(None);}
        let rng_us=begin.elapsed().as_micros();
        if !keep(){return Ok(None);}
        let begin=Instant::now();
        let meta=metadata_norms(unit_a_norms(stats)?.into_iter())?;
        let meta_us=begin.elapsed().as_micros();
        if !keep(){return Ok(None);}
        return Ok(Some(UnboundA{raw,meta,recycle:Some(recycle),rng_us,meta_us,fused:true}));
    }
    // Does not relax session admission; directly use the canonical scalar
    // conversion and exact_norms if this helper is used without AVX2.
    prepare_unbound_a(keep)
}
struct ScaleA{header:IncompleteBlockHeader,tree:Tree}
// c205b5e5 noise::sample_noise draws F_A from seedB with Side::A;
// k sets only the number of F lines, never the E_A source or address.
// Store no Work, A raw, E, sample, proof or ticket. The identity also
// owns the resident raw B allocation so its address cannot be recycled.
#[derive(Default)]
pub struct PipelineBasis{f:Option<(DeviceBIdentity,Vec<u8>)>,scale:Option<ScaleA>}
pub enum RequestTarget<'a>{Files(&'a Path),K2(u32)}
pub enum PairInput<'a>{
    Files(&'a Path,&'a mut V89SampleBuffers),
    Direct(&'a [u8],&'a [u8]),
}
pub fn pipeline_prepare(
    header:IncompleteBlockHeader,parent:BlockHeader,bits:u32,target:RequestTarget<'_>,cache:&mut Resident,ahead:Option<UnboundA>,
)->Result<PipelinePlan>{
    pipeline_prepare_with_basis(header,parent,bits,target,cache,ahead,None)
}
pub fn pipeline_prepare_with_basis(
    header:IncompleteBlockHeader,parent:BlockHeader,bits:u32,target:RequestTarget<'_>,cache:&mut Resident,ahead:Option<UnboundA>,
    mut basis:Option<&mut PipelineBasis>,
)->Result<PipelinePlan>{
    let start=Instant::now();
    let (raw,retained_meta,recycle)=match ahead {
        Some(a)=>(Some(a.raw),Some(a.meta),a.recycle),
        None=>(None,None,None),
    };
    let hot_k2=matches!(&target,RequestTarget::K2(_))&&cache.pair8==Some(true)&&basis.is_some();
    let (mut work,a,seeds)=commit_host_a(header,parent,bits,cache,raw,basis.as_deref_mut().map(|b|&mut b.scale),hot_k2)?;
    let merkle_us=start.elapsed().as_micros();
    let mut sample_seed=[0;8];OsRng.try_fill_bytes(&mut sample_seed).context("OS entropy unavailable")?;
    work.ids=vec![0,1+(u64::from_le_bytes(sample_seed)%(TILES as u64-1)) as usize];
    let ra:Vec<_>=(0..M as u32).collect();
    let mut used_e32=None;
    let noise_a=if let Some(slot)=basis{
        let identity=DeviceBIdentity{parent:work.header.prev_block,seed:seeds.b,raw:cache.raw_b.clone()};
        if let Some((_,f))=slot.f.as_ref().filter(|(owner,_)|owner.same(&identity)){
            let lut=if hot_k2{cache.e32.clone()}else{None};
            let (a,used)=cache.prepare_a2(hot_k2,||{
                if let Some(e)=lut.as_ref().and_then(|t|t.draw(&seeds.a,&ra)){
                    return Ok((OperandNoise{e,f:Vec::new()},true));
                }
                // No qualified table or rejected shape/range: discard any
                // partial bytes and regenerate the whole E_A canonically.
                Ok((sample_noise(0,32,seeds.clone(),&ra,&[]).a,false))
            })?;
            if used{used_e32=lut;}
            ensure!(a.e.len()==M*32 && a.f.is_empty() && f.len()==K*32,"bad A basis shape");
            // Keep the sender's original owned, full E/F contract.
            OperandNoise{e:a.e,f:f.clone()}
        }else{
            let a=sample_noise(K,32,seeds.clone(),&ra,&[]).a;
            ensure!(a.e.len()==M*32 && a.f.len()==K*32,"bad fresh A basis shape");
            slot.f=Some((identity,a.f.clone()));
            a
        }
    }else{sample_noise(K,32,seeds.clone(),&ra,&[]).a};
    let t=Instant::now();
    let meta_a=match retained_meta{Some(m)=>m,None=>metadata(work.av.raw(&a),M)?};
    let meta_us=t.elapsed().as_micros();
    // Both routes use the original, single serialization of actual Work.
    let mut params=Vec::from(*b"PRLSCN01");
    for v in [M,N,K]{params.extend_from_slice(&(v as u32).to_le_bytes());}
    params.extend_from_slice(&work.key);
    params.extend_from_slice(&bound(bits));
    let mut req=Vec::new();
    for &id in &work.ids{req.extend_from_slice(&(id as u32).to_le_bytes());req.extend_from_slice(&[0;32]);}
    match target{
        RequestTarget::Files(path)=>{
            fs::write(path.join("deferred26.flag"),b"1")?;
            fs::write(path.join("params.bin"),params)?;
            fs::write(path.join("samples.bin"),req)?;
        }
        RequestTarget::K2(seq)=>{
            ensure!(cache.pair8==Some(true),"K2 requires prior Pair8 admission");
            ensure!(seq!=0 && params.len()==84 && req.len()==72 && work.ids.len()==2 &&
                work.ids[0]==0 && (1..TILES).contains(&work.ids[1]),"invalid K2 request");
            let mut bytes=[0;157];
            bytes[..84].copy_from_slice(&params);
            bytes[84..156].copy_from_slice(&req);
            bytes[156]=b'1';
            work.k2=Some(Box::new((seq,bytes)));
        }
    }
    Ok(PipelinePlan{work,a,b:cache.raw_b.clone(),seeds,noise_a,meta_a,recycle,used_e32,merkle_us,meta_us,cpu_us:start.elapsed().as_micros()})
}
impl PipelinePlan{
    // A nested transfer can neither cold-start nor replace the B owner.
    pub fn matches_resident_b(&self,b:&DeviceBIdentity)->bool{
        b.same(&DeviceBIdentity{parent:self.work.header.prev_block,seed:self.seeds.b,raw:self.b.clone()})
    }
    pub fn quantize(
        mut self,resident_b:Option<&DeviceBIdentity>,
        mut quant:impl FnMut(usize,&[u8],&OperandNoise,&[[u32;3]])->Result<Vec<u8>>,
        mut log:impl FnMut(&str),
    )->Result<(Work,DeviceBIdentity)>{
        let started=Instant::now();
        let identity=DeviceBIdentity{parent:self.work.header.prev_block,seed:self.seeds.b,raw:self.b.clone()};
        let reuse=resident_b.is_some_and(|resident|resident.same(&identity));
        let t=Instant::now();
        ensure!(quant(M,self.work.av.raw(&self.a),&self.noise_a,&self.meta_a)?.is_empty(),"GPU resident quantization receipt");
        let mut quant_us=t.elapsed().as_micros();
        let mut meta_us=self.meta_us;
        if !reuse{
            let rb:Vec<_>=(0..N as u32).collect();
            let noise_b=sample_noise(K,32,self.seeds,&[],&rb).b;
            let t=Instant::now();
            let meta_b=metadata(&self.b,N)?;
            meta_us+=t.elapsed().as_micros();
            let t=Instant::now();
            ensure!(quant(N,&self.b,&noise_b,&meta_b)?.is_empty(),"GPU resident quantization receipt");
            quant_us+=t.elapsed().as_micros();
        }
        log(&format!("[ADA_PREP] merkle_rng_us={} meta_us={meta_us} quant_cuda_wire_us={quant_us} total_us={} reused_B={}",self.merkle_us,self.cpu_us+started.elapsed().as_micros(),u8::from(reuse)));
        // Only a successful resident-B K2 Q (including 0xa7) arms recycling.
        if reuse && self.work.k2.is_some(){
            if let Some(lut)=self.used_e32{
                lut.reported.call_once(||log("[ADA_E32_LUT] admission_bytes=51200 hot=1 rows=1600 q_ack=1"));
            }
            match &mut self.work.av{
                AValues::Full(_)=>{if let Some(tx)=self.recycle{let _=tx.try_send(self.a);}}
                AValues::Flat(f)=>{
                    f.recycle=self.recycle;
                    f.reported.call_once(||log("[ADA_FLATA] k2=1 q_ack=1 raw_owner=work"));
                }
            }
        }
        Ok((self.work,identity))
    }
}
impl Work{
    pub fn k2_request(&self,seq:u32)->Result<&[u8;157]>{
        let (owner,bytes)=self.k2.as_deref().context("missing K2 request")?;
        ensure!(*owner==seq,"wrong K2 request owner");
        Ok(bytes)
    }
    fn proof(&self,id:usize)->Result<PlainProofV4>{
        ensure!(id<TILES,"tile out of range");
        let (r,c)=(id/(N/W)*H,id%(N/W)*W);
        Ok(PlainProofV4{job:self.job.clone(),ancestor_chain:vec![],
            values:Sides{a:self.av.open(r)?,b:opening(&self.bv,N,K,c,W)?},
            scales:Sides{a:opening(&self.av_scale,M,2*K/BLOCK_SIZE,r,H)?,b:opening(&self.bv_scale,N,2*K/BLOCK_SIZE,c,W)?},
            moe_witness:None})
    }
    fn sample(&self,id:usize)->Result<(Vec<u8>,Vec<u8>,[u8;32])>{
        self.sample_core(id,false)
    }
    fn sample_core(&self,id:usize,qualify:bool)->Result<(Vec<u8>,Vec<u8>,[u8;32])>{
        let (pp,a,b)=prepare_policy_inputs(&self.header,&self.proof(id)?)?;
        ensure!(pp.jackpot_key(&self.header)==self.key,"independent jackpot key mismatch");
        let v=if qualify {
            pair8::qualify(&a.built.noised_part,&b.built.noised_part)?
        }else{B200{}.matmul_fp8(&a.built.noised_part,&b.built.noised_part,None,H,W,K)?};
        let msg=xor_fold_extract(&v,&lane_assignment(H,W));
        let dig=compute_jackpot_ticket(&pp.noise_seeds(&self.header).a,&msg).jackpot;
        Ok((a.built.noised_part,b.built.noised_part,dig))
    }
    pub fn check_resident(&self,path:&Path)->Result<()>{
        let g=fs::read(path.join("gpu-samples.bin"))?;
        let strips=fs::read(path.join("gpu-strips.bin"))?;
        ensure!(g.len()==self.ids.len()*36&&strips.len()==self.ids.len()*(H+W)*K,"GPU strips/record length mismatch");
        for ((&id,d),s) in self.ids.iter().zip(g.chunks_exact(36)).zip(strips.chunks_exact((H+W)*K)){
            ensure!(d[..4]==(id as u32).to_le_bytes(),"GPU sample id changed");
            let (a,b,want)=self.sample(id)?;
            ensure!(a==s[..H*K]&&b==s[H*K..]&&want==d[4..],"official resident GPU strip/ticket mismatch");
        }
        Ok(())
    }
    // Same two official samples, immutable work, and same input bytes.
    // Both scoped verifiers are joined even if one reports an error or panics.
    pub fn check_pipeline_pair(&self,path:&Path)->Result<[u128;2]>{
        const STRIP:usize=(H+W)*K;
        ensure!(self.ids.len()==2,"pipeline must retain both official samples");
        let sample_path=path.join("gpu-samples.bin");
        let strip_path=path.join("gpu-strips.bin");
        ensure!(fs::metadata(&sample_path)?.len()==72&&fs::metadata(&strip_path)?.len()==(2*STRIP) as u64,
            "GPU strips/record length mismatch");
        let g=fs::read(sample_path)?;
        let strips=fs::read(strip_path)?;
        ensure!(g.len()==72&&strips.len()==2*STRIP,"GPU strips/record length changed");
        let check=|i:usize|->Result<u128>{
            let t=Instant::now();
            let id=self.ids[i];
            let d=&g[i*36..(i+1)*36];
            let strip=&strips[i*STRIP..(i+1)*STRIP];
            ensure!(d[..4]==(id as u32).to_le_bytes(),"GPU sample id changed");
            let (a,b,want)=self.sample(id)?;
            ensure!(a==strip[..H*K]&&b==strip[H*K..]&&want==d[4..],"official resident GPU strip/ticket mismatch");
            Ok(t.elapsed().as_micros())
        };
        official_pair(||check(0),||check(1))
    }
    pub fn proof_bytes(&self,id:usize,got:&[u8])->Result<Option<Vec<u8>>>{
        let p=self.proof(id)?;
        let (pp,a,b)=prepare_policy_inputs(&self.header,&p)?;
        let Some(msg)=JackpotPolicy::for_device(Device::B200).evaluate(&a,&b,K,H,W)? else{return Ok(None);};
        let ticket=compute_jackpot_ticket(&pp.noise_seeds(&self.header).a,&msg);
        ensure!(ticket.jackpot.as_slice()==got,"GPU hit differs from independent official ticket");
        check_jackpot_difficulty(&ticket.jackpot,self.bits,H as u32,W as u32,K as u32)?;
        let serialized=p.to_bytes()?;
        verify_plain_proof(&self.header,&PlainProofV4::from_bytes(&serialized)?,Some(self.bits))?;
        Ok(Some(serialized))
    }
}


// Used by the production verifier, including error precedence and both joins.
fn official_pair<A:Send,B:Send>(
    a:impl FnOnce()->Result<A>+Send,b:impl FnOnce()->Result<B>+Send,
)->Result<[u128;2]> where A:Into<u128>,B:Into<u128>{
    let (a,b)=official_pair_values(a,b)?;
    Ok([a.into(),b.into()])
}
#[derive(Default,Clone,Copy,Debug)]
pub struct V88ThreadPhases{
    pub spawn_begin:[u128;2],pub spawn_end:[u128;2],
    pub join_begin:[u128;2],pub join_end:[u128;2],
}
fn official_pair_values<A:Send,B:Send>(
    a:impl FnOnce()->Result<A>+Send,b:impl FnOnce()->Result<B>+Send,
)->Result<(A,B)>{
    official_pair_values_v88(a,b,None).map(|(result,_)|result)
}
fn official_pair_values_v88<A:Send,B:Send>(
    a:impl FnOnce()->Result<A>+Send,b:impl FnOnce()->Result<B>+Send,
    base:Option<Instant>,
)->Result<((A,B),V88ThreadPhases)>{
    let ts=||base.map_or(0,|t|t.elapsed().as_micros());
    thread::scope(|scope|{
        let mut time=V88ThreadPhases::default();
        time.spawn_begin[0]=ts();let v0=scope.spawn(a);time.spawn_end[0]=ts();
        time.spawn_begin[1]=ts();let v1=scope.spawn(b);time.spawn_end[1]=ts();
        time.join_begin[0]=ts();let r0=v0.join();time.join_end[0]=ts();
        time.join_begin[1]=ts();let r1=v1.join();time.join_end[1]=ts();
        Ok(((r0.map_err(|_|anyhow::anyhow!("official sample 0 panicked"))??,
            r1.map_err(|_|anyhow::anyhow!("official sample 1 panicked"))??),time))
    })
}

#[cfg(test)]
mod pipeline_verifier_tests{
    #[test] fn unbound_random_a_honours_cancellation_before_or_during_generation(){
        use std::cell::Cell;
        assert!(super::prepare_unbound_a(||false).unwrap().is_none());
        let calls=Cell::new(0);
        assert!(super::prepare_unbound_a(||{calls.set(calls.get()+1);calls.get()<3}).unwrap().is_none());
        assert_eq!(calls.get(),3);
    }

    use super::*;
    use std::sync::{Barrier,atomic::{AtomicUsize,Ordering}};
    #[test] fn verifier_outer_clock_brackets_both_workers(){
        let base=Instant::now();
        let sample=||{
            let start=base.elapsed().as_micros();
            thread::yield_now();
            Ok((start,base.elapsed().as_micros()))
        };
        let ((a,b),r)=official_pair_values_v88(sample,sample,Some(base)).unwrap();
        for (i,(enter,exit)) in [a,b].into_iter().enumerate(){
            assert!(r.spawn_begin[i]<=r.spawn_end[i]&&r.spawn_begin[i]<=enter&&enter<=exit);
            assert!(r.join_begin[i]<=r.join_end[i]&&exit<=r.join_end[i]);
        }
    }
    #[test] fn both_official_checks_run_concurrently_before_success(){
        let gate=Barrier::new(2);
        let calls=AtomicUsize::new(0);
        let out=official_pair(||{gate.wait();calls.fetch_add(1,Ordering::SeqCst);Ok(11u128)},
                              ||{gate.wait();calls.fetch_add(1,Ordering::SeqCst);Ok(21u128)}).unwrap();
        assert_eq!(out,[11,21]);assert_eq!(calls.load(Ordering::SeqCst),2);
    }
    #[test] fn independently_drawn_factors_match_the_original_combined_request(){
        let seeds=Sides{a:[5;32],b:[6;32]};
        let both=sample_noise(64,32,seeds,&[0,33],&[19,65]);
        let a=sample_noise(64,32,seeds,&[0,33],&[]).a;
        let b=sample_noise(64,32,seeds,&[],&[19,65]).b;
        assert_eq!((a.e,a.f),(both.a.e,both.a.f));
        assert_eq!((b.e,b.f),(both.b.e,both.b.f));
    }
    #[test] fn gpu_b_reuse_binds_parent_seed_and_live_allocation(){
        let key=DeviceBIdentity{parent:[0;32],seed:[1;32],raw:Arc::new(vec![2;8])};
        assert!(key.same(&key.clone()));
        assert!(!key.same(&DeviceBIdentity{parent:[3;32],..key.clone()}));
        assert!(!key.same(&DeviceBIdentity{seed:[4;32],..key.clone()}));
        assert!(!key.same(&DeviceBIdentity{raw:Arc::new(vec![2;8]),..key.clone()}));
    }
    #[test] fn one_failed_sample_cannot_publish_and_other_is_joined(){
        let calls=AtomicUsize::new(0);
        let out=official_pair(||{calls.fetch_add(1,Ordering::SeqCst);Ok(11u128)},
                              ||{calls.fetch_add(1,Ordering::SeqCst);Err::<u128,_>(anyhow::anyhow!("sample mismatch"))});
        assert!(out.is_err());assert_eq!(calls.load(Ordering::SeqCst),2);
    }
}

// K2 E_A only. No keys, noise bytes, job/seed identities or proof data
// are cached. One qualification and hot-use marker per Resident.
struct E32Lut {
    positive:Vec<[u8;128]>,
    reported:std::sync::Once,
}
impl E32Lut {
    // c205 noise::normalize_line at rank 32:
    // 32 <= sumsq <= 524288, floor(sqrt(1024*sumsq)) = 181..23170.
    // Its exact f32 cast rounds monotonically to BF16 0x4335..0x46b5.
    const LO:u16=0x4335;
    const HI:u16=0x46b5;
    fn build()->Result<Self>{
        use crate::v4::api::{compute::{bf16_div,bf16_mul},quantization::NOISE_TARGET_NORM};
        let numer=f32_to_bf16((NOISE_TARGET_NORM*32.0) as f32)?;
        let mut x=[0u16;128];
        for (i,v) in x.iter_mut().enumerate(){*v=f32_to_bf16((i+1) as f32)?;}
        let mut positive=Vec::with_capacity(usize::from(Self::HI-Self::LO)+1);
        for denom in Self::LO..=Self::HI{
            let scale=bf16_div(numer,denom)?;
            let mut row=[0u8;128];
            for (dst,&xi) in row.iter_mut().zip(&x){
                *dst=f32_to_fp8_e4m3(bf16_to_f32(bf16_mul(xi,scale)?))?;
                ensure!(*dst!=0 && *dst<=126,"E32 invalid finite magnitude");
            }
            positive.push(row);
        }
        Ok(Self{positive,reported:std::sync::Once::new()})
    }
    fn draw(&self,seed:&[u8;32],indices:&[u32])->Option<Vec<u8>>{
        use crate::v4::api::{noise::{NoiseFactor,Side},transcript::{subkey,LABEL_NOISE_LINE}};
        if indices.len()!=M||indices.iter().enumerate().any(|(i,&r)|r!=i as u32){return None;}
        let key=subkey(LABEL_NOISE_LINE,Some(seed));
        let mut e=vec![0u8;M*32];
        e.par_chunks_mut(32).enumerate().try_for_each(|(i,line)|->Option<()>{
            // Same keyed, zero-padded 64-byte address and first 32 XOF bytes
            // as c205 sample_line. Never replace the two official samples.
            let mut material=[0u8;64];
            material[0]=Side::A as u8;
            material[1]=NoiseFactor::E as u8;
            material[2..6].copy_from_slice(&indices[i].to_le_bytes());
            let mut h=blake3::Hasher::new_keyed(&key);
            h.update(&material);
            h.finalize_xof().fill(line);
            let sumsq:u64=line.iter().map(|&b|{
                let m=u64::from(b&127)+1;
                m*m
            }).sum();
            let scaled=(sumsq*1024).isqrt();
            if !(181..=23170).contains(&scaled){return None;}
            let denom=f32_to_bf16(scaled as f32).ok()?;
            let row=self.positive.get(usize::from(denom.checked_sub(Self::LO)?))?;
            // xi is exactly representable. Positive scale, BF16 multiply
            // and E4M3 round-even/saturation preserve its sign independently.
            for b in line{
                let v=*b;
                *b=(v&128)|row[usize::from(v&127)];
            }
            Some(())
        })?;
        Some(e)
    }
}
