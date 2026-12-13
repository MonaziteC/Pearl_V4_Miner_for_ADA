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
    // None = legacy; Some(false) = K2 requested but not qualified.
    // This certifies a CPU implementation, never a strip or work result.
    pair8: Option<bool>,
    // Owned by the single bound prepare worker, not by any Work or proof.
    prepare_pool: Option<plonky2_maybe_rayon::rayon::ThreadPool>,
    opening_lanes: Option<Arc<OpeningLanes>>,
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
    pub fn request_pair8(&mut self){self.pair8=Some(false);}
    pub fn take_pipeline_b(&mut self)->Option<DeviceBIdentity>{
        Some(DeviceBIdentity{parent:self.parent?,seed:self.device_seed.take()?,raw:self.raw_b.clone()})
    }
}
pub struct Work {
    header: IncompleteBlockHeader,
    job: JobParams,
    av: Tree,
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
    // J1 binding only. HashId::pad would clone the entire raw A and
    // resize it to its existing length. Feed the exact same slice to
    // the canonical keyed tree; its internal proof copy stays owned.
    let av=if retained_scale.is_some() && a.len()==M*K && HASH.chunk_len()==1024 &&
        HASH.padded_len(a.len())==a.len(){
        Arc::new(cache.prepare_a2(hot_k2,||MerkleTree::with_chunk_len(&a,ka,HASH.chunk_len()))?)
    }else{tree(&a,ka)?};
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
    if qualify_pair8 {cache.pair8=Some(false);}
    let (mut t,a,seeds)=commit_host(header,parent,bits,cache)?;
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
        cache.pair8=Some(true);
        log("[ADA_PAIR8_QUALIFIED] c205=1 avx2=1 samples=2 cells=512 prefixes=128 credited=0 PASS");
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
    let noise_a=if let Some(slot)=basis{
        let identity=DeviceBIdentity{parent:work.header.prev_block,seed:seeds.b,raw:cache.raw_b.clone()};
        if let Some((_,f))=slot.f.as_ref().filter(|(owner,_)|owner.same(&identity)){
            let a=cache.prepare_a2(hot_k2,||Ok(sample_noise(0,32,seeds.clone(),&ra,&[]).a))?;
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
    let meta_a=match retained_meta{Some(m)=>m,None=>metadata(&a,M)?};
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
    Ok(PipelinePlan{work,a,b:cache.raw_b.clone(),seeds,noise_a,meta_a,recycle,merkle_us,meta_us,cpu_us:start.elapsed().as_micros()})
}
impl PipelinePlan{
    // A nested transfer can neither cold-start nor replace the B owner.
    pub fn matches_resident_b(&self,b:&DeviceBIdentity)->bool{
        b.same(&DeviceBIdentity{parent:self.work.header.prev_block,seed:self.seeds.b,raw:self.b.clone()})
    }
    pub fn quantize(
        self,resident_b:Option<&DeviceBIdentity>,
        mut quant:impl FnMut(usize,&[u8],&OperandNoise,&[[u32;3]])->Result<Vec<u8>>,
        mut log:impl FnMut(&str),
    )->Result<(Work,DeviceBIdentity)>{
        let started=Instant::now();
        let identity=DeviceBIdentity{parent:self.work.header.prev_block,seed:self.seeds.b,raw:self.b.clone()};
        let reuse=resident_b.is_some_and(|resident|resident.same(&identity));
        let t=Instant::now();
        ensure!(quant(M,&self.a,&self.noise_a,&self.meta_a)?.is_empty(),"GPU resident quantization receipt");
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
        // Only a successful resident-B K2 Q (including 0xa7) can release
        // this allocation. The canonical c205 Merkle tree owns its own copy.
        // Full or disconnected: drop normally, never delay the GPU owner.
        if reuse && self.work.k2.is_some(){
            if let Some(tx)=self.recycle{let _=tx.try_send(self.a);}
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
            values:Sides{a:opening(&self.av,M,K,r,H)?,b:opening(&self.bv,N,K,c,W)?},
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

// Optional Windows policy for private compute workers only. Do not use this
// on the GPU owner, pool transport, controller, or via a process-wide API.
pub mod cpu_eco {
    use std::{marker::PhantomData, rc::Rc};

    #[cfg(windows)]
    #[repr(C)]
    struct ThreadPowerThrottlingState {
        version: u32,
        control_mask: u32,
        state_mask: u32,
    }

    // These match THREAD_INFORMATION_CLASS and THREAD_POWER_THROTTLING_STATE.
    #[cfg(windows)]
    const THREAD_POWER_THROTTLING: i32 = 3;
    #[cfg(windows)]
    const CURRENT_VERSION: u32 = 1;
    #[cfg(windows)]
    const EXECUTION_SPEED: u32 = 1;
    #[cfg(windows)]
    const _: () = assert!(std::mem::size_of::<ThreadPowerThrottlingState>() == 12);

    #[cfg(windows)]
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentThread() -> *mut std::ffi::c_void;
        fn SetThreadInformation(
            thread: *mut std::ffi::c_void,
            class: i32,
            info: *mut std::ffi::c_void,
            size: u32,
        ) -> i32;
    }

    #[cfg(windows)]
    fn apply(use_eco: bool) -> bool {
        // Both masks zero restore Windows' automatic policy; (1, 0)
        // explicitly requests high QoS and would not be restoration.
        let mask = if use_eco { EXECUTION_SPEED } else { 0 };
        let mut state = ThreadPowerThrottlingState {
            version: CURRENT_VERSION,
            control_mask: mask,
            state_mask: mask,
        };
        // The current-thread pseudo handle needs no close. The state is a
        // live ABI-sized input for the duration of this synchronous call.
        unsafe {
            SetThreadInformation(
                GetCurrentThread(),
                THREAD_POWER_THROTTLING,
                (&mut state as *mut ThreadPowerThrottlingState).cast(),
                std::mem::size_of::<ThreadPowerThrottlingState>() as u32,
            ) != 0
        }
    }

    #[cfg(not(windows))]
    fn apply(_use_eco: bool) -> bool { false }

    /// A guard is not Send or Sync: it changes only the creating thread.
    #[must_use]
    pub struct ThreadEco {
        armed: bool,
        _thread_only: PhantomData<Rc<()>>,
    }

    impl ThreadEco {
        pub fn enable() -> Option<Self> {
            if apply(true) {
                Some(Self { armed: true, _thread_only: PhantomData })
            } else {
                None
            }
        }

        /// Returns whether Windows accepted an explicit return to its default
        /// policy. A failed call is reported even if Drop's retry succeeds.
        pub fn restore(mut self) -> bool {
            let restored = !self.armed || apply(false);
            if restored { self.armed = false; }
            restored
        }
    }

    impl Drop for ThreadEco {
        fn drop(&mut self) {
            if self.armed {
                let _ = apply(false);
            }
        }
    }
}
