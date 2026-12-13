//! Pair8: fixed-shape K4096 replay on authenticated CPU strips, never GPU data.
//! Distinct from both the E*F rank kernel and the test-only V92 implementation.
use super::{B200, H, K, W};
use anyhow::{Result, ensure};

const G: usize = 32;
const LANES: usize = 8;
const BLOCKS: usize = W / LANES;
const _: () = assert!(H == 16 && W == 32 && K == 4096 &&
    G == crate::v4::api::utils::MMA_GROUP_PRODUCTS);

fn check(a: &[u8], b: &[u8]) -> Result<()> {
    ensure!(a.len() == H*K && b.len() == W*K, "Pair8 operand shape");
    ensure!(a.iter().chain(b).all(|&x| x & 127 != 127), "Pair8 invalid FP8");
    ensure!(super::v86_has_avx2(), "Pair8 requires AVX2");
    Ok(())
}

// Only on the first two *existing*, uncredited K2 admission samples.
// c205's own windowed routine, not the fast path, supplies both the oracle
// and the returned vector. K is divisible by 32: the final singleton repeat
// of a finite normal FP32 value is the identity; exact zero is canonical +0.
pub(super) fn qualify(a: &[u8], b: &[u8]) -> Result<Vec<f32>> {
    check(a,b)?;
    let official = B200{}.matmul_fp8_partials(a,b,H,W,K)?;
    ensure!(official.len() == H*W && official.iter().all(|p| p.len() == K/G),
        "Pair8 reference prefix shape");
    let _ = checked_run(a,b,Some(&official))?;
    Ok(official.iter().map(|p| {
        let v = p[K/G - 1];
        if v == 0.0 { 0.0 } else { v }
    }).collect())
}

pub(super) fn replay(a: &[u8], b: &[u8]) -> Result<Vec<f32>> {
    check(a,b)?;
    checked_run(a,b,None)
}

fn checked_run(a: &[u8], b: &[u8], reference: Option<&[Vec<f32>]>) -> Result<Vec<f32>> {
    // Both callers already checked AVX2 and exact source shape.
    #[cfg(target_arch="x86_64")]
    { unsafe { simd::run(a,b,reference) } }
    #[cfg(not(target_arch="x86_64"))]
    { let _ = (a,b,reference); anyhow::bail!("Pair8 unsupported architecture") }
}

#[cfg(target_arch="x86_64")]
mod simd {
    use super::{BLOCKS,G,H,K,LANES,W};
    use anyhow::{Result, ensure};
    use std::arch::x86_64::*;

    #[derive(Clone, Copy)]
    struct Carry { exp: __m256i, mant: __m256i }
    #[derive(Clone, Copy, Default)]
    struct Strip { exp: [i32; LANES], coeff: [i32; LANES] }

    // A and B carry 9 and 10 trailing zeros respectively. VPMADDWD sees
    // (signed mantissa scaled into i16, zero) in each 32-bit lane.
    #[inline]
    fn decode<const S: u32>(x: u8) -> (i32,i32) {
        let e = i32::from((x >> 3) & 15);
        let m = i32::from(x & 7) + if e == 0 { 0 } else { 8 };
        let c = if x & 128 == 0 { m } else { -m };
        (if m == 0 { -64 } else { e.max(1) - 7 }, (c << S) as u16 as i32)
    }

    // The only collapse routine, shared unchanged by admission and normal
    // replay. Neither partials, GPU strips nor a reference enter this function.
    #[inline(never)]
    #[target_feature(enable="avx2")]
    unsafe fn window(a: &[u8], b: &[u8], base: usize, carry: &mut [Carry; H*BLOCKS]) {
        let z = _mm256_setzero_si256();
        let mut rows = [[(0,0); G]; H];
        for (r, row) in rows.iter_mut().enumerate() {
            for (k, x) in row.iter_mut().enumerate() {
                *x = decode::<9>(a[r*K+base+k]);
            }
        }
        let mut cols = [Strip::default(); G];
        for block in 0..BLOCKS {
            for lane in 0..LANES {
                let off = (block*LANES + lane)*K + base;
                for (k, col) in cols.iter_mut().enumerate() {
                    let (ex,cf) = decode::<10>(b[off+k]);
                    col.exp[lane] = ex;
                    col.coeff[lane] = cf;
                }
            }
            for (r,row) in rows.iter().enumerate() {
                let c = &mut carry[r*BLOCKS+block];
                // Zero terms have exponent <= -56, below every nonzero
                // product (>= -12) and every nonzero carry (>= -18).
                // An all-zero window is independent of its unused anchor.
                let mut anchor = c.exp;
                for k in 0..G {
                    // Each fixed eight-i32 field spans exactly 32 bytes.
                    let e = unsafe { _mm256_loadu_si256(cols[k].exp.as_ptr().cast()) };
                    anchor = _mm256_max_epi32(anchor,
                        _mm256_add_epi32(_mm256_set1_epi32(row[k].0),e));
                }
                // Align magnitudes before applying the sign, including carry.
                // VPSRLVD yields zero if the nonnegative distance is >= 32.
                let prev = _mm256_slli_epi32::<2>(c.mant);
                let mut x = _mm256_sign_epi32(_mm256_srlv_epi32(_mm256_abs_epi32(prev),
                    _mm256_sub_epi32(anchor,c.exp)),prev);
                let mut y = z;
                for i in 0..16 {
                    // The two independent halves share the single anchor.
                    for (k,sum) in [(i,&mut x),(i+16,&mut y)] {
                        let e = unsafe { _mm256_loadu_si256(cols[k].exp.as_ptr().cast()) };
                        let bcf = unsafe { _mm256_loadu_si256(cols[k].coeff.as_ptr().cast()) };
                        let dist = _mm256_sub_epi32(anchor,
                            _mm256_add_epi32(_mm256_set1_epi32(row[k].0),e));
                        let p = _mm256_madd_epi16(_mm256_set1_epi32(row[k].1),bcf);
                        let u = _mm256_srlv_epi32(_mm256_abs_epi32(p),dist);
                        *sum = _mm256_add_epi32(*sum,_mm256_sign_epi32(u,p));
                    }
                }
                // abs(x),abs(y) <= 16*225*2^19 + 4*(2^24-1) < 2^31.
                // Sign is exact before the wrapping add; abs(x+y) < 2^32.
                let neg = _mm256_cmpgt_epi32(_mm256_sub_epi32(z,y),x);
                let mag = _mm256_sub_epi32(_mm256_xor_si256(_mm256_add_epi32(x,y),neg),neg);
                // Obtain floor(log2(mag)) via the top nonzero 16-bit limb.
                // Conversion of 0..65535 is exact in all FP rounding modes.
                let hi = _mm256_srli_epi32::<16>(mag);
                let small = _mm256_cmpeq_epi32(hi,z);
                let limb = _mm256_blendv_epi8(hi,mag,small);
                let eb = _mm256_srli_epi32::<23>(_mm256_castps_si256(_mm256_cvtepi32_ps(limb)));
                let top = _mm256_add_epi32(_mm256_sub_epi32(eb,_mm256_set1_epi32(127)),
                    _mm256_andnot_si256(small,_mm256_set1_epi32(16)));
                // 26 bits followed by discarding 2 is exactly the leading 24
                // bits. mag==0 has top=-127; the oversized shift gives zero.
                let m = _mm256_srli_epi32::<8>(_mm256_sllv_epi32(mag,
                    _mm256_sub_epi32(_mm256_set1_epi32(31),top)));
                let ex = _mm256_add_epi32(anchor,_mm256_sub_epi32(top,_mm256_set1_epi32(25)));
                c.exp = _mm256_blendv_epi8(ex,_mm256_set1_epi32(-133),_mm256_cmpeq_epi32(mag,z));
                c.mant = _mm256_sub_epi32(_mm256_xor_si256(m,neg),neg);
            }
        }
    }

    #[target_feature(enable="avx2")]
    pub(super) unsafe fn run(a:&[u8], b:&[u8], reference:Option<&[Vec<f32>]>) -> Result<Vec<f32>> {
        let mut carry = [Carry { exp: _mm256_set1_epi32(-133),
            mant: _mm256_setzero_si256() }; H*BLOCKS];
        let mut out = vec![0.0; H*W];
        for g in 0..K/G {
            unsafe { window(a,b,g*G,&mut carry) };
            if g+1 == K/G || reference.is_some() {
                for (i,c) in carry.iter().enumerate() {
                    let (mut e,mut m) = ([0i32;LANES],[0i32;LANES]);
                    unsafe {
                        _mm256_storeu_si256(e.as_mut_ptr().cast(),c.exp);
                        _mm256_storeu_si256(m.as_mut_ptr().cast(),c.mant);
                    }
                    for lane in 0..LANES {
                        let pos = i*LANES + lane;
                        let v = f32::from(crate::v4::api::utils::GFloat {
                            sign:m[lane]<0, exponent:e[lane], significand:m[lane].unsigned_abs()
                        });
                        if let Some(oracle) = reference {
                            ensure!(v.to_bits() == oracle[pos][g].to_bits(),
                                "Pair8 B200 prefix mismatch at cell {pos}, group {g}");
                        }
                        out[pos]=v;
                    }
                }
            }
        }
        Ok(out)
    }
}
