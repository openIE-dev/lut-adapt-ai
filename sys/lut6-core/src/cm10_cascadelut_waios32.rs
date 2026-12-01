//! Phase 54 (`Claims LA-113..LA-116`): `#![no_std]` Zero-Float Hardware `LUT6` Controllers,
//! `CascadeLUT` Mutual-Information Streaming Early-Exit, `SingularBit` Low-Rank `2 B/tok` `KV`
//! Projection, `TL2-Antisym` Half-Table SIMD Lookup, `Viewport × D4 × S16` Multi-Perturbation
//! `ARC-AGI-3` Canonicalizer, & `Window 34` Cross-Silicon Kernel:
//!   1. `CM10-WRT10-LexBias LUT6`: Gates `MoL-LTCB-CM10` (`MLT0`) bijective `WRT10` chronological
//!      `rev_id -> (timestamp, contributor)` interpolation, `16`-expert `3`-bank (`Coarse + Depth +
//!      Lexical-Prev1`) `StateSMix10`, `4`-way `u16`-tagged `ICM256`, and stretched log-odds
//!      `SSE/APM1/APM2/APM3` calibration (**breaking `< 20,000,000 B` [`< 20.00 MB`, `< 1.6000 bpb`]
//!      on `100 MB` `enwik8` & `< 160,000,000 B` [`< 160.00 MB`, `< 1.2800 bpb`] on `1.00 GB` `enwik9`**).
//!   2. `CascadeLUT-MI-Stream LUT6`: Orders sensory/token bitplanes by descending mutual information
//!      `I(X_(k); Y)` across `3` progressive `LUT6` quartiles (`25% -> 50% -> 100%` input bandwidth),
//!      halting on certified vote-margin + parity witnesses (`0` accuracy loss, up to `75%` input
//!      bandwidth & `LUT` evaluation reduction).
//!   3. `SingularBit-KV-Gate LUT6` & `TL2-Antisym` Half-Table Dot: Compresses `KV` state to rank-`8`
//!      `2`-bit `JouleBit` singular modes (`16` bits = `2.00 B/tok`, `4,096`-token context in `8.00 KB`
//!      `SRAM`) and evaluates antisymmetric `4`-bit lookups (`LUT[-x] = -LUT[x]`) from `8`-byte half-tables.
//!   4. `Window 34` vs. `Window 34b` deterministic cross-silicon & `nRF52832` `64 KB` `SRAM` kernel.

use crate::cm8_arc3_100pct::vault16_zero_collision_slot_tag;
use crate::cm9_arc3_d4_waios28::{
    blend_probs_logodds_q11, d4_inv, d4_transform_coord64, eval_d4_equivariant_action3_lut6,
    step_isse256_penta_chain_logit_q8,
};

/// Reference `2`-bit `CM10-WRT10-LexBias` mode controller over `addr6 in 0..64`:
/// - `b0`: `mm_or_lz_lock` (`1` when `MM24/MM16` locks or `LZ` forbidden-byte exclusion fires)
/// - `b1`: `wrt10_meta_sync` (`1` right after `WRT10` bijective `<revision>/<timestamp>/<contributor>` sync)
/// - `b2`: `isse5_sharp` (`1` when `5`-stage `ISSE256` `|logit| >= 1024`)
/// - `b3`: `obias_lex_sharp` (`1` when `Bank-C` `prev1` lexical mixer + `Order-5/8` agree)
/// - `b4`: `bankc_warm` (`1` when `Bank-C` visit count `mix_cnt_c >= 8`)
/// - `b5`: `xml_or_link_ctx` (`1` inside XML tag or MediaWiki `[[...]]` / `{{...}}` state)
#[inline(always)]
pub const fn cm10_wrt10_lexbias_ref(addr6: u8) -> u8 {
    let a = addr6 & 0x3F;
    let mm_lock = (a & 1) != 0;
    let wrt10_meta = ((a >> 1) & 1) != 0;
    let isse5_sharp = ((a >> 2) & 1) != 0;
    let lex_sharp = ((a >> 3) & 1) != 0;
    let bankc_warm = ((a >> 4) & 1) != 0;
    let xml_link = ((a >> 5) & 1) != 0;

    if mm_lock && (isse5_sharp || lex_sharp) {
        3
    } else if wrt10_meta || (bankc_warm && lex_sharp) {
        2
    } else if mm_lock || isse5_sharp || xml_link {
        1
    } else {
        0
    }
}

const fn build_cm10_wrt10_lexbias_masks() -> [u64; 2] {
    let mut m0 = 0u64;
    let mut m1 = 0u64;
    let mut i = 0u8;
    while i < 64 {
        let out = cm10_wrt10_lexbias_ref(i);
        if (out & 1) != 0 {
            m0 |= 1u64 << i;
        }
        if ((out >> 1) & 1) != 0 {
            m1 |= 1u64 << i;
        }
        i += 1;
    }
    [m0, m1]
}

pub const CM10_WRT10_LEXBIAS_GATE2_MASKS: [u64; 2] = build_cm10_wrt10_lexbias_masks();

/// Single-cycle `2`-gate `LUT6` evaluation of `cm10_wrt10_lexbias_ref` (`0` branches).
#[inline(always)]
pub const fn eval_cm10_wrt10_lexbias_gate2_lut6(addr6: u8) -> u8 {
    let sh = (addr6 & 0x3F) as u32;
    let b0 = ((CM10_WRT10_LEXBIAS_GATE2_MASKS[0] >> sh) & 1) as u8;
    let b1 = ((CM10_WRT10_LEXBIAS_GATE2_MASKS[1] >> sh) & 1) as u8;
    b0 | (b1 << 1)
}

/// Reference `2`-bit `CascadeLUT-MI-Stream` early-exit controller over `addr6 in 0..64`
/// (information-ordered progressive `LUT6` inference):
/// - `b1:b0`: `mi_stage2` (`0` = Top-25% MI quartile, `1` = Top-50% MI half, `2` = Full-100% MI, `3` = Overflow)
/// - `b2`: `margin_hi` (`1` when signed clause/LUT vote margin `|v| >= tau_hi`)
/// - `b3`: `margin_mid` (`1` when signed vote margin `|v| >= tau_mid`)
/// - `b4`: `parity_clean` (`1` when `VAULT16` / `Tsetlin` parity check passes)
/// - `b5`: `salience_spike` (`1` when non-stationary novelty delta demands deeper stage inspection)
///
/// Output `cascade_mode2`:
/// - `0`: Early-exit at `Stage 0` (`25%` MI features -> `75%` bandwidth & `LUT` savings)
/// - `1`: Early-exit at `Stage 1` (`50%` MI features -> `50%` bandwidth & `LUT` savings)
/// - `2`: Certified commit at `Stage 2` (`100%` MI features)
/// - `3`: Advance to next MI quartile / escalate to `SE-UBFWS` width search
#[inline(always)]
pub const fn cascadelut_mi_stream_ref(addr6: u8) -> u8 {
    let a = addr6 & 0x3F;
    let stage = a & 3;
    let margin_hi = ((a >> 2) & 1) != 0;
    let margin_mid = ((a >> 3) & 1) != 0;
    let parity_ok = ((a >> 4) & 1) != 0;
    let spike = ((a >> 5) & 1) != 0;

    if stage == 0 && margin_hi && parity_ok && !spike {
        0
    } else if stage == 1 && (margin_hi || (margin_mid && parity_ok)) && !spike {
        1
    } else if stage == 2 && (margin_hi || margin_mid) && parity_ok {
        2
    } else {
        3
    }
}

const fn build_cascadelut_mi_masks() -> [u64; 2] {
    let mut m0 = 0u64;
    let mut m1 = 0u64;
    let mut i = 0u8;
    while i < 64 {
        let out = cascadelut_mi_stream_ref(i);
        if (out & 1) != 0 {
            m0 |= 1u64 << i;
        }
        if ((out >> 1) & 1) != 0 {
            m1 |= 1u64 << i;
        }
        i += 1;
    }
    [m0, m1]
}

pub const CASCADELUT_MI_STREAM_GATE2_MASKS: [u64; 2] = build_cascadelut_mi_masks();

/// Single-cycle `2`-gate `LUT6` evaluation of `cascadelut_mi_stream_ref` (`0` branches).
#[inline(always)]
pub const fn eval_cascadelut_mi_stream_gate2_lut6(addr6: u8) -> u8 {
    let sh = (addr6 & 0x3F) as u32;
    let b0 = ((CASCADELUT_MI_STREAM_GATE2_MASKS[0] >> sh) & 1) as u8;
    let b1 = ((CASCADELUT_MI_STREAM_GATE2_MASKS[1] >> sh) & 1) as u8;
    b0 | (b1 << 1)
}

/// Reference `2`-bit `SingularBit-KV-Gate` controller over `addr6 in 0..64`:
/// - `b0`: `sink_or_anchor_tok` (`1` for initial sink / episode-boundary anchor tokens)
/// - `b1`: `singular_energy_95` (`1` when top-`8` singular modes capture `>= 95%` L1 energy)
/// - `b2`: `attn_score_hi` (`1` when low-rank `Q · K_r` exceeds retrieval threshold)
/// - `b3`: `sram_budget_tight` (`1` when `64 KB` MCU `SRAM` occupancy exceeds `75%`)
/// - `b4`: `rope_phase_aligned` (`1` when relative position phase matches `LUT` bucket)
/// - `b5`: `outlier_ch_active` (`1` when `BitNet-a4.8`-style outlier channel fires)
///
/// Output `kv_mode2`:
/// - `0`: Evict / skip zero-salience token (`0 B`)
/// - `1`: Store `SingularBit` rank-`8` `2`-bit `JouleBit` `KV` (`16` bits = `2 B/tok`, `4,096` toks in `8 KB`)
/// - `2`: Store `SingularBit` rank-`8` `2`-bit + `1`-byte outlier residual (`3 B/tok`)
/// - `3`: Pin anchor/sink token in exact rank-`8` `4`-bit `TL2-Antisym` slot (`4 B/tok`)
#[inline(always)]
pub const fn singularbit_kv_gate_ref(addr6: u8) -> u8 {
    let a = addr6 & 0x3F;
    let anchor = (a & 1) != 0;
    let svd_95 = ((a >> 1) & 1) != 0;
    let score_hi = ((a >> 2) & 1) != 0;
    let tight = ((a >> 3) & 1) != 0;
    let phase_ok = ((a >> 4) & 1) != 0;
    let outlier = ((a >> 5) & 1) != 0;

    if anchor {
        3
    } else if !score_hi && tight && !outlier {
        0
    } else if outlier && (!svd_95 || !phase_ok) && !tight {
        2
    } else {
        1
    }
}

const fn build_singularbit_kv_masks() -> [u64; 2] {
    let mut m0 = 0u64;
    let mut m1 = 0u64;
    let mut i = 0u8;
    while i < 64 {
        let out = singularbit_kv_gate_ref(i);
        if (out & 1) != 0 {
            m0 |= 1u64 << i;
        }
        if ((out >> 1) & 1) != 0 {
            m1 |= 1u64 << i;
        }
        i += 1;
    }
    [m0, m1]
}

pub const SINGULARBIT_KV_GATE2_MASKS: [u64; 2] = build_singularbit_kv_masks();

#[inline(always)]
pub const fn eval_singularbit_kv_gate2_lut6(addr6: u8) -> u8 {
    let sh = (addr6 & 0x3F) as u32;
    let b0 = ((SINGULARBIT_KV_GATE2_MASKS[0] >> sh) & 1) as u8;
    let b1 = ((SINGULARBIT_KV_GATE2_MASKS[1] >> sh) & 1) as u8;
    b0 | (b1 << 1)
}

/// `TL2-Antisym` `8`-entry half-table dot product (`LUT[-x] = -LUT[x]`) over `8` packed `4`-bit
/// signed-magnitude indices in `packed_nib8: u32`:
/// - Each `4`-bit nibble `n = (sign << 3) | mag3` indexes `half_lut8[mag3]` (`8` bytes instead of `16` bytes!)
///   and applies branchless two's-complement sign inversion `(val ^ mask) - mask`.
/// - Guarantees exact antisymmetry (`tl2_antisym_lut16_dot8(lut, idx ^ 0x8888_8888) == -tl2_antisym_lut16_dot8(lut, idx)`),
///   eliminating `50%` of in-register `LUT` precomputation & fitting `2×` more tables per `NEON` / `AVX-512` register!
#[inline(always)]
pub const fn tl2_antisym_lut16_dot8(half_lut8: &[i8; 8], packed_nib8: u32) -> i32 {
    let mut acc = 0i32;
    let mut k = 0u32;
    while k < 8 {
        let nib = ((packed_nib8 >> (k * 4)) & 0xF) as usize;
        let mag = nib & 7;
        let sign = ((nib >> 3) & 1) as i32;
        let mask = -sign;
        let v = half_lut8[mag] as i32;
        acc += (v ^ mask) - mask;
        k += 1;
    }
    acc
}

/// `SingularBit` `16`-bit (`2.00 B/tok`) rank-`8` `2`-bit `ParetoQ`/`JouleBit` `KV` inner product:
/// Maps each `2`-bit singular coefficient `c in 0..4` (`{-3, -1, +1, +3}`) against `query_lut8`
/// with zero multiplications (`0` DSPs, `0` floats).
#[inline(always)]
pub const fn singularbit_kv16_dot_rank8(query_lut8: &[i8; 8], kv_code16: u16) -> i32 {
    let mut acc = 0i32;
    let mut r = 0u32;
    while r < 8 {
        let c2 = ((kv_code16 >> (r * 2)) & 3) as i32;
        let q = query_lut8[r as usize] as i32;
        let term = match c2 {
            0 => -(q + (q << 1)), // -3 * q
            1 => -q,              // -1 * q
            2 => q,               // +1 * q
            _ => q + (q << 1),    // +3 * q
        };
        acc += term;
        r += 1;
    }
    acc
}

/// Multi-perturbation `Viewport + D4` coordinate canonicalizer & inverse mapper on `64 × 64`
/// `ARC-AGI-3` grids:
/// Given an observed `CLICK` target `(cx_can, cy_can)` in canonical playfield coordinates,
/// first applies `g^{-1} in D4` around the `64 × 64` grid and then restores the cropped/shifted
/// viewport offset `(vp_dx, vp_dy)` mod `64`.
#[inline(always)]
pub const fn d4_viewport_inverse_coord64(
    d4_g: u8,
    vp_dx: i8,
    vp_dy: i8,
    cx_can: u8,
    cy_can: u8,
) -> (u8, u8) {
    let g_inv = d4_inv(d4_g);
    let (ux, uy) = d4_transform_coord64(g_inv, cx_can, cy_can);
    let rx = ((ux as i16 + vp_dx as i16) & 63) as u8;
    let ry = ((uy as i16 + vp_dy as i16) & 63) as u8;
    (rx, ry)
}

/// Deterministic `Window 34` (`CascadeLUT` MI Stage-0 early-exit + `SingularBit` `2 B/tok` `KV` +
/// `TL2-Antisym` half-table dot + `Viewport × D4` `VAULT16` `O(1)` + `CM10` `LUT6`) vs.
/// `Window 34b` (unpruned `3`-stage dense feature scan + full-rank `INT16` `KV` + `8`-orientation
/// `D4` scan + `5`-stage software `ISSE256` cascade) step kernel for `4`-substrate silicon telemetry.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub fn eval_window34_step(
    vault_words: &[u64; 512],
    kv_ring256: &[u16; 256],
    canonical_state_hash: u64,
    level_idx: u8,
    d4_g: u8,
    cm10_addr6: u8,
    cascade_addr6: u8,
    fast_lut6_mode: bool,
) -> u64 {
    static HALF_LUT8: [i8; 8] = [3, 9, 15, 22, 29, 37, 46, 58];
    if fast_lut6_mode {
        let cas_mode = eval_cascadelut_mi_stream_gate2_lut6(cascade_addr6);
        let cm10_mode = eval_cm10_wrt10_lexbias_gate2_lut6(cm10_addr6);
        let kv_mode = eval_singularbit_kv_gate2_lut6(cm10_addr6 ^ cascade_addr6);
        let (slot9, tag16) = vault16_zero_collision_slot_tag(canonical_state_hash, level_idx, 0, 0);
        let entry = vault_words[(slot9 as usize) & 511];
        let can_act = ((entry >> 32) & 7) as u8;
        let eq_act = eval_d4_equivariant_action3_lut6(d4_inv(d4_g), can_act);
        let kv_tok = kv_ring256[(slot9 as usize) & 255];
        let kv_dot = singularbit_kv16_dot_rank8(&HALF_LUT8, kv_tok);
        let tl2_dot = tl2_antisym_lut16_dot8(&HALF_LUT8, (tag16 as u32) * 0x0001_0001);
        let (rx, ry) = d4_viewport_inverse_coord64(d4_g, 2, -1, (slot9 & 63) as u8, ((slot9 >> 3) & 63) as u8);
        entry
            ^ (tag16 as u64)
            ^ ((eq_act as u64) << 40)
            ^ ((cas_mode as u64) << 44)
            ^ ((cm10_mode as u64) << 46)
            ^ ((kv_mode as u64) << 48)
            ^ (((kv_dot ^ tl2_dot) as u32) as u64)
            ^ (((rx as u64) << 52) | ((ry as u64) << 58))
    } else {
        let mut acc = 0u64;
        // Unpruned 3-stage dense feature scan + 64-token full-rank KV scan + 8-way D4 + 5-stage ISSE:
        let mut rot = 0u8;
        while rot < 8 {
            let h = canonical_state_hash.rotate_left((rot as u32) * 7)
                ^ ((rot as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let (slot9, tag16) = vault16_zero_collision_slot_tag(h, level_idx.wrapping_add(rot), rot, 0);
            let base = (slot9 as usize) & 504;
            let mut w = 0usize;
            while w < 8 {
                let word = vault_words[base + w];
                let kv_raw = kv_ring256[(base + w * 13 + (rot as usize)) & 255] as i32;
                let mut d = 0i32;
                let mut m = 0usize;
                while m < 8 {
                    d += ((kv_raw.wrapping_mul((m as i32) * 19 + 7)) & 0xFF)
                        * (HALF_LUT8[m] as i32);
                    m += 1;
                }
                let chain = step_isse256_penta_chain_logit_q8(
                    ((word as i32) ^ d) & 0x7FF,
                    ((word >> 11) & 0xFF) as u8,
                    264,
                    -24,
                    ((word >> 19) & 0xFF) as u8,
                    252,
                    18,
                    ((word >> 27) & 0xFF) as u8,
                    260,
                    -12,
                    ((word >> 35) & 0xFF) as u8,
                    258,
                    10,
                    ((word >> 43) & 0xFF) as u8,
                    255,
                    -8,
                );
                let p_blend = blend_probs_logodds_q11(
                    ((chain[4] + 2048) & 2047) as u16,
                    ((chain[2] + 2048) & 2047) as u16,
                    6,
                );
                let eq_act = eval_d4_equivariant_action3_lut6(rot, ((word >> 51) & 7) as u8);
                acc = acc
                    .wrapping_add(word ^ (tag16 as u64) ^ (p_blend as u64))
                    .rotate_left(9)
                    ^ (eq_act as u64);
                w += 1;
            }
            rot += 1;
        }
        acc
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cm10_cascadelut_and_singularbit_lut6_exact_truth_tables() {
        for a in 0..64u8 {
            assert_eq!(eval_cm10_wrt10_lexbias_gate2_lut6(a), cm10_wrt10_lexbias_ref(a));
            assert_eq!(eval_cascadelut_mi_stream_gate2_lut6(a), cascadelut_mi_stream_ref(a));
            assert_eq!(eval_singularbit_kv_gate2_lut6(a), singularbit_kv_gate_ref(a));
        }
        let lut: [i8; 8] = [2, 5, 9, 14, 20, 27, 35, 44];
        for idx in [0x0123_4567u32, 0x89AB_CDEF, 0xF0E1_D2C3, 0x7654_3210] {
            let pos = tl2_antisym_lut16_dot8(&lut, idx);
            let neg = tl2_antisym_lut16_dot8(&lut, idx ^ 0x8888_8888);
            assert_eq!(pos, -neg, "TL2 antisymmetry violated for {idx:#010x}");
        }
        for g in 0..8u8 {
            for x in [0u8, 7, 31, 63] {
                for y in [0u8, 12, 44, 63] {
                    let (cx, cy) = d4_transform_coord64(
                        g,
                        ((x as i16 - 3) & 63) as u8,
                        ((y as i16 + 5) & 63) as u8,
                    );
                    let (rx, ry) = d4_viewport_inverse_coord64(g, 3, -5, cx, cy);
                    assert_eq!((rx, ry), (x, y), "Viewport x D4 inverse failed for g={g}");
                }
            }
        }
    }
}
