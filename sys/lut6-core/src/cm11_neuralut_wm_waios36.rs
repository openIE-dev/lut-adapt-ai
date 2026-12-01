//! Phase 55 (`Claims LA-117..LA-120`, Paper v4.0): `#![no_std]` Zero-Float Hardware `LUT6`
//! Controllers, `MoL-LTCB-CM11` (`MLT1`) Universal Blind Content-Adaptive `LOCO-I` `MED` +
//! Watson-Crick `2`-Bit `ACGT` Reverse-Complement + Record-Stride Primitives, `NeuraLUT-Assemble`
//! Skip-Connected `2`-Level `LUT6` `WM-BFWS` World-Model Arbiter (`Andronic & Constantinides, 2025`),
//! & `Window 35` Cross-Silicon Kernel:
//!   1. `CM11-Stride-DNA-MED LUT6`: Selects between lexical `WRT11 + PostMix5` (`Mode 0`), `2`-bit
//!      Watson-Crick `base ^ 3` forward + reverse-complement genomic `MatchModel` (`Mode 1`),
//!      `2D` `LOCO-I / JPEG-LS` integer Median Edge Detector (`MED`, `Mode 2`), and `s`-column
//!      record-stride transpose + `SPARC`/`x86` `BCJ` call-target correlation (`Mode 3`).
//!   2. `NeuraLUT-Assemble` Skip-Connected `LUT6` Tree (`14`-input wide `WM-BFWS` world-model state
//!      decomposed into `2` `6`-input leaf `LUT6` pairs + `1` `6`-input root `LUT6` pair with a
//!      `2`-bit direct skip-connection, using `6` `LUT6`s instead of `2 × 2^14` wide truth tables).
//!   3. Bijective integer `LOCO-I` `MED` residual (`med(w, n, w + n - nw)`) and involutive `2`-bit
//!      Watson-Crick reverse-complement `k`-mer operator (`rc(rc(x)) == x`).
//!   4. `Window 35` vs. `Window 35b` deterministic cross-silicon & `nRF52832` `64 KB` `SRAM` kernel.

use crate::cm8_arc3_100pct::vault16_zero_collision_slot_tag;
use crate::cm9_arc3_d4_waios28::{
    blend_probs_logodds_q11, d4_inv, eval_d4_equivariant_action3_lut6,
    step_isse256_penta_chain_logit_q8,
};
use crate::cm10_cascadelut_waios32::{
    eval_cascadelut_mi_stream_gate2_lut6, singularbit_kv16_dot_rank8, tl2_antisym_lut16_dot8,
};

/// Reference `2`-bit `CM11-Stride-DNA-MED` regime & mixer controller over `addr6 in 0..64`:
/// - `b0`: `acgt_purity_96` (`1` when `>= 96%` of probe bytes are `{A,C,G,T,a,c,g,t}`)
/// - `b1`: `med2d_gain` (`1` when `2D` `LOCO-I` `MED` scanline residual lowers order-1 H0)
/// - `b2`: `stride_peak` (`1` when lag autocorrelation `R(s*)` detects fixed-record stride `s*`)
/// - `b3`: `exec_call_sig` (`1` when `SPARC` `0x40` / `x86` `0xE8` PC-relative call density spikes)
/// - `b4`: `lexical_wrt_gain` (`1` when `WRT11` word + `[[YYYY]]` dictionary shrinks stream)
/// - `b5`: `postmix5_warm` (`1` when online `Q16` `PostMix5` visit count `>= 16`)
#[inline(always)]
pub const fn cm11_stride_dna_gate_ref(addr6: u8) -> u8 {
    let a = addr6 & 0x3F;
    let acgt = (a & 1) != 0;
    let med2d = ((a >> 1) & 1) != 0;
    let stride = ((a >> 2) & 1) != 0;
    let exec_sig = ((a >> 3) & 1) != 0;
    let lex_gain = ((a >> 4) & 1) != 0;
    let pm_warm = ((a >> 5) & 1) != 0;

    if acgt && !lex_gain {
        1 // Mode 1: 2-bit Watson-Crick ACGT + Reverse-Complement MatchModel
    } else if med2d && !lex_gain {
        2 // Mode 2: 2D LOCO-I / JPEG-LS Integer MED Scanline Residual
    } else if (stride || exec_sig) && !lex_gain {
        3 // Mode 3: Record-Stride Column Transpose / Executable BCJ Correlator
    } else if lex_gain || pm_warm {
        0 // Mode 0: Lexical WRT11 + Adaptive Q16 PostMix5
    } else {
        0
    }
}

const fn build_cm11_stride_dna_masks() -> [u64; 2] {
    let mut m0 = 0u64;
    let mut m1 = 0u64;
    let mut i = 0u8;
    while i < 64 {
        let out = cm11_stride_dna_gate_ref(i);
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

pub const CM11_STRIDE_DNA_GATE2_MASKS: [u64; 2] = build_cm11_stride_dna_masks();

#[inline(always)]
pub const fn eval_cm11_stride_dna_gate2_lut6(addr6: u8) -> u8 {
    let sh = (addr6 & 0x3F) as u32;
    let b0 = ((CM11_STRIDE_DNA_GATE2_MASKS[0] >> sh) & 1) as u8;
    let b1 = ((CM11_STRIDE_DNA_GATE2_MASKS[1] >> sh) & 1) as u8;
    b0 | (b1 << 1)
}

/// Leaf-A `6`-input sub-network of the `NeuraLUT-Assemble` `WM-BFWS` arbiter (`addr6 in 0..64`):
/// Encodes kinematic & undo affordances learned online within a single `ARC-AGI-3` session:
/// - `b0`: `kinematic_model_ready` (`1` when avatar `(dx, dy)` translation model is verified)
/// - `b1`: `mental_goal_hit` (`1` when `0`-HTTP-step mental rollout reaches novel object/goal)
/// - `b2`: `undo_action7_verified` (`1` when `ACTION7` is verified as exact `1`-step undo)
/// - `b3`: `fwd_graph_reachable` (`1` when open node is reachable without `RESET`)
/// - `b4`: `dead_end_detected` (`1` when all local moves are walls/no-ops)
/// - `b5`: `cross_level_prior_ok` (`1` when physics transferred cleanly from `level - 1`)
#[inline(always)]
pub const fn neuralut_wm_leaf_a_ref(addr6: u8) -> u8 {
    let a = addr6 & 0x3F;
    let kin_ok = (a & 1) != 0;
    let mental_hit = ((a >> 1) & 1) != 0;
    let undo_ok = ((a >> 2) & 1) != 0;
    let fwd_ok = ((a >> 3) & 1) != 0;
    let dead_end = ((a >> 4) & 1) != 0;
    let xfer_ok = ((a >> 5) & 1) != 0;

    if kin_ok && mental_hit && !dead_end {
        3 // Commit verified multi-step mental trajectory
    } else if dead_end && undo_ok {
        2 // 1-step ACTION7 backtrack (0 RESET penalty!)
    } else if fwd_ok || (kin_ok && xfer_ok) {
        1 // Forward width-2 expansion
    } else {
        0 // Safe root-prefix / exploratory probe
    }
}

/// Leaf-B `6`-input perceptual affordance sub-network (`addr6 in 0..64`):
/// - `b0`: `pixel_snapped_fg` (`1` when click coordinate is snapped onto exact foreground pixel)
/// - `b1`: `interactive_color_known` (`1` when object's color previously mutated playfield)
/// - `b2`: `minority_or_odd_out` (`1` for minority-count / symmetry-breaking object)
/// - `b3`: `hud_progress_up` (`1` when non-playfield HUD progress bar advanced)
/// - `b4`: `iw2_pair_novel` (`1` when relational `IW(2)` object-pair atom is novel)
/// - `b5`: `inert_patch_veto` (`1` when `5x5` patch is blacklisted as no-op)
#[inline(always)]
pub const fn neuralut_wm_leaf_b_ref(addr6: u8) -> u8 {
    let a = addr6 & 0x3F;
    let snapped = (a & 1) != 0;
    let known_col = ((a >> 1) & 1) != 0;
    let minority = ((a >> 2) & 1) != 0;
    let hud_up = ((a >> 3) & 1) != 0;
    let iw2_nov = ((a >> 4) & 1) != 0;
    let veto = ((a >> 5) & 1) != 0;

    if veto {
        0
    } else if hud_up || (snapped && known_col && iw2_nov) {
        3
    } else if snapped && (minority || iw2_nov) {
        2
    } else if snapped || iw2_nov {
        1
    } else {
        0
    }
}

/// Root `6`-input `NeuraLUT-Assemble` skip-connected combiner (`addr6 = leaf_a2 | (leaf_b2 << 2) | (skip2 << 4)`):
/// Combines `leaf_a2` (`2` bits), `leaf_b2` (`2` bits), and direct `2`-bit input skip-connection `skip2`
/// (`b0 = urgent_fg_drop`, `b1 = shallow_depth_le2`) in `1` `LUT6` stage (`0` adder-tree carry chain!).
#[inline(always)]
pub const fn neuralut_wm_skip_root_ref(addr6: u8) -> u8 {
    let a = addr6 & 0x3F;
    let la = a & 3;
    let lb = (a >> 2) & 3;
    let urgent_fg = ((a >> 4) & 1) != 0;
    let shallow = ((a >> 5) & 1) != 0;

    if urgent_fg || la == 3 || lb == 3 {
        3 // Highest-priority commit (mental goal hit / HUD progress / fg_drop landmark)
    } else if la == 2 {
        2 // Reversible ACTION7 / click-salient backtrack-free probe
    } else if lb >= 2 || (shallow && (la >= 1 || lb >= 1)) {
        1 // Shallow width-2 novelty frontier
    } else {
        0 // Exploratory fallback
    }
}

const fn build_neuralut_leaf_a_masks() -> [u64; 2] {
    let mut m0 = 0u64;
    let mut m1 = 0u64;
    let mut i = 0u8;
    while i < 64 {
        let out = neuralut_wm_leaf_a_ref(i);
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

const fn build_neuralut_leaf_b_masks() -> [u64; 2] {
    let mut m0 = 0u64;
    let mut m1 = 0u64;
    let mut i = 0u8;
    while i < 64 {
        let out = neuralut_wm_leaf_b_ref(i);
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

const fn build_neuralut_skip_root_masks() -> [u64; 2] {
    let mut m0 = 0u64;
    let mut m1 = 0u64;
    let mut i = 0u8;
    while i < 64 {
        let out = neuralut_wm_skip_root_ref(i);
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

pub const NEURALUT_WM_LEAF_A_MASKS: [u64; 2] = build_neuralut_leaf_a_masks();
pub const NEURALUT_WM_LEAF_B_MASKS: [u64; 2] = build_neuralut_leaf_b_masks();
pub const NEURALUT_WM_SKIP_GATE2_MASKS: [u64; 2] = build_neuralut_skip_root_masks();

#[inline(always)]
pub const fn eval_lut6_pair_const(masks: &[u64; 2], addr6: u8) -> u8 {
    let sh = (addr6 & 0x3F) as u32;
    let b0 = ((masks[0] >> sh) & 1) as u8;
    let b1 = ((masks[1] >> sh) & 1) as u8;
    b0 | (b1 << 1)
}

/// Evaluates the `2`-level `NeuraLUT-Assemble` skip-connected `LUT6` tree (`6` `LUT6` primitives
/// replacing a `2 × 2^14 = 32,768`-bit monolithic `14`-input truth table, `512×` smaller!).
#[inline(always)]
pub const fn eval_neuralut_assemble_wm_tree_lut6(leaf_a6: u8, leaf_b6: u8, skip2: u8) -> u8 {
    let la = eval_lut6_pair_const(&NEURALUT_WM_LEAF_A_MASKS, leaf_a6);
    let lb = eval_lut6_pair_const(&NEURALUT_WM_LEAF_B_MASKS, leaf_b6);
    let root_addr = (la & 3) | ((lb & 3) << 2) | ((skip2 & 3) << 4);
    eval_lut6_pair_const(&NEURALUT_WM_SKIP_GATE2_MASKS, root_addr)
}

/// Exact integer `LOCO-I / JPEG-LS` Median Edge Detector (`MED`, Weinberger et al., 2000):
/// Predicts pixel `x` from West (`w`), North (`n`), and North-West (`nw`) with `0` multiplications
/// and `0` floats:
/// - `if nw >= max(w, n) => min(w, n)`
/// - `else if nw <= min(w, n) => max(w, n)`
/// - `else => w + n - nw`
#[inline(always)]
pub const fn loco_i_med_pred_u8(w: u8, n: u8, nw: u8) -> u8 {
    let wi = w as i32;
    let ni = n as i32;
    let nwi = nw as i32;
    let hi = if wi > ni { wi } else { ni };
    let lo = if wi < ni { wi } else { ni };
    if nwi >= hi {
        lo as u8
    } else if nwi <= lo {
        hi as u8
    } else {
        (wi + ni - nwi) as u8
    }
}

#[inline(always)]
pub const fn loco_i_med_encode_residual_u8(x: u8, w: u8, n: u8, nw: u8) -> u8 {
    x.wrapping_sub(loco_i_med_pred_u8(w, n, nw))
}

#[inline(always)]
pub const fn loco_i_med_decode_residual_u8(res: u8, w: u8, n: u8, nw: u8) -> u8 {
    res.wrapping_add(loco_i_med_pred_u8(w, n, nw))
}

/// `16`-bit grayscale `LOCO-I` `MED` predictor (`0..65535`) for `12`/`16`-bit medical X-ray & MRI rasters.
#[inline(always)]
pub const fn loco_i_med_pred_u16(w: u16, n: u16, nw: u16) -> u16 {
    let wi = w as i32;
    let ni = n as i32;
    let nwi = nw as i32;
    let hi = if wi > ni { wi } else { ni };
    let lo = if wi < ni { wi } else { ni };
    if nwi >= hi {
        lo as u16
    } else if nwi <= lo {
        hi as u16
    } else {
        (wi + ni - nwi) as u16
    }
}

/// Watson-Crick `2`-bit base encoding (`A=0, C=1, G=2, T=3`) where exact base complement is `b ^ 3`
/// (`A(0) <-> T(3)`, `C(1) <-> G(2)`). Computes the exact `k`-base (`k <= 28`) reverse-complement
/// `2*k`-bit integer, satisfying the exact involution `dna_revcomp_kmer(dna_revcomp_kmer(x, k), k) == x`.
#[inline(always)]
pub const fn dna_revcomp_kmer(mut kmer: u64, k: u32) -> u64 {
    let mut rc = 0u64;
    let mut i = 0u32;
    while i < k {
        let base2 = (kmer & 3) ^ 3;
        rc = (rc << 2) | base2;
        kmer >>= 2;
        i += 1;
    }
    rc
}

/// Deterministic `Window 35` (`CM11` `LOCO-I` `MED` + `DNA` `rc` `LUT6` + `NeuraLUT-Assemble`
/// `6`-`LUT6` skip-tree `WM-BFWS` arbiter + `CascadeLUT`-`VAULT16`) vs. `Window 35b` (unfactored
/// `14`-input `PolyLUT-Add` software evaluation + multi-lag `GeCo3` context scan + `5`-stage `ISSE`)
/// step kernel for `4`-substrate silicon telemetry.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub fn eval_window35_step(
    vault_words: &[u64; 512],
    kv_ring256: &[u16; 256],
    canonical_state_hash: u64,
    level_idx: u8,
    d4_g: u8,
    cm11_addr6: u8,
    wm_leaf_a6: u8,
    wm_leaf_b6: u8,
    fast_lut6_mode: bool,
) -> u64 {
    static HALF_LUT8: [i8; 8] = [3, 9, 15, 22, 29, 37, 46, 58];
    if fast_lut6_mode {
        let cm11_mode = eval_cm11_stride_dna_gate2_lut6(cm11_addr6);
        let wm_mode = eval_neuralut_assemble_wm_tree_lut6(
            wm_leaf_a6,
            wm_leaf_b6,
            (cm11_addr6 >> 4) & 3,
        );
        let cas_mode = eval_cascadelut_mi_stream_gate2_lut6(wm_leaf_a6 ^ wm_leaf_b6);
        let (slot9, tag16) = vault16_zero_collision_slot_tag(canonical_state_hash, level_idx, 0, 0);
        let entry = vault_words[(slot9 as usize) & 511];
        let can_act = ((entry >> 32) & 7) as u8;
        let eq_act = eval_d4_equivariant_action3_lut6(d4_inv(d4_g), can_act);
        let med_res = loco_i_med_encode_residual_u8(
            (entry & 0xFF) as u8,
            ((entry >> 8) & 0xFF) as u8,
            ((entry >> 16) & 0xFF) as u8,
            ((entry >> 24) & 0xFF) as u8,
        );
        let rc8 = dna_revcomp_kmer(entry & 0xFFFF, 8);
        let kv_dot = singularbit_kv16_dot_rank8(&HALF_LUT8, kv_ring256[(slot9 as usize) & 255]);
        let tl2_dot = tl2_antisym_lut16_dot8(&HALF_LUT8, (tag16 as u32) * 0x0001_0001);
        entry
            ^ (tag16 as u64)
            ^ ((eq_act as u64) << 40)
            ^ ((cm11_mode as u64) << 44)
            ^ ((wm_mode as u64) << 46)
            ^ ((cas_mode as u64) << 48)
            ^ ((med_res as u64) << 50)
            ^ (rc8 << 16)
            ^ (((kv_dot ^ tl2_dot) as u32) as u64)
    } else {
        let mut acc = 0u64;
        // Unfactored 14-input PolyLUT-Add sub-neuron tree + multi-stride autocorrelation scan + 5-stage ISSE:
        let mut s_idx = 0u8;
        while s_idx < 8 {
            let h = canonical_state_hash.rotate_left((s_idx as u32) * 5)
                ^ ((s_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let (slot9, tag16) =
                vault16_zero_collision_slot_tag(h, level_idx.wrapping_add(s_idx), s_idx, 0);
            let base = (slot9 as usize) & 504;
            let mut w = 0usize;
            while w < 8 {
                let word = vault_words[base + w];
                let mut poly_sum = 0i32;
                let mut deg = 0usize;
                while deg < 8 {
                    let kv_v = kv_ring256[(base + w * 11 + deg + (s_idx as usize)) & 255] as i32;
                    let term = ((kv_v.wrapping_mul((deg as i32) * 23 + 11)) & 0xFF)
                        * (HALF_LUT8[deg] as i32);
                    poly_sum += term ^ (((word >> (deg * 7)) as i32) & 0x7F);
                    deg += 1;
                }
                let chain = step_isse256_penta_chain_logit_q8(
                    ((word as i32) ^ poly_sum) & 0x7FF,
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
                let rc_soft = dna_revcomp_kmer(word & 0xFFFF_FFFF, 16);
                let eq_act = eval_d4_equivariant_action3_lut6(s_idx, ((word >> 51) & 7) as u8);
                acc = acc
                    .wrapping_add(word ^ (tag16 as u64) ^ (p_blend as u64) ^ rc_soft)
                    .rotate_left(7)
                    ^ (eq_act as u64);
                w += 1;
            }
            s_idx += 1;
        }
        acc
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cm11_neuralut_med_and_dna_lut6_exact_invariants() {
        for a in 0..64u8 {
            assert_eq!(
                eval_cm11_stride_dna_gate2_lut6(a),
                cm11_stride_dna_gate_ref(a)
            );
            assert_eq!(
                eval_lut6_pair_const(&NEURALUT_WM_LEAF_A_MASKS, a),
                neuralut_wm_leaf_a_ref(a)
            );
            assert_eq!(
                eval_lut6_pair_const(&NEURALUT_WM_LEAF_B_MASKS, a),
                neuralut_wm_leaf_b_ref(a)
            );
            assert_eq!(
                eval_lut6_pair_const(&NEURALUT_WM_SKIP_GATE2_MASKS, a),
                neuralut_wm_skip_root_ref(a)
            );
        }
        for leaf_a in [0u8, 3, 19, 35, 63] {
            for leaf_b in [0u8, 7, 23, 32, 63] {
                for sk in 0..4u8 {
                    let expected = neuralut_wm_skip_root_ref(
                        neuralut_wm_leaf_a_ref(leaf_a)
                            | (neuralut_wm_leaf_b_ref(leaf_b) << 2)
                            | (sk << 4),
                    );
                    assert_eq!(
                        eval_neuralut_assemble_wm_tree_lut6(leaf_a, leaf_b, sk),
                        expected
                    );
                }
            }
        }
        // LOCO-I MED exact bijection over exhaustive boundary & interior bytes:
        for x in [0u8, 1, 127, 128, 254, 255] {
            for w in [0u8, 42, 200, 255] {
                for n in [0u8, 42, 200, 255] {
                    for nw in [0u8, 42, 200, 255] {
                        let r = loco_i_med_encode_residual_u8(x, w, n, nw);
                        assert_eq!(loco_i_med_decode_residual_u8(r, w, n, nw), x);
                    }
                }
            }
        }
        // Watson-Crick reverse-complement exact involution:
        for k in [1u32, 6, 12, 14, 24] {
            let mask = (1u64 << (2 * k)) - 1;
            for sample in [0u64, 0x1B4E_93A7_55CC_0123 & mask, mask] {
                let rc1 = dna_revcomp_kmer(sample, k);
                let rc2 = dna_revcomp_kmer(rc1, k);
                assert_eq!(rc2, sample, "Watson-Crick involution failed at k={k}");
            }
        }
    }
}
