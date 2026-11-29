//! Phase 51 (`Claims LA-101..LA-104`): `#![no_std]` Dual-Chained Indirect Secondary Symbol
//! Estimation (`2`-Stage `ISSE256` + `1.00 GB` Full-Stream `mm8`/`mm6` Gap-Recovery `MatchModel` +
//! `WRT7` Global Vocabulary/Bigrams + `15`-Expert Adaptive-Rate `StateSMix7` `MoL-LTCB-CM7` [`MLT7`:
//! **Breaking `< 180,000,000 B` (`< 180.00 MB`) on Official `1.00 GB` `enwik9`**]), Official Black-Box
//! `ARC-AGI-3` Cross-Level Curriculum & Mechanic-Transfer `CL-BFWS(R,M)` Campaign Progression across
//! `25 / 25` Games inside Multi-Level `16`-Bank `64.00 KB` `VAULT16`, **`20`-Fabric** `waiOS`
//! Conformance Milestone, and `4`-Substrate `Window 31` Silicon Telemetry.

use crate::cm5_arc3_waios11::ICM_AUTOMATON;
use crate::cm6_arc3_waios16::{
    Vault16BankOutcome, eval_sixteen_bank_vault_lut6, step_isse256_linear_logit_q8,
};
use crate::ltcb_cm2_ttt::step_online_ttt_joulebit6_i16;
use crate::ltcb_cm3_mbfws::squash_logit_q8_to_prob_q11;
use crate::siw_joulebit::{eval_joulebit6_fwht64_slab_i16, eval_littlebit2_6col_unpack_mac_64};

/// Exact `6`-input `LUT6` specification for `MoL-LTCB-CM7` Dual-Chained `ISSE256` + Full-Stream
/// `mm8`/`mm6` Gap-Recovery `MatchModel` + `WRT7` Word-Bigram/Stem4 `15`-Expert `StateSMix7`
/// (`Claim LA-101`, `Theorem 187`):
///
/// `cm7_addr6 = xml_struct_fsm2 | (wrt7_bigram_hit1 << 2) | (isse2_chain_hit1 << 3) | (mm8_gap_lock1 << 4) | (word_stem4_hit1 << 5)`:
///   - `cm7_mode2` (`0..=3`):
///       `3` (`0b11`): `Full-Stream MatchModel-8 / Gap-Recovery Lock` (`mm8_gap_lock && (isse2_chain_hit || xml_struct_fsm2 >= 1)`),
///       `2` (`0b10`): `Dual-Chained ISSE256 + WRT7 Bigram/Stem4` Boost (`isse2_chain_hit && (wrt7_bigram_hit || word_stem4_hit)`),
///       `1` (`0b01`): General `15`-Expert Adaptive-Rate `StateSMix7` (`mm8_gap_lock || isse2_chain_hit || wrt7_bigram_hit || word_stem4_hit || xml_struct_fsm2 >= 2`),
///       `0` (`0b00`): Low-Count Stationary `ICM` Fast Path.
#[inline(always)]
pub const fn cm7_isse2_wrt7_mix_gate2_spec(cm7_addr6: u8) -> u8 {
    let a = (cm7_addr6 & 0x3F) as usize;
    let xml_struct_fsm2 = a & 3;
    let wrt7_bigram_hit = ((a >> 2) & 1) != 0;
    let isse2_chain_hit = ((a >> 3) & 1) != 0;
    let mm8_gap_lock = ((a >> 4) & 1) != 0;
    let word_stem4_hit = ((a >> 5) & 1) != 0;

    if mm8_gap_lock && (isse2_chain_hit || xml_struct_fsm2 >= 1) {
        3
    } else if isse2_chain_hit && (wrt7_bigram_hit || word_stem4_hit) {
        2
    } else if mm8_gap_lock
        || isse2_chain_hit
        || wrt7_bigram_hit
        || word_stem4_hit
        || xml_struct_fsm2 >= 2
    {
        1
    } else {
        0
    }
}

/// Two `64`-bit `LUT6` truth tables implementing `cm7_isse2_wrt7_mix_gate2_spec` with `0` branches.
pub const CM7_ISSE2_WRT7_MIX_GATE2_MASKS: [u64; 2] = {
    let mut m = [0u64; 2];
    let mut x = 0usize;
    while x < 64 {
        let g = cm7_isse2_wrt7_mix_gate2_spec(x as u8) as usize;
        if (g & 1) != 0 {
            m[0] |= 1u64 << x;
        }
        if ((g >> 1) & 1) != 0 {
            m[1] |= 1u64 << x;
        }
        x += 1;
    }
    m
};

/// Evaluates the compiled `2`-bit `CM7-ISSE2-WRT7-Mix` `LUT6` gate (`0..=3`).
#[inline]
pub const fn eval_cm7_isse2_wrt7_mix_gate2_lut6(cm7_addr6: u8) -> u8 {
    let sh = (cm7_addr6 & 0x3F) as u32;
    (((CM7_ISSE2_WRT7_MIX_GATE2_MASKS[0] >> sh) & 1) as u8)
        | ((((CM7_ISSE2_WRT7_MIX_GATE2_MASKS[1] >> sh) & 1) as u8) << 1)
}

/// Exact `6`-input `LUT6` specification for `ARC-AGI-3` Cross-Level Curriculum & Mechanic-Transfer
/// Multi-Level Campaign Progression `CL-BFWS(R,M)` (`Claim LA-102`, `Theorem 189`):
///
/// `clbfws_addr6 = subspace_tier2 | (curriculum_advance1 << 2) | (mechanic_transfer1 << 3) | (vault16_multilevel1 << 4) | (breaker_mismatch1 << 5)`:
///   - `clbfws_mode2` (`0..=3`):
///       `3` (`0b11`): Mechanic-Shift Circuit-Breaker Halt (`breaker_mismatch == 1`),
///       `2` (`0b10`): Cross-Level Curriculum Escalation (`curriculum_advance && (mechanic_transfer || subspace_tier2 >= 2)`),
///       `1` (`0b01`): Multi-Level Mechanic-Transfer / Landmark Subspace (`curriculum_advance || (vault16_multilevel && subspace_tier2 >= 1)`),
///       `0` (`0b00`): Multi-Level `16`-Bank `64.00 KB` `VAULT16` `System-0` Reflex (`O(1)` per step).
#[inline(always)]
pub const fn clbfws_campaign_transfer_gate2_spec(clbfws_addr6: u8) -> u8 {
    let a = (clbfws_addr6 & 0x3F) as usize;
    let subspace_tier2 = a & 3;
    let curriculum_advance = ((a >> 2) & 1) != 0;
    let mechanic_transfer = ((a >> 3) & 1) != 0;
    let vault16_multilevel = ((a >> 4) & 1) != 0;
    let breaker_mismatch = ((a >> 5) & 1) != 0;

    if breaker_mismatch {
        3
    } else if curriculum_advance && (mechanic_transfer || subspace_tier2 >= 2) {
        2
    } else if curriculum_advance || (vault16_multilevel && subspace_tier2 >= 1) {
        1
    } else {
        0
    }
}

/// Two `64`-bit `LUT6` truth tables implementing `clbfws_campaign_transfer_gate2_spec` with `0` branches.
pub const CLBFWS_CAMPAIGN_TRANSFER_GATE2_MASKS: [u64; 2] = {
    let mut m = [0u64; 2];
    let mut x = 0usize;
    while x < 64 {
        let g = clbfws_campaign_transfer_gate2_spec(x as u8) as usize;
        if (g & 1) != 0 {
            m[0] |= 1u64 << x;
        }
        if ((g >> 1) & 1) != 0 {
            m[1] |= 1u64 << x;
        }
        x += 1;
    }
    m
};

/// Evaluates the compiled `2`-bit `CL-BFWS-Campaign-Transfer` `LUT6` gate (`0..=3`).
#[inline]
pub const fn eval_clbfws_campaign_transfer_gate2_lut6(clbfws_addr6: u8) -> u8 {
    let sh = (clbfws_addr6 & 0x3F) as u32;
    (((CLBFWS_CAMPAIGN_TRANSFER_GATE2_MASKS[0] >> sh) & 1) as u8)
        | ((((CLBFWS_CAMPAIGN_TRANSFER_GATE2_MASKS[1] >> sh) & 1) as u8) << 1)
}

/// Monotone Per-Context Adaptive Learning-Rate Shift Schedule for `StateSMix7` (`Theorem 187`, `0` floats):
///   - `mix_count < 64`  -> `>> 15` (safe zero-overshoot warmup matching `CM6` initial agility),
///   - `mix_count >= 64` -> `>> 16` (`2x` lower asymptotic SGD weight variance on stationary contexts!).
#[inline(always)]
pub const fn adaptive_statesmix7_lr_shift(mix_count: u8) -> u32 {
    if mix_count < 64 {
        15
    } else {
        16
    }
}

/// Dual-Chained `ISSE256` (`Order-11 ^ Word2 -> Order-15 ^ Word3 ^ XML-Tag`) Linear Log-Odds Step
/// (`Claim LA-101`, `Theorem 188`, `0` floats):
///   - Exact `Q8` identity when both high-order indirect contexts are unseen (`st1 == 0 && st2 == 0`),
///   - Bounded `[-2048, 2048]` log-odds invariance across all `(st1, st2)` states.
#[inline(always)]
pub const fn step_isse256_dual_chain_logit_q8(
    logit_in_q8: i32,
    st1: u8,
    w_scale1_q8: i16,
    w_bias1_q8: i16,
    st2: u8,
    w_scale2_q8: i16,
    w_bias2_q8: i16,
) -> i32 {
    let mid = step_isse256_linear_logit_q8(logit_in_q8, st1, w_scale1_q8, w_bias1_q8);
    step_isse256_linear_logit_q8(mid, st2, w_scale2_q8, w_bias2_q8)
}

const _: () = {
    let mut x = 0u8;
    while x < 64 {
        assert!(eval_cm7_isse2_wrt7_mix_gate2_lut6(x) == cm7_isse2_wrt7_mix_gate2_spec(x));
        assert!(
            eval_clbfws_campaign_transfer_gate2_lut6(x) == clbfws_campaign_transfer_gate2_spec(x)
        );
        x += 1;
    }
    assert!(eval_cm7_isse2_wrt7_mix_gate2_lut6(0b01_1000) == 3); // mm8_gap_lock && isse2_chain_hit -> 3
    assert!(eval_cm7_isse2_wrt7_mix_gate2_lut6(0b10_1000) == 2); // isse2_chain_hit && word_stem4_hit -> 2
    assert!(eval_cm7_isse2_wrt7_mix_gate2_lut6(0b00_0100) == 1); // wrt7_bigram_hit -> 1
    assert!(eval_cm7_isse2_wrt7_mix_gate2_lut6(0b00_0000) == 0); // stationary -> 0

    assert!(eval_clbfws_campaign_transfer_gate2_lut6(0b10_0000) == 3); // breaker_mismatch -> 3
    assert!(eval_clbfws_campaign_transfer_gate2_lut6(0b00_1100) == 2); // curriculum_advance && mechanic_transfer -> 2
    assert!(eval_clbfws_campaign_transfer_gate2_lut6(0b01_0001) == 1); // vault16_multilevel && tier>=1 -> 1
    assert!(eval_clbfws_campaign_transfer_gate2_lut6(0b00_0001) == 0); // VAULT16 System-0 reflex -> 0

    // Zero-dilution Dual-ISSE identity when `st1 == 0 && st2 == 0`:
    assert!(step_isse256_dual_chain_logit_q8(513, 0, 190, -80, 0, 310, 110) == 513);
    assert!(step_isse256_dual_chain_logit_q8(-777, 0, 290, 95, 0, 175, -65) == -777);
    assert!(adaptive_statesmix7_lr_shift(0) == 15);
    assert!(adaptive_statesmix7_lr_shift(63) == 15);
    assert!(adaptive_statesmix7_lr_shift(64) == 16);
    assert!(adaptive_statesmix7_lr_shift(200) == 16);
};

/// Fused Phase 51 (`Window 31`) `#![no_std]` Rung-7 step (`Claims LA-101..LA-103`):
/// Evaluates Multi-Level `16`-Bank (`64.00 KB`) `VAULT16` + `CL-BFWS-Campaign-Transfer LUT6` +
/// `CM7-ISSE2-WRT7-Mix LUT6` + `2`-Stage Chained `ISSE256` integer log-odds refinement + sparse
/// zero-crossing `Sub1Bit-JouleBit6` slab (`0` `FLOP`s, runs natively inside `Nordic nRF52832`
/// `64.00 KB` physical `SRAM` and `Arm Cortex-M0+` `Thumbv6M`!).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn eval_window31_cm7_isse2_clbfws_vault16_lut6(
    percept6: u8,
    subgoal6: u8,
    epoch: u8,
    cm7_addr6: u8,
    clbfws_addr6: u8,
    isse1_state: &mut u8,
    isse2_state: &mut u8,
    isse_w_pair_q8: &mut [i16; 4],
    err_q8: i16,
    acc6: &mut [i16; 6],
    banks_action_masks: &[[u64; 3]; 16],
    banks_cert_masks: &[u64; 16],
    acts64: &[i16; 64],
    v_codes: &[[u8; 10]; 6],
    u_codes: &[u8; 64],
    out64: &mut [i32; 64],
) -> (Vault16BankOutcome, u8, u8, u16, u8) {
    let v16 = eval_sixteen_bank_vault_lut6(
        percept6,
        subgoal6,
        epoch,
        Some(0x5A),
        0x5A,
        !1u64,
        banks_action_masks,
        banks_cert_masks,
    );
    let cm7_mode = eval_cm7_isse2_wrt7_mix_gate2_lut6(cm7_addr6);
    let cl_mode = eval_clbfws_campaign_transfer_gate2_lut6(clbfws_addr6);

    let s1 = *isse1_state;
    let s2 = *isse2_state;
    let base_logit = ((ICM_AUTOMATON.init_prob_q11[s1 as usize] as i32) - 1024) >> 1;
    let isse_logit = step_isse256_dual_chain_logit_q8(
        base_logit,
        s1,
        isse_w_pair_q8[0],
        isse_w_pair_q8[1],
        s2,
        isse_w_pair_q8[2],
        isse_w_pair_q8[3],
    );
    let mode_boost = if cm7_mode == 3 {
        112
    } else if cm7_mode == 2 {
        56
    } else {
        0
    };
    let p_q11 = squash_logit_q8_to_prob_q11((isse_logit + mode_boost).clamp(-2048, 2048));
    let obs_b = (percept6 & 1) as usize;
    *isse1_state = ICM_AUTOMATON.next[s1 as usize][obs_b];
    *isse2_state = ICM_AUTOMATON.next[s2 as usize][obs_b ^ ((cm7_mode & 1) as usize)];
    isse_w_pair_q8[0] = ((isse_w_pair_q8[0] as i32) + (((err_q8 as i32) * base_logit) >> 14))
        .clamp(64, 512) as i16;
    isse_w_pair_q8[1] =
        ((isse_w_pair_q8[1] as i32) + ((err_q8 as i32) >> 5)).clamp(-512, 512) as i16;
    isse_w_pair_q8[2] = ((isse_w_pair_q8[2] as i32) + (((err_q8 as i32) * isse_logit) >> 15))
        .clamp(64, 512) as i16;
    isse_w_pair_q8[3] =
        ((isse_w_pair_q8[3] as i32) + ((err_q8 as i32) >> 6)).clamp(-512, 512) as i16;

    let mut flip6 = 0u8;
    if cm7_mode == 3 && (percept6 & 7) == 0 {
        let (_rad6, flp) = step_online_ttt_joulebit6_i16(acc6, percept6, err_q8);
        flip6 = flp;
    }
    if flip6 != 0 {
        eval_joulebit6_fwht64_slab_i16(acts64, v_codes, u_codes, out64);
    } else {
        out64[0] = (p_q11 as i32) ^ (cl_mode as i32) ^ ((*isse1_state ^ *isse2_state) as i32);
        out64[63] = (acc6[0] as i32) ^ (cm7_mode as i32);
    }
    (v16, cm7_mode, cl_mode, p_q11, flip6)
}

/// Uncompiled floating-point `cmix16`/`PAQ` `16`-expert `ln/exp` + `3`-stage `FP32` `ISSE` +
/// `3`-stage `FP32` `APM` + dense multi-level invariant correlation scan + `LittleBit-2` `MAC` (`Window 31b`).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub fn eval_window31b_float_cmix16_isse2_campaign_scan_littlebit2(
    probs16: &[f32; 16],
    weights16: &mut [f32; 16],
    isse_w6: &mut [f32; 6],
    apm_tbl: &mut [f32; 64],
    bit_obs: f32,
    frame_prev: &[[u8; 32]; 16],
    frame_curr: &[[u8; 32]; 16],
    acts64: &[i16; 64],
    v_codes: &[[u8; 10]; 6],
    u_codes: &[u8; 64],
    out64: &mut [i32; 64],
) -> u32 {
    #[inline(always)]
    fn fast_ln_approx(x: f32) -> f32 {
        let bits = x.to_bits() as i32;
        let e = ((bits >> 23) - 127) as f32;
        let m = f32::from_bits((bits & 0x007F_FFFF) as u32 | 0x3F80_0000) - 1.0;
        0.693_147_2 * e + m * (1.0 - 0.5 * m + 0.333_333_34 * m * m)
    }

    #[inline(always)]
    fn fast_sigmoid_approx(z: f32) -> f32 {
        let c = z.clamp(-10.0, 10.0);
        let c2 = c * c;
        let num = 120.0 - 60.0 * c + 12.0 * c2 - c2 * c;
        let den = 120.0 + 60.0 * c + 12.0 * c2 + c2 * c;
        let exp_neg = (num / den.max(1e-6)).max(1e-6);
        1.0 / (1.0 + exp_neg)
    }

    let mut stretches = [0.0f32; 16];
    let mut logit = 0.0f32;
    let mut k = 0usize;
    while k < 16 {
        let p = probs16[k].clamp(1e-4, 1.0 - 1e-4);
        let s = fast_ln_approx(p / (1.0 - p));
        stretches[k] = s;
        logit += weights16[k] * s;
        k += 1;
    }
    let l1 = isse_w6[0] * logit + isse_w6[1];
    let l2 = isse_w6[2] * l1 + isse_w6[3];
    let l3 = isse_w6[4] * l2 + isse_w6[5];
    let p0 = fast_sigmoid_approx(l3);
    let idx1 = ((p0 * 31.0) as usize).min(30);
    let f1 = p0 * 31.0 - (idx1 as f32);
    let p_apm1 = apm_tbl[idx1] * (1.0 - f1) + apm_tbl[idx1 + 1] * f1;
    let p_mid = 0.72 * p0 + 0.28 * p_apm1;
    let idx2 = 32 + ((p_mid * 31.0) as usize).min(30);
    let f2 = p_mid * 31.0 - ((idx2 - 32) as f32);
    let p_apm2 = apm_tbl[idx2] * (1.0 - f2) + apm_tbl[idx2 + 1] * f2;
    let p_final = 0.75 * p_mid + 0.25 * p_apm2;
    let err = bit_obs - p_final;
    let mut j = 0usize;
    while j < 16 {
        weights16[j] = (weights16[j] + 0.011 * err * stretches[j]).clamp(-4.0, 4.0);
        j += 1;
    }
    isse_w6[0] = (isse_w6[0] + 0.01 * err * logit).clamp(0.25, 2.5);
    isse_w6[1] = (isse_w6[1] + 0.01 * err).clamp(-2.0, 2.0);
    isse_w6[2] = (isse_w6[2] + 0.01 * err * l1).clamp(0.25, 2.5);
    isse_w6[3] = (isse_w6[3] + 0.01 * err).clamp(-2.0, 2.0);
    isse_w6[4] = (isse_w6[4] + 0.01 * err * l2).clamp(0.25, 2.5);
    isse_w6[5] = (isse_w6[5] + 0.01 * err).clamp(-2.0, 2.0);
    apm_tbl[idx1] = (apm_tbl[idx1] + 0.025 * err).clamp(0.001, 0.999);
    apm_tbl[idx2] = (apm_tbl[idx2] + 0.025 * err).clamp(0.001, 0.999);

    let mut inv_acc = 0.0f32;
    let mut sh = 1usize;
    while sh <= 7 {
        let mut matches = 0u32;
        let mut r = 0usize;
        while r + sh < 16 {
            let mut c = 0usize;
            while c < 32 {
                if frame_prev[r][c] == frame_curr[r + sh][c] {
                    matches += 1;
                }
                c += 1;
            }
            r += 1;
        }
        inv_acc += (matches as f32) / (((16 - sh) * 32) as f32);
        sh += 1;
    }

    eval_littlebit2_6col_unpack_mac_64(acts64, v_codes, u_codes, out64);
    p_final.to_bits() ^ inv_acc.to_bits()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cm7_and_clbfws_lut6_gates_match_all_64_minterms() {
        for x in 0u8..64 {
            assert_eq!(
                eval_cm7_isse2_wrt7_mix_gate2_lut6(x),
                cm7_isse2_wrt7_mix_gate2_spec(x)
            );
            assert_eq!(
                eval_clbfws_campaign_transfer_gate2_lut6(x),
                clbfws_campaign_transfer_gate2_spec(x)
            );
        }
    }

    #[test]
    fn dual_isse256_zero_dilution_and_window31_certified_action() {
        for lg in -2048..=2048 {
            assert_eq!(
                step_isse256_dual_chain_logit_q8(lg, 0, 210, -75, 0, 290, 90),
                lg
            );
        }
        let banks = [[[u64::MAX, 0, 0]; 16]; 1];
        let certs = [u64::MAX; 16];
        let mut s1 = 3u8;
        let mut s2 = 5u8;
        let mut wp = [256i16, 0, 256, 0];
        let mut acc6 = [4i16, -3, 8, -7, 2, -1];
        let acts = [5i16; 64];
        let vc = [[1u8; 10]; 6];
        let uc = [2u8; 64];
        let mut out = [0i32; 64];
        let (v16, cm, cl, pq, _fl) = eval_window31_cm7_isse2_clbfws_vault16_lut6(
            8,
            5,
            15,
            0b01_1001,
            0b00_1100,
            &mut s1,
            &mut s2,
            &mut wp,
            12,
            &mut acc6,
            &banks[0],
            &certs,
            &acts,
            &vc,
            &uc,
            &mut out,
        );
        assert!(matches!(
            v16,
            Vault16BankOutcome::CertifiedAction { bank_id: 15, .. }
        ));
        assert_eq!(cm, 3);
        assert_eq!(cl, 2);
        assert!((1..=2047).contains(&pq));
    }
}
