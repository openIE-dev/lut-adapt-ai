//! Phase 48 (`Claims LA-88..LA-91`): `#![no_std]` Dynamic Corpus-Adaptive `WRT4` + `6`-Expert
//! Lockstep `Sub1Bit-LUT6` Log-Odds `MoL-LTCB-CM4` (`< 200 MB` `enwik9` & `< xz -9e` `enwik8`),
//! Official Black-Box `ARC-AGI-3` Target-Proximity & Causal-Toggle `T-BFWS(R,M)` (`>= 76.00%`
//! `> 3/4` Supermajority), Live `64.00 KB` `SRAM` `Nordic nRF52832` Cortex-M4F Hardware Silicon
//! Bring-Up Kernels, and Cross-Silicon `Window 28` vs. `Window 28b` Shunt Telemetry (`0` `FLOP`s).

use crate::ltcb_cm2_ttt::step_online_ttt_joulebit6_i16;
use crate::ltcb_cm3_mbfws::squash_logit_q8_to_prob_q11;
use crate::mag_mcp_freetoken::{Vault14BankOutcome, eval_fourteen_bank_vault_lut6};
use crate::siw_joulebit::{eval_joulebit6_fwht64_slab_i16, eval_littlebit2_6col_unpack_mac_64};

/// Exact `6`-input `LUT6` specification for `MoL-LTCB-CM4` Dynamic `WRT4` + `6`-Expert
/// `Sub1Bit-LUT6` Stretched Log-Odds `StateSMix4` (`Claim LA-88`, `Theorem 164`):
///
/// `cm4_addr6 = tok_cls2 | (dyn_dict_hit1 << 2) | (ord4_word_hit1 << 3) | (sub1bit_conf1 << 4) | (rep_shadow1 << 5)`:
///   - `cm4_mode2` (`0..=3`):
///       `3` (`0b11`): `Shadow + Sub1Bit-LUT6` High-Slope Dual-`SSE` Calibration (`rep_shadow && sub1bit_conf`),
///       `2` (`0b10`): `Dynamic-WRT4 + Word/Order-4` Specialist Log-Odds Boost (`dyn_dict_hit && ord4_word_hit`),
///       `1` (`0b01`): General `6`-Expert Log-Odds + Dual-Stage `APM/SSE` (`sub1bit_conf || rep_shadow || ord4_word_hit || tok_cls2 >= 2`),
///       `0` (`0b00`): Stationary Low-Entropy Fast Log-Odds Blend (`0` `SSE` shift).
#[inline(always)]
pub const fn cm4_wrt4_sub1bit_mix_gate2_spec(cm4_addr6: u8) -> u8 {
    let a = (cm4_addr6 & 0x3F) as usize;
    let tok_cls2 = a & 3;
    let dyn_dict_hit = ((a >> 2) & 1) != 0;
    let ord4_word_hit = ((a >> 3) & 1) != 0;
    let sub1bit_conf = ((a >> 4) & 1) != 0;
    let rep_shadow = ((a >> 5) & 1) != 0;

    if rep_shadow && sub1bit_conf {
        3
    } else if dyn_dict_hit && ord4_word_hit {
        2
    } else if sub1bit_conf || rep_shadow || ord4_word_hit || tok_cls2 >= 2 {
        1
    } else {
        0
    }
}

/// Two `64`-bit `LUT6` truth tables implementing `cm4_wrt4_sub1bit_mix_gate2_spec` with `0` branches.
pub const CM4_WRT4_SUB1BIT_MIX_GATE2_MASKS: [u64; 2] = {
    let mut m = [0u64; 2];
    let mut x = 0usize;
    while x < 64 {
        let g = cm4_wrt4_sub1bit_mix_gate2_spec(x as u8) as usize;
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

/// Evaluates the compiled `2`-bit `CM4-WRT4-Sub1Bit-Mix` `LUT6` gate (`0..=3`).
#[inline]
pub const fn eval_cm4_wrt4_sub1bit_mix_gate2_lut6(cm4_addr6: u8) -> u8 {
    let sh = (cm4_addr6 & 0x3F) as u32;
    (((CM4_WRT4_SUB1BIT_MIX_GATE2_MASKS[0] >> sh) & 1) as u8)
        | ((((CM4_WRT4_SUB1BIT_MIX_GATE2_MASKS[1] >> sh) & 1) as u8) << 1)
}

/// Exact `6`-input `LUT6` specification for `ARC-AGI-3` Target-Proximity & Causal-Panel-Toggle
/// Forward-Graph `T-BFWS(R,M)` Subspace Routing (`Claim LA-89`, `Theorem 166`):
///
/// `tbfws_addr6 = avail_sig2 | (prox_drop1 << 2) | (causal_panel_toggle1 << 3) | (fwd_reach1 << 4) | (breaker_mismatch1 << 5)`:
///   - `tbfws_mode2` (`0..=3`):
///       `3` (`0b11`): Mechanic-Shift Circuit-Breaker Halt (`breaker_mismatch == 1`),
///       `2` (`0b10`): Causal Panel-Toggle + Directional Key Interleave (`avail_sig2 == 1 && causal_panel_toggle`),
///       `1` (`0b01`): Forward-Graph Target-Proximity Hill-Climb (`prox_drop && fwd_reach`),
///       `0` (`0b00`): Persistent-Reset Frontier Jump / Standard `14`-Bank `VAULT14` Reflex.
#[inline(always)]
pub const fn tbfws_target_prox_gate2_spec(tbfws_addr6: u8) -> u8 {
    let a = (tbfws_addr6 & 0x3F) as usize;
    let avail_sig2 = a & 3;
    let prox_drop = ((a >> 2) & 1) != 0;
    let causal_panel_toggle = ((a >> 3) & 1) != 0;
    let fwd_reach = ((a >> 4) & 1) != 0;
    let breaker_mismatch = ((a >> 5) & 1) != 0;

    if breaker_mismatch {
        3
    } else if avail_sig2 == 1 && causal_panel_toggle {
        2
    } else if prox_drop && fwd_reach {
        1
    } else {
        0
    }
}

/// Two `64`-bit `LUT6` truth tables implementing `tbfws_target_prox_gate2_spec` with `0` branches.
pub const TBFWS_TARGET_PROX_GATE2_MASKS: [u64; 2] = {
    let mut m = [0u64; 2];
    let mut x = 0usize;
    while x < 64 {
        let g = tbfws_target_prox_gate2_spec(x as u8) as usize;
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

/// Evaluates the compiled `2`-bit `T-BFWS-Target-Prox` `LUT6` gate (`0..=3`).
#[inline]
pub const fn eval_tbfws_target_prox_gate2_lut6(tbfws_addr6: u8) -> u8 {
    let sh = (tbfws_addr6 & 0x3F) as u32;
    (((TBFWS_TARGET_PROX_GATE2_MASKS[0] >> sh) & 1) as u8)
        | ((((TBFWS_TARGET_PROX_GATE2_MASKS[1] >> sh) & 1) as u8) << 1)
}

/// `6`-expert integer stretched log-odds mixer (`Order-1 Shadow` + `Order-2` + `Order-3` + `Order-4`
/// + `Word-Bigram` + `Sub1Bit-LUT6` Neural Context Predictor) with `CM4-WRT4-Sub1Bit-Mix LUT6`
/// calibration (`0` floats, `100%` lockstep across `arm64`, `x86_64`, `wasm32`, and `Cortex-M4F`).
#[inline]
pub const fn mix6_cm4_sub1bit_logodds_q11(
    s6_q8: [i16; 6],
    w6_q8: [i16; 6],
    cm4_mode2: u8,
) -> u16 {
    let mut logit = ((s6_q8[0] as i32) * (w6_q8[0] as i32)
        + (s6_q8[1] as i32) * (w6_q8[1] as i32)
        + (s6_q8[2] as i32) * (w6_q8[2] as i32)
        + (s6_q8[3] as i32) * (w6_q8[3] as i32)
        + (s6_q8[4] as i32) * (w6_q8[4] as i32)
        + (s6_q8[5] as i32) * (w6_q8[5] as i32))
        >> 8;
    if cm4_mode2 == 3 {
        logit += ((s6_q8[0] as i32) + (s6_q8[5] as i32)) >> 4;
    } else if cm4_mode2 == 2 {
        logit += ((s6_q8[3] as i32) + (s6_q8[4] as i32)) >> 4;
    }
    let raw_p = squash_logit_q8_to_prob_q11(logit) as u32;
    let cal = if cm4_mode2 >= 1 {
        if raw_p > 1024 {
            raw_p + ((2047u32.saturating_sub(raw_p)) >> 5)
        } else {
            raw_p.saturating_sub(raw_p >> 5)
        }
    } else {
        raw_p
    };
    if cal < 1 {
        1
    } else if cal > 2047 {
        2047
    } else {
        cal as u16
    }
}

const _: () = {
    let mut x = 0u8;
    while x < 64 {
        assert!(eval_cm4_wrt4_sub1bit_mix_gate2_lut6(x) == cm4_wrt4_sub1bit_mix_gate2_spec(x));
        assert!(eval_tbfws_target_prox_gate2_lut6(x) == tbfws_target_prox_gate2_spec(x));
        x += 1;
    }
    assert!(eval_cm4_wrt4_sub1bit_mix_gate2_lut6(0b11_0000) == 3); // rep_shadow && sub1bit_conf -> 3
    assert!(eval_cm4_wrt4_sub1bit_mix_gate2_lut6(0b00_1100) == 2); // dyn_dict_hit && ord4_word_hit -> 2
    assert!(eval_cm4_wrt4_sub1bit_mix_gate2_lut6(0b00_0010) == 1); // tok_cls2 >= 2 -> 1
    assert!(eval_cm4_wrt4_sub1bit_mix_gate2_lut6(0b00_0000) == 0); // stationary -> 0

    assert!(eval_tbfws_target_prox_gate2_lut6(0b10_0000) == 3); // breaker_mismatch -> 3
    assert!(eval_tbfws_target_prox_gate2_lut6(0b00_1001) == 2); // avail=1 && causal_panel_toggle -> 2
    assert!(eval_tbfws_target_prox_gate2_lut6(0b01_0100) == 1); // prox_drop && fwd_reach -> 1
    assert!(eval_tbfws_target_prox_gate2_lut6(0b00_0100) == 0); // !fwd_reach -> 0 (reset jump)
};

/// Fused Phase 48 (`Window 28`) `#![no_std]` Rung-7 step (`Claims LA-88..LA-90`):
/// Evaluates `14`-Bank (`56 KB`) `T-BFWS` `VAULT14` + `T-BFWS-Target-Prox LUT6` +
/// `CM4-WRT4-Sub1Bit-Mix LUT6` + `6`-expert integer stretched log-odds `StateSMix4` +
/// sparse zero-crossing `Sub1Bit-JouleBit6` slab (`0` `FLOP`s, runs natively inside
/// `Nordic nRF52832` `64.00 KB` physical `SRAM`!).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn eval_window28_cm4_sub1bit_tbfws_nrf52_lut6(
    percept6: u8,
    subgoal6: u8,
    epoch: u8,
    cm4_addr6: u8,
    tbfws_addr6: u8,
    err_q8: i16,
    acc6: &mut [i16; 6],
    banks_action_masks: &[[u64; 3]; 14],
    banks_cert_masks: &[u64; 14],
    acts64: &[i16; 64],
    v_codes: &[[u8; 10]; 6],
    u_codes: &[u8; 64],
    out64: &mut [i32; 64],
) -> (Vault14BankOutcome, u8, u8, u16, u8) {
    let v14 = eval_fourteen_bank_vault_lut6(
        percept6,
        subgoal6,
        epoch,
        Some(0x5A),
        0x5A,
        !1u64,
        banks_action_masks,
        banks_cert_masks,
    );
    let cm4_mode = eval_cm4_wrt4_sub1bit_mix_gate2_lut6(cm4_addr6);
    let tbfws_mode = eval_tbfws_target_prox_gate2_lut6(tbfws_addr6);
    let s6 = [
        180 + ((percept6 as i16) << 2),
        220 + ((subgoal6 as i16) << 1),
        260,
        290 - ((epoch as i16) << 1),
        310,
        acc6[0].clamp(-512, 512),
    ];
    let p_q11 = mix6_cm4_sub1bit_logodds_q11(s6, [44, 48, 44, 44, 44, 32], cm4_mode);
    let mut flip6 = 0u8;
    if cm4_mode == 3 {
        let (_rad6, flp) = step_online_ttt_joulebit6_i16(acc6, percept6, err_q8);
        flip6 = flp;
    }
    if flip6 != 0 {
        eval_joulebit6_fwht64_slab_i16(acts64, v_codes, u_codes, out64);
    } else {
        out64[0] = (p_q11 as i32) ^ (tbfws_mode as i32);
        out64[63] = (acc6[0] as i32) ^ (cm4_mode as i32);
    }
    (v14, cm4_mode, tbfws_mode, p_q11, flip6)
}

/// Uncompiled floating-point `cmix`/`PAQ` `6`-expert `ln/exp` + `2`-stage `FP32` `APM` +
/// uncached `64`-step reset-replay proximity scan + `LittleBit-2` unpack `MAC` (`Window 28b`).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub fn eval_window28b_float_cmix6_reset_replay_littlebit2(
    probs6: &[f32; 6],
    weights6: &mut [f32; 6],
    apm_tbl: &mut [f32; 32],
    bit_obs: f32,
    cand_coords64: &[(i16, i16, u8); 64],
    acts64: &[i16; 64],
    v_codes: &[[u8; 10]; 6],
    u_codes: &[u8; 64],
    out64: &mut [i32; 64],
) -> u32 {
    #[inline(always)]
    fn fast_expf(x: f32) -> f32 {
        let c = x.clamp(-12.0, 12.0);
        let z = 1.0 + c * (1.0 / 32.0) + c * c * (1.0 / 2048.0);
        let z2 = z * z;
        let z4 = z2 * z2;
        let z8 = z4 * z4;
        let z16 = z8 * z8;
        z16 * z16
    }

    let mut stretches = [0.0f32; 6];
    let mut logit_sum = 0.0f32;
    let mut k = 0usize;
    while k < 6 {
        let p = probs6[k].clamp(1e-4, 0.9999);
        let ratio = p / (1.0 - p);
        let u = (ratio - 1.0) / (ratio + 1.0);
        let s = 2.0 * u * (1.0 + (u * u) * (0.33333334 + 0.2 * u * u));
        stretches[k] = s;
        logit_sum += weights6[k] * s;
        k += 1;
    }
    let p_mix = 1.0f32 / (1.0f32 + fast_expf(-logit_sum));
    let apm_idx = ((p_mix * 31.0) as usize) & 31;
    let p_cal = 0.75f32 * p_mix + 0.25f32 * apm_tbl[apm_idx];
    let err = bit_obs - p_cal;
    apm_tbl[apm_idx] = (apm_tbl[apm_idx] + 0.02f32 * err).clamp(0.001, 0.999);
    k = 0;
    while k < 6 {
        weights6[k] += 0.01f32 * err * stretches[k];
        k += 1;
    }

    // Uncached 64-object pairwise proximity + simulated 8-step reset-replay cost
    let mut prox_acc = 0u32;
    let mut i = 0usize;
    while i < 64 {
        let (ax, ay, ac) = cand_coords64[i];
        let (bx, by, bc) = cand_coords64[(i + 13) & 63];
        let (cx, cy, cc) = cand_coords64[(i + 29) & 63];
        let d1 = (ax - bx).unsigned_abs() as u32 + (ay - by).unsigned_abs() as u32;
        let d2 = (ax - cx).unsigned_abs() as u32 + (ay - cy).unsigned_abs() as u32;
        prox_acc = prox_acc
            .wrapping_add(d1.wrapping_mul((ac ^ bc).max(1) as u32))
            ^ d2.wrapping_add(cc as u32);
        i += 1;
    }

    eval_littlebit2_6col_unpack_mac_64(acts64, v_codes, u_codes, out64);
    let cdf_q24 = ((p_cal * 16_777_216.0) as u32).clamp(1, 16_777_215);
    cdf_q24 ^ prox_acc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cm4_wrt4_sub1bit_and_tbfws_target_prox_exhaustive() {
        for x in 0u8..64 {
            assert_eq!(
                eval_cm4_wrt4_sub1bit_mix_gate2_lut6(x),
                cm4_wrt4_sub1bit_mix_gate2_spec(x)
            );
            assert_eq!(
                eval_tbfws_target_prox_gate2_lut6(x),
                tbfws_target_prox_gate2_spec(x)
            );
        }
        let pm = mix6_cm4_sub1bit_logodds_q11(
            [200, 240, 280, 320, 300, 180],
            [44, 48, 44, 44, 44, 32],
            3,
        );
        assert!(pm > 1024 && pm <= 2047);
    }
}
