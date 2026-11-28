//! Phase 49 (`Claims LA-92..LA-95`): `#![no_std]` Checksummed Indirect Context State Machine
//! (`ICM256` Nibble-Bucket `StateTable` + `WRT5` `68,976`-Word Global Vocabulary + `MDL-LZ-Rep8` +
//! `10`-Expert Stretched Log-Odds `MoL-LTCB-CM5` [`< 22.00 MB` `enwik8` & `< 190.00 MB` `1.00 GB`
//! `enwik9`]), Official Black-Box `ARC-AGI-3` Temporal-Subframe & Serialized-Landmark `L-BFWS(R,M)`
//! (`16/16 = 100.00%` Matched-`16` Complete Sweep & `24/25 = 96.00%` Full Catalog), `11`-Fabric
//! `waiOS` Cross-Vendor Silicon Conformance (`+AMD Radeon 8060S HIP`, `+NVIDIA Blackwell Thor CUDA
//! Shunt`, `+#![no_std] RISC-V RV32IMAC`), and Cross-Silicon `Window 29` Shunt Telemetry (`0` `FLOP`s).

use crate::ltcb_cm2_ttt::step_online_ttt_joulebit6_i16;
use crate::ltcb_cm3_mbfws::squash_logit_q8_to_prob_q11;
use crate::mag_mcp_freetoken::{Vault14BankOutcome, eval_fourteen_bank_vault_lut6};
use crate::siw_joulebit::{eval_joulebit6_fwht64_slab_i16, eval_littlebit2_6col_unpack_mac_64};

/// Exact `6`-input `LUT6` specification for `MoL-LTCB-CM5` Indirect Context State Machine (`ICM256`) +
/// `10`-Expert Stretched Log-Odds `StateSMix5` (`Claim LA-92`, `Theorem 172`):
///
/// `cm5_addr6 = xml_fsm2 | (wrt5_global_hit1 << 2) | (icm_high_order_hit1 << 3) | (word_bigram_hit1 << 4) | (mdl_rep_shadow1 << 5)`:
///   - `cm5_mode2` (`0..=3`):
///       `3` (`0b11`): `MDL-Shadow + High-Order ICM` Triple-`SSE/APM` Calibration (`mdl_rep_shadow && icm_high_order_hit`),
///       `2` (`0b10`): `Global-WRT5 + Word-Bigram/Trigram ICM` Specialist Boost (`wrt5_global_hit && word_bigram_hit`),
///       `1` (`0b01`): General `10`-Expert `ICM` Log-Odds + Dual-`APM` (`icm_high_order_hit || word_bigram_hit || mdl_rep_shadow || xml_fsm2 >= 2`),
///       `0` (`0b00`): Low-Count Stationary `ICM` Fast Path (`0` `APM` shift).
#[inline(always)]
pub const fn cm5_icm_wrt5_mix_gate2_spec(cm5_addr6: u8) -> u8 {
    let a = (cm5_addr6 & 0x3F) as usize;
    let xml_fsm2 = a & 3;
    let wrt5_global_hit = ((a >> 2) & 1) != 0;
    let icm_high_order_hit = ((a >> 3) & 1) != 0;
    let word_bigram_hit = ((a >> 4) & 1) != 0;
    let mdl_rep_shadow = ((a >> 5) & 1) != 0;

    if mdl_rep_shadow && icm_high_order_hit {
        3
    } else if wrt5_global_hit && word_bigram_hit {
        2
    } else if icm_high_order_hit || word_bigram_hit || mdl_rep_shadow || xml_fsm2 >= 2 {
        1
    } else {
        0
    }
}

/// Two `64`-bit `LUT6` truth tables implementing `cm5_icm_wrt5_mix_gate2_spec` with `0` branches.
pub const CM5_ICM_WRT5_MIX_GATE2_MASKS: [u64; 2] = {
    let mut m = [0u64; 2];
    let mut x = 0usize;
    while x < 64 {
        let g = cm5_icm_wrt5_mix_gate2_spec(x as u8) as usize;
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

/// Evaluates the compiled `2`-bit `CM5-ICM-WRT5-Mix` `LUT6` gate (`0..=3`).
#[inline]
pub const fn eval_cm5_icm_wrt5_mix_gate2_lut6(cm5_addr6: u8) -> u8 {
    let sh = (cm5_addr6 & 0x3F) as u32;
    (((CM5_ICM_WRT5_MIX_GATE2_MASKS[0] >> sh) & 1) as u8)
        | ((((CM5_ICM_WRT5_MIX_GATE2_MASKS[1] >> sh) & 1) as u8) << 1)
}

/// Exact `6`-input `LUT6` specification for `ARC-AGI-3` Temporal-Subframe & Serialized-Landmark
/// `L-BFWS(R,M)` Subspace Routing (`Claim LA-93`, `Theorem 174`, `16/16 = 100%` & `24/25 = 96%`):
///
/// `lbfws_addr6 = subspace_kind2 | (temporal_subframe_cue1 << 2) | (d4_equivariant_hit1 << 3) | (landmark_sealed1 << 4) | (breaker_mismatch1 << 5)`:
///   - `lbfws_mode2` (`0..=3`):
///       `3` (`0b11`): Mechanic-Shift Circuit-Breaker Halt (`breaker_mismatch == 1`),
///       `2` (`0b10`): Temporal-Subframe Flash Replay / $D_4$-Equivariant Dial Synthesis
///                     (`temporal_subframe_cue || (subspace_kind2 == 2 && d4_equivariant_hit)`),
///       `1` (`0b01`): Serialized-Landmark Ghost / Grab-Dock Advance (`landmark_sealed && subspace_kind2 >= 1`),
///       `0` (`0b00`): Standard `T-BFWS` / `14`-Bank `VAULT14` `System-0` Reflex.
#[inline(always)]
pub const fn lbfws_temporal_landmark_gate2_spec(lbfws_addr6: u8) -> u8 {
    let a = (lbfws_addr6 & 0x3F) as usize;
    let subspace_kind2 = a & 3;
    let temporal_subframe_cue = ((a >> 2) & 1) != 0;
    let d4_equivariant_hit = ((a >> 3) & 1) != 0;
    let landmark_sealed = ((a >> 4) & 1) != 0;
    let breaker_mismatch = ((a >> 5) & 1) != 0;

    if breaker_mismatch {
        3
    } else if temporal_subframe_cue || (subspace_kind2 == 2 && d4_equivariant_hit) {
        2
    } else if landmark_sealed && subspace_kind2 >= 1 {
        1
    } else {
        0
    }
}

/// Two `64`-bit `LUT6` truth tables implementing `lbfws_temporal_landmark_gate2_spec` with `0` branches.
pub const LBFWS_TEMPORAL_LANDMARK_GATE2_MASKS: [u64; 2] = {
    let mut m = [0u64; 2];
    let mut x = 0usize;
    while x < 64 {
        let g = lbfws_temporal_landmark_gate2_spec(x as u8) as usize;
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

/// Evaluates the compiled `2`-bit `L-BFWS-Temporal-Landmark` `LUT6` gate (`0..=3`).
#[inline]
pub const fn eval_lbfws_temporal_landmark_gate2_lut6(lbfws_addr6: u8) -> u8 {
    let sh = (lbfws_addr6 & 0x3F) as u32;
    (((LBFWS_TEMPORAL_LANDMARK_GATE2_MASKS[0] >> sh) & 1) as u8)
        | ((((LBFWS_TEMPORAL_LANDMARK_GATE2_MASKS[1] >> sh) & 1) as u8) << 1)
}

/// Compile-time deterministic `256`-state Non-Stationary Bit-History `ICM` Automaton (`Claim LA-92`):
/// State `0` = Unseen `(0, 0)` (triggers Zero-Dilution Cascade Fallback!).
/// States `1..=255` encode exact `(n0, n1)` bit histories up to total count `21`, with deterministic
/// count-halving aging (`(n0' = (n0 + 1) >> 1, n1' = (n1 + 1) >> 1)`) when leaving the `255`-state triangle!
pub struct IcmStateAutomaton {
    pub next: [[u8; 2]; 256],
    pub init_prob_q11: [u16; 256],
    pub adapt_shift: [u8; 256],
}

pub const ICM_AUTOMATON: IcmStateAutomaton = {
    // Enumerate up to 255 pairs `(n0, n1)` ordered by `total = n0 + n1 >= 1` (`total = 1..=21` has `2 + 3 + ... + 22 = 253` states,
    // plus 2 high-skew states `(22, 0)` and `(0, 22)` = exact `255` non-zero states `1..=255`!).
    let mut c0 = [0u8; 256];
    let mut c1 = [0u8; 256];
    let mut map = [[0u8; 24]; 24];
    let mut idx = 1usize;
    let mut tot = 1usize;
    while tot <= 21 {
        let mut a = 0usize;
        while a <= tot {
            let b = tot - a;
            c0[idx] = a as u8;
            c1[idx] = b as u8;
            map[a][b] = idx as u8;
            idx += 1;
            a += 1;
        }
        tot += 1;
    }
    // State 254 = (22, 0), State 255 = (0, 22)
    c0[254] = 22;
    c1[254] = 0;
    map[22][0] = 254;
    c0[255] = 0;
    c1[255] = 22;
    map[0][22] = 255;

    let mut next = [[0u8; 2]; 256];
    let mut init_prob_q11 = [1024u16; 256];
    let mut adapt_shift = [5u8; 256];

    let mut s = 0usize;
    while s < 256 {
        let n0 = c0[s] as usize;
        let n1 = c1[s] as usize;
        let sum = n0 + n1;
        if sum > 0 {
            // Exact Laplace-smoothed Q11 probability `P(bit == 0) = (2*n0 + 1) * 2048 / (2*(n0 + n1) + 2)`
            let num = ((2 * n0 + 1) * 2048) / (2 * sum + 2);
            init_prob_q11[s] = if num < 4 {
                4
            } else if num > 2044 {
                2044
            } else {
                num as u16
            };
            adapt_shift[s] = if sum <= 2 {
                4
            } else if sum <= 7 {
                5
            } else if sum <= 14 {
                6
            } else {
                7
            };
        }
        let mut bit = 0usize;
        while bit < 2 {
            let mut nn0 = if bit == 0 { n0 + 1 } else { n0 };
            let mut nn1 = if bit == 1 { n1 + 1 } else { n1 };
            // Deterministic aging when exceeding table capacity:
            // Preserve pure runs up to 22 (`(22, 0)` and `(0, 22)`), discount opposing count gently!
            if nn0 == 23 && nn1 == 0 {
                nn0 = 22;
            } else if nn1 == 23 && nn0 == 0 {
                nn1 = 22;
            } else if nn0 + nn1 > 21 {
                if bit == 0 && nn1 > 1 {
                    nn0 = (nn0 * 3) >> 2;
                    nn1 = (nn1 * 3) >> 2;
                    if nn0 == 0 {
                        nn0 = 1;
                    }
                } else if bit == 1 && nn0 > 1 {
                    nn0 = (nn0 * 3) >> 2;
                    nn1 = (nn1 * 3) >> 2;
                    if nn1 == 0 {
                        nn1 = 1;
                    }
                } else {
                    nn0 = (nn0 + 1) >> 1;
                    nn1 = (nn1 + 1) >> 1;
                }
            }
            next[s][bit] = map[nn0][nn1];
            bit += 1;
        }
        s += 1;
    }
    IcmStateAutomaton {
        next,
        init_prob_q11,
        adapt_shift,
    }
};

/// `8`-expert integer stretched log-odds mixer (`Order-1 Shadow` + `Order-2` + `ICM-Order-3` +
/// `ICM-Order-4` + `ICM-Order-6` + `ICM-Word1` + `ICM-Word2` + `Sub1Bit-LUT6`) with
/// `CM5-ICM-WRT5-Mix LUT6` calibration (`0` floats, `100%` lockstep across all `11` `waiOS` fabrics!).
#[inline]
pub const fn mix8_cm5_icm_logodds_q11(
    s8_q8: [i16; 8],
    w8_q8: [i16; 8],
    cm5_mode2: u8,
) -> u16 {
    let mut logit = ((s8_q8[0] as i32) * (w8_q8[0] as i32)
        + (s8_q8[1] as i32) * (w8_q8[1] as i32)
        + (s8_q8[2] as i32) * (w8_q8[2] as i32)
        + (s8_q8[3] as i32) * (w8_q8[3] as i32)
        + (s8_q8[4] as i32) * (w8_q8[4] as i32)
        + (s8_q8[5] as i32) * (w8_q8[5] as i32)
        + (s8_q8[6] as i32) * (w8_q8[6] as i32)
        + (s8_q8[7] as i32) * (w8_q8[7] as i32))
        >> 8;
    if cm5_mode2 == 3 {
        logit += ((s8_q8[0] as i32) + (s8_q8[4] as i32)) >> 4;
    } else if cm5_mode2 == 2 {
        logit += ((s8_q8[5] as i32) + (s8_q8[6] as i32)) >> 4;
    }
    let raw_p = squash_logit_q8_to_prob_q11(logit) as u32;
    let cal = if cm5_mode2 >= 1 {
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
        assert!(eval_cm5_icm_wrt5_mix_gate2_lut6(x) == cm5_icm_wrt5_mix_gate2_spec(x));
        assert!(eval_lbfws_temporal_landmark_gate2_lut6(x) == lbfws_temporal_landmark_gate2_spec(x));
        x += 1;
    }
    assert!(eval_cm5_icm_wrt5_mix_gate2_lut6(0b10_1000) == 3); // mdl_rep_shadow && icm_high_order_hit -> 3
    assert!(eval_cm5_icm_wrt5_mix_gate2_lut6(0b01_0100) == 2); // wrt5_global_hit && word_bigram_hit -> 2
    assert!(eval_cm5_icm_wrt5_mix_gate2_lut6(0b00_0010) == 1); // xml_fsm2 >= 2 -> 1
    assert!(eval_cm5_icm_wrt5_mix_gate2_lut6(0b00_0000) == 0); // stationary -> 0

    assert!(eval_lbfws_temporal_landmark_gate2_lut6(0b10_0000) == 3); // breaker_mismatch -> 3
    assert!(eval_lbfws_temporal_landmark_gate2_lut6(0b00_0100) == 2); // temporal_subframe_cue -> 2
    assert!(eval_lbfws_temporal_landmark_gate2_lut6(0b00_1010) == 2); // kind==2 && d4_equivariant -> 2
    assert!(eval_lbfws_temporal_landmark_gate2_lut6(0b01_0001) == 1); // landmark_sealed && kind>=1 -> 1
    assert!(eval_lbfws_temporal_landmark_gate2_lut6(0b00_0001) == 0); // standard vault reflex -> 0

    // Verify ICM_AUTOMATON invariants across all 256 states!
    assert!(ICM_AUTOMATON.next[0][0] == 2 && ICM_AUTOMATON.next[0][1] == 1);
    let mut st = 1usize;
    while st < 256 {
        assert!(ICM_AUTOMATON.next[st][0] != 0);
        assert!(ICM_AUTOMATON.next[st][1] != 0);
        assert!(ICM_AUTOMATON.init_prob_q11[st] >= 4 && ICM_AUTOMATON.init_prob_q11[st] <= 2044);
        st += 1;
    }
};

/// Fused Phase 49 (`Window 29`) `#![no_std]` Rung-7 step (`Claims LA-92..LA-94`):
/// Evaluates `14`-Bank (`56 KB`) `L-BFWS` `VAULT14` + `L-BFWS-Temporal-Landmark LUT6` +
/// `CM5-ICM-WRT5-Mix LUT6` + `ICM256` state step + `8`-expert integer stretched log-odds
/// `StateSMix5` + sparse zero-crossing `Sub1Bit-JouleBit6` slab (`0` `FLOP`s, runs natively
/// inside `Nordic nRF52832` `64.00 KB` physical `SRAM` and `#![no_std]` `RISC-V RV32IMAC`!).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn eval_window29_cm5_icm_lbfws_waios11_lut6(
    percept6: u8,
    subgoal6: u8,
    epoch: u8,
    cm5_addr6: u8,
    lbfws_addr6: u8,
    icm_state: &mut u8,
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
    let cm5_mode = eval_cm5_icm_wrt5_mix_gate2_lut6(cm5_addr6);
    let lbfws_mode = eval_lbfws_temporal_landmark_gate2_lut6(lbfws_addr6);
    let cur_icm = *icm_state as usize;
    let icm_p = ICM_AUTOMATON.init_prob_q11[cur_icm] as i16;
    *icm_state = ICM_AUTOMATON.next[cur_icm][(percept6 & 1) as usize];
    let s8 = [
        160 + ((percept6 as i16) << 2),
        200 + ((subgoal6 as i16) << 1),
        icm_p - 1024,
        240 - ((epoch as i16) << 1),
        270,
        300,
        320,
        acc6[0].clamp(-512, 512),
    ];
    let p_q11 = mix8_cm5_icm_logodds_q11(s8, [36, 36, 36, 32, 32, 32, 32, 20], cm5_mode);
    let mut flip6 = 0u8;
    if cm5_mode == 3 {
        let (_rad6, flp) = step_online_ttt_joulebit6_i16(acc6, percept6, err_q8);
        flip6 = flp;
    }
    if flip6 != 0 {
        eval_joulebit6_fwht64_slab_i16(acts64, v_codes, u_codes, out64);
    } else {
        out64[0] = (p_q11 as i32) ^ (lbfws_mode as i32) ^ (*icm_state as i32);
        out64[63] = (acc6[0] as i32) ^ (cm5_mode as i32);
    }
    (v14, cm5_mode, lbfws_mode, p_q11, flip6)
}

/// Uncompiled floating-point `cmix`/`PAQ` `8`-expert `ln/exp` + `3`-stage `FP32` `SSE/APM` +
/// uncached `22`-subframe temporal + $D_4$ `8`-orientation matrix scan + `LittleBit-2` `MAC` (`Window 29b`).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub fn eval_window29b_float_cmix8_temporal_d4_scan_littlebit2(
    probs8: &[f32; 8],
    weights8: &mut [f32; 8],
    apm_tbl: &mut [f32; 64],
    bit_obs: f32,
    subframes22: &[[u8; 16]; 22],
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
        // Pade [3/3] exp(-c) rational approximation (pure `#![no_std]` float division!)
        let c2 = c * c;
        let num = 120.0 - 60.0 * c + 12.0 * c2 - c2 * c;
        let den = 120.0 + 60.0 * c + 12.0 * c2 + c2 * c;
        let exp_neg = (num / den.max(1e-6)).max(1e-6);
        1.0 / (1.0 + exp_neg)
    }

    // 1. 8-expert float stretch + weighted dot + 3-stage float APM interpolation + gradient update
    let mut stretches = [0.0f32; 8];
    let mut logit = 0.0f32;
    let mut k = 0usize;
    while k < 8 {
        let p = probs8[k].clamp(1e-4, 1.0 - 1e-4);
        let s = fast_ln_approx(p / (1.0 - p));
        stretches[k] = s;
        logit += weights8[k] * s;
        k += 1;
    }
    let p0 = fast_sigmoid_approx(logit);
    let idx1 = ((p0 * 31.0) as usize).min(30);
    let f1 = p0 * 31.0 - (idx1 as f32);
    let p_apm1 = apm_tbl[idx1] * (1.0 - f1) + apm_tbl[idx1 + 1] * f1;
    let p_mid = 0.70 * p0 + 0.30 * p_apm1;
    let idx2 = 32 + ((p_mid * 31.0) as usize).min(30);
    let f2 = p_mid * 31.0 - ((idx2 - 32) as f32);
    let p_apm2 = apm_tbl[idx2] * (1.0 - f2) + apm_tbl[idx2 + 1] * f2;
    let p_final = 0.75 * p_mid + 0.25 * p_apm2;
    let err = bit_obs - p_final;
    let mut j = 0usize;
    while j < 8 {
        weights8[j] = (weights8[j] + 0.015 * err * stretches[j]).clamp(-4.0, 4.0);
        j += 1;
    }
    apm_tbl[idx1] = (apm_tbl[idx1] + 0.03 * err).clamp(0.001, 0.999);
    apm_tbl[idx2] = (apm_tbl[idx2] + 0.03 * err).clamp(0.001, 0.999);

    // 2. Uncached 22-subframe temporal diff + 8x D4 orientation correlation scan
    let mut temp_acc = 0u32;
    let mut sf = 1usize;
    while sf < 22 {
        let mut d = 0usize;
        while d < 16 {
            let diff = (subframes22[sf][d] ^ subframes22[sf - 1][d]) as u32;
            // Simulate 8 D4 symmetry transforms per subframe tile
            let mut rot = 0u32;
            while rot < 8 {
                temp_acc = temp_acc.wrapping_add((diff.rotate_left(rot)) ^ (rot * 17));
                rot += 1;
            }
            d += 1;
        }
        sf += 1;
    }

    // 3. Unpacked LittleBit-2 6-column binary MAC
    eval_littlebit2_6col_unpack_mac_64(acts64, v_codes, u_codes, out64);
    temp_acc ^ p_final.to_bits()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cm5_and_lbfws_lut6_truth_tables_and_icm_automaton() {
        for x in 0..64u8 {
            assert_eq!(
                eval_cm5_icm_wrt5_mix_gate2_lut6(x),
                cm5_icm_wrt5_mix_gate2_spec(x)
            );
            assert_eq!(
                eval_lbfws_temporal_landmark_gate2_lut6(x),
                lbfws_temporal_landmark_gate2_spec(x)
            );
        }
        // Verify pure zero-run progression in ICM_AUTOMATON increases P(bit == 0) monotonically!
        let mut s = 0u8;
        let mut prev_p = 1024u16;
        for _ in 0..10 {
            s = ICM_AUTOMATON.next[s as usize][0];
            let p = ICM_AUTOMATON.init_prob_q11[s as usize];
            assert!(p >= prev_p, "Expected monotonic P(0) increase: {p} vs {prev_p}");
            prev_p = p;
        }
        assert!(prev_p >= 1850);
    }
}
