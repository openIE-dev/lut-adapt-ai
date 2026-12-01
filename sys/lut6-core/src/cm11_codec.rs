//! Phase 55 (`Claim LA-117`, Paper v4.0): Zero-Python, Zero-External-Crate, Zero-Float,
//! **Zero-Filename-Inspection** Universal Content-Adaptive `MoL-LTCB-CM11` (`MLT1`) Lossless Codec:
//!   - **Mode `0` (`WRT11 + PostMix5`)**: Extends `CM10` with `9` XML-escaped MediaWiki table &
//!     attribute macros (`align=&quot;`, `style=&quot;`, `&lt;td&gt;`, `&quot;&gt;`, `bgcolor=&quot;`,
//!     `color=&quot;`, `colspan=&quot;`, `valign=&quot;`, `width=&quot;`), `2` chronological year
//!     side-channel tokens (`[0x7F, 0x0F]` bare `YYYY` & `[0x7F, 0x19]` `[[YYYY]]` in `1500..=2011`
//!     with `YearDeltaModel` + `is_word = true` zero-glue autospacing), and a `2,048`-context online
//!     `Q16` 5-input `PostMix5` (`[l5, l_sse, l_apm1, l_apm2, l_apm3]`).
//!   - **Mode `1` (`GENOMIC_2BIT_REVCOMP`)**: Pure byte-content `ACGT` detector (`>= 90%`) + exact
//!     bijective non-`ACGT` exception side-stream + `2`-bit Watson-Crick encoding (`b ^ 3` exact
//!     complement) + dual-strand forward & reverse-complement `dna_revcomp_kmer` `MatchModel` (`k=18`,
//!     `k=13`) + `CodonPhase (pos % 3)` + `Order-2..14` Markov/ICM + `Q16` stretched log-odds mixer.
//!   - **Mode `2` (`RASTER_2D_MED`)**: Blind row-stride autocorrelation + `1`-bit `2D` causal `16`/`22`-pixel
//!     template CM (`Submode 2A`, CCITT fax bitmaps) and `8`/`16`-bit exact integer `LOCO-I / JPEG-LS`
//!     Median Edge Detector (`MED`: `med(w, n, w + n - nw)`) with quantized gradient bias + bijective
//!     `zz16` magnitude/mantissa range coder (`Submode 2B`, medical X-ray & MRI rasters).
//!   - **Mode `3` (`RECORD_STRIDE_BCJ_CM11`)**: Blind fixed-record stride `s in 2..=256` column
//!     transpose + per-column optional `wrapping_sub` delta (`sao`, `kennedy.xls`, `osdb`) and
//!     unconditional bijective `x86 E8/E9` / `SPARC CALL` (`0x40..=0x7F`) relative-call correlation.
//!   - **Mode `4` (`RAW_CM11`)**: Zero-dictionary raw-byte `16`-expert `4`-way `ICM` + `5`-stage
//!     `ISSE256` + `PostMix5` stream (`cp.html`, `fields.c`, `grammar.lsp`, `xargs.1`, archives).

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::time::Instant;

use crate::cm5_arc3_waios11::ICM_AUTOMATON;
use crate::cm5_codec::{Cm5CompressStats, Cm5StreamingSha256};
use crate::cm10_codec::{
    CM8_RAW_BLOCK_CAP, CM8_SQUASH_LUT, CM8_STRETCH_LUT, Cm8StreamCtx, IcmTable2Way, MolCm8Models,
    PROB_INIT, RangeDecoder, RangeEncoder, Wrt8Dict, decode_cm8_wrt8_block,
    decode_wrt8_dynamic_ext, div_pow2_unbiased, encode_cm8_wrt8_block_ext,
    encode_wrt8_dynamic_ext,
};
use crate::cm11_neuralut_wm_waios36::{
    dna_revcomp_kmer, eval_cm11_stride_dna_gate2_lut6, loco_i_med_pred_u8, loco_i_med_pred_u16,
};

pub const MAGIC_CM11: [u8; 4] = *b"MLT1";

const MODE_WRT11: u8 = 0;
const MODE_GENOMIC_DNA: u8 = 1;
const MODE_RASTER_2D: u8 = 2;
const MODE_STRIDE_BCJ: u8 = 3;
const MODE_RAW_CM11: u8 = 4;

const RASTER_SUB_BILEVEL_1BIT: u8 = 1;
const RASTER_SUB_MED_U8: u8 = 2;
const RASTER_SUB_MED_U16_LE: u8 = 3;
const RASTER_SUB_MED_U16_BE: u8 = 4;
const RASTER_SUB_MED_U16_PLANES_LE: u8 = 5;
const RASTER_SUB_MED_U16_PLANES_BE: u8 = 6;

const FILTER_STRIDE_TRANSPOSE: u8 = 1;
const FILTER_X86_BCJ_E8E9: u8 = 2;
const FILTER_X86_BCJ_E8_ONLY: u8 = 3;
const FILTER_SPARC_BCJ_RAW: u8 = 4;
const FILTER_SPARC_BCJ_LANE4: u8 = 5;

/// Integer log2 approximation in `Q8` (`0` floats!) for fast blind `Order-0` byte entropy scoring.
#[inline(always)]
fn ilog2_q8(v: u32) -> u32 {
    if v <= 1 {
        return 0;
    }
    let hb = 31 - v.leading_zeros();
    let frac = if hb >= 8 {
        (v >> (hb - 8)) & 0xFF
    } else {
        (v << (8 - hb)) & 0xFF
    };
    (hb << 8) + frac
}

/// Returns integer `Order-0` bit cost estimate (`bits * 256`, `0` floats!) of `buf`.
fn estimate_order0_bits_q8(buf: &[u8]) -> u64 {
    let n = buf.len();
    if n <= 1 {
        return 0;
    }
    let mut cnt = [0u32; 256];
    for &b in buf {
        cnt[b as usize] += 1;
    }
    let log_n = ilog2_q8(n as u32) as u64;
    let mut sum_q8 = 0u64;
    for &c in &cnt {
        if c > 0 {
            let lc = ilog2_q8(c) as u64;
            sum_q8 += (c as u64) * log_n.saturating_sub(lc);
        }
    }
    sum_q8
}

// ============================================================================
// Mode 1: Blind 2-Bit Watson-Crick Genomic Codec (`base ^ 3` + RevComp MatchModel)
// ============================================================================

#[inline(always)]
fn map_dna_base(b: u8, upper: bool) -> Option<u8> {
    if upper {
        match b {
            b'A' => Some(0),
            b'C' => Some(1),
            b'G' => Some(2),
            b'T' => Some(3),
            _ => None,
        }
    } else {
        match b {
            b'a' => Some(0),
            b'c' => Some(1),
            b'g' => Some(2),
            b't' => Some(3),
            _ => None,
        }
    }
}

#[inline(always)]
fn unmap_dna_base(code2: u8, upper: bool) -> u8 {
    let tbl = if upper { b"ACGT" } else { b"acgt" };
    tbl[(code2 & 3) as usize]
}

fn is_blind_dna_stream(sample: &[u8]) -> Option<bool> {
    if sample.len() < 512 {
        return None;
    }
    let mut lo = 0usize;
    let mut up = 0usize;
    for &b in sample {
        match b {
            b'a' | b'c' | b'g' | b't' => lo += 1,
            b'A' | b'C' | b'G' | b'T' => up += 1,
            _ => {}
        }
    }
    if (lo + up) * 100 >= sample.len() * 90 {
        Some(up > lo)
    } else {
        None
    }
}

struct DnaModels {
    o2: [[u16; 3]; 16],
    o4: [[u16; 3]; 256],
    o6: Vec<[u16; 3]>,
    o8: Vec<[u16; 3]>,
    o9: Vec<[u16; 3]>,
    o10: Vec<[u16; 3]>,
    o7_phase: Vec<[u16; 3]>,
    o8_phase: Vec<[u16; 3]>,
    icm11: IcmTable2Way,
    icm12: IcmTable2Way,
    icm14: IcmTable2Way,
    icm_sp: [[u16; 256]; 6],
    mm_probs: [u16; 512], // [is_rc(2) * len_bkt(16) * node(4) * pred_bit(2) * match_hi(2)]
    mix_w_q16: Vec<[i32; 12]>,
    sse_knots: Vec<[u16; 33]>,
}

impl DnaModels {
    fn new() -> Self {
        let mut icm_sp = [[PROB_INIT; 256]; 6];
        for r in &mut icm_sp {
            *r = ICM_AUTOMATON.init_prob_q11;
        }
        let mut mm_p = [PROB_INIT; 512];
        for idx in 0..512usize {
            let pbit = idx & 1;
            let lb = (idx >> 4) & 15;
            let p0 = (1520 + lb * 32).min(2028) as u16;
            mm_p[idx] = if pbit == 0 { p0 } else { 2048 - p0 };
        }
        let def_w: [i32; 12] = [
            3 << 8,
            6 << 8,
            10 << 8,
            18 << 8,
            24 << 8,
            32 << 8,
            18 << 8,
            26 << 8,
            28 << 8,
            28 << 8,
            24 << 8,
            39 << 8,
        ];
        let mut base_k = [PROB_INIT; 33];
        for (k, cell) in base_k.iter_mut().enumerate() {
            let lg = ((k as i32) - 16) * 128;
            *cell = CM8_SQUASH_LUT[(lg + 2048).clamp(0, 4096) as usize];
        }
        Self {
            o2: [[PROB_INIT; 3]; 16],
            o4: [[PROB_INIT; 3]; 256],
            o6: vec![[PROB_INIT; 3]; 4096],
            o8: vec![[PROB_INIT; 3]; 65_536],
            o9: vec![[PROB_INIT; 3]; 262_144],
            o10: vec![[PROB_INIT; 3]; 1_048_576],
            o7_phase: vec![[PROB_INIT; 3]; 16_384 * 4],
            o8_phase: vec![[PROB_INIT; 3]; 65_536 * 4],
            icm11: IcmTable2Way::new(21),
            icm12: IcmTable2Way::new(22),
            icm14: IcmTable2Way::new(22),
            icm_sp,
            mm_probs: mm_p,
            mix_w_q16: vec![def_w; 512],
            sse_knots: vec![base_k; 1024],
        }
    }
}

#[derive(Clone, Copy)]
enum DnaMatchRun {
    None,
    Fwd { pos: usize, len: usize },
    RevComp { pos: usize, len: usize },
}

struct DnaDualStrandCtx {
    kmer28: u64,
    fwd18_tab: Vec<[u32; 2]>,
    rc18_tab: Vec<[u32; 2]>,
    fwd13_tab: Vec<[u32; 2]>,
    rc13_tab: Vec<[u32; 2]>,
    run: DnaMatchRun,
}

impl DnaDualStrandCtx {
    const H18_BITS: usize = 21;
    const H13_BITS: usize = 20;

    fn new() -> Self {
        Self {
            kmer28: 0,
            fwd18_tab: vec![[u32::MAX; 2]; 1 << Self::H18_BITS],
            rc18_tab: vec![[u32::MAX; 2]; 1 << Self::H18_BITS],
            fwd13_tab: vec![[u32::MAX; 2]; 1 << Self::H13_BITS],
            rc13_tab: vec![[u32::MAX; 2]; 1 << Self::H13_BITS],
            run: DnaMatchRun::None,
        }
    }

    #[inline(always)]
    fn hash18(k18: u64) -> usize {
        ((k18.wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> (64 - Self::H18_BITS)) as usize
    }

    #[inline(always)]
    fn hash13(k13: u64) -> usize {
        ((k13.wrapping_mul(0xBF58_476D_1CE4_E5B9)) >> (64 - Self::H13_BITS)) as usize
    }

    #[inline(always)]
    fn query(&mut self, seq: &[u8], pos: usize) -> Option<(u8, usize, bool)> {
        match self.run {
            DnaMatchRun::Fwd { pos: mp, len } if mp < pos => {
                return Some((seq[mp], len.min(255), false));
            }
            DnaMatchRun::RevComp { pos: mp, len } => {
                return Some((seq[mp] ^ 3, len.min(255), true));
            }
            _ => {
                self.run = DnaMatchRun::None;
            }
        }
        if pos >= 18 {
            let k18 = self.kmer28 & ((1u64 << 36) - 1);
            let h18 = Self::hash18(k18);
            for &c in &self.fwd18_tab[h18] {
                if c != u32::MAX {
                    let cpos = c as usize;
                    if cpos >= 18 && cpos < pos && seq[cpos - 18..cpos] == seq[pos - 18..pos] {
                        self.run = DnaMatchRun::Fwd { pos: cpos, len: 18 };
                        return Some((seq[cpos], 18, false));
                    }
                }
            }
            for &c in &self.rc18_tab[h18] {
                if c != u32::MAX {
                    let end_m = c as usize;
                    if end_m > 18 && end_m <= pos {
                        let mut ok = true;
                        for j in 0..18usize {
                            if (seq[end_m - 1 - j] ^ 3) != seq[pos - 18 + j] {
                                ok = false;
                                break;
                            }
                        }
                        if ok {
                            let pred_p = end_m - 19;
                            self.run = DnaMatchRun::RevComp { pos: pred_p, len: 18 };
                            return Some((seq[pred_p] ^ 3, 18, true));
                        }
                    }
                }
            }
        }
        if pos >= 13 {
            let k13 = self.kmer28 & ((1u64 << 26) - 1);
            let h13 = Self::hash13(k13);
            for &c in &self.fwd13_tab[h13] {
                if c != u32::MAX {
                    let cpos = c as usize;
                    if cpos >= 13 && cpos < pos && seq[cpos - 13..cpos] == seq[pos - 13..pos] {
                        self.run = DnaMatchRun::Fwd { pos: cpos, len: 13 };
                        return Some((seq[cpos], 13, false));
                    }
                }
            }
            for &c in &self.rc13_tab[h13] {
                if c != u32::MAX {
                    let end_m = c as usize;
                    if end_m > 13 && end_m <= pos {
                        let mut ok = true;
                        for j in 0..13usize {
                            if (seq[end_m - 1 - j] ^ 3) != seq[pos - 13 + j] {
                                ok = false;
                                break;
                            }
                        }
                        if ok {
                            let pred_p = end_m - 14;
                            self.run = DnaMatchRun::RevComp { pos: pred_p, len: 13 };
                            return Some((seq[pred_p] ^ 3, 13, true));
                        }
                    }
                }
            }
        }
        None
    }

    #[inline(always)]
    fn step(&mut self, base2: u8, pos: usize) {
        if pos >= 18 {
            let k18 = self.kmer28 & ((1u64 << 36) - 1);
            let fh = Self::hash18(k18);
            let fs = &mut self.fwd18_tab[fh];
            fs[1] = fs[0];
            fs[0] = pos as u32;
            if pos > 18 {
                let rc18 = dna_revcomp_kmer(k18, 18);
                let rch = Self::hash18(rc18);
                let rs = &mut self.rc18_tab[rch];
                rs[1] = rs[0];
                rs[0] = pos as u32;
            }
        }
        if pos >= 13 {
            let k13 = self.kmer28 & ((1u64 << 26) - 1);
            let fh = Self::hash13(k13);
            let fs = &mut self.fwd13_tab[fh];
            fs[1] = fs[0];
            fs[0] = pos as u32;
            if pos > 13 {
                let rc13 = dna_revcomp_kmer(k13, 13);
                let rch = Self::hash13(rc13);
                let rs = &mut self.rc13_tab[rch];
                rs[1] = rs[0];
                rs[0] = pos as u32;
            }
        }
        match self.run {
            DnaMatchRun::Fwd { pos: mp, len } => {
                self.run = DnaMatchRun::Fwd {
                    pos: mp + 1,
                    len: (len + 1).min(255),
                };
            }
            DnaMatchRun::RevComp { pos: mp, len } => {
                if mp > 0 {
                    self.run = DnaMatchRun::RevComp {
                        pos: mp - 1,
                        len: (len + 1).min(255),
                    };
                } else {
                    self.run = DnaMatchRun::None;
                }
            }
            DnaMatchRun::None => {}
        }
        self.kmer28 = ((self.kmer28 << 2) | ((base2 & 3) as u64)) & ((1u64 << 56) - 1);
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn predict_dna_bit(
    mdl: &DnaModels,
    kmer: u64,
    codon_ph: usize,
    node: usize,
    st11: u8,
    st12: u8,
    st14: u8,
    mm_info: Option<(u8, usize, bool)>,
    match_hi_ok: bool,
) -> (u32, [i16; 12], Option<usize>, usize, usize, usize, u32) {
    let c2 = (kmer & 15) as usize;
    let c4 = (kmer & 255) as usize;
    let c6 = (kmer & 4095) as usize;
    let c7p = (((kmer & 16_383) as usize) << 2) | codon_ph;
    let c8 = (kmer & 65_535) as usize;
    let c8p = (c8 << 2) | codon_ph;
    let c9 = (kmer & 262_143) as usize;
    let c10 = (kmer & 1_048_575) as usize;

    let p_o2 = mdl.o2[c2][node];
    let p_o4 = mdl.o4[c4][node];
    let p_o6 = mdl.o6[c6][node];
    let p_o7p = mdl.o7_phase[c7p][node];
    let p_o8 = mdl.o8[c8][node];
    let p_o8p = mdl.o8_phase[c8p][node];
    let p_o9 = mdl.o9[c9][node];
    let p_o10 = mdl.o10[c10][node];
    let p_11 = if st11 != 0 {
        mdl.icm_sp[node & 1][st11 as usize]
    } else {
        PROB_INIT
    };
    let p_12 = if st12 != 0 {
        mdl.icm_sp[2 + (node & 1)][st12 as usize]
    } else {
        PROB_INIT
    };
    let p_14 = if st14 != 0 {
        mdl.icm_sp[4 + (node & 1)][st14 as usize]
    } else {
        PROB_INIT
    };

    let (p_mm, mm_idx) = if let Some((pred_b, mlen, is_rc)) = mm_info
        && (node == 0 || match_hi_ok)
    {
        let pbit = if node == 0 {
            ((pred_b >> 1) & 1) as usize
        } else {
            (pred_b & 1) as usize
        };
        let lb = ((mlen.saturating_sub(13)) >> 1).min(15);
        let idx = ((usize::from(is_rc)) << 8) | (lb << 4) | ((node & 3) << 1) | pbit;
        (mdl.mm_probs[idx], Some(idx))
    } else {
        (PROB_INIT, None)
    };

    let st: [i16; 12] = [
        CM8_STRETCH_LUT[p_o2 as usize],
        CM8_STRETCH_LUT[p_o4 as usize],
        CM8_STRETCH_LUT[p_o6 as usize],
        CM8_STRETCH_LUT[p_o7p as usize],
        CM8_STRETCH_LUT[p_o8 as usize],
        CM8_STRETCH_LUT[p_o8p as usize],
        CM8_STRETCH_LUT[p_o9 as usize],
        CM8_STRETCH_LUT[p_o10 as usize],
        CM8_STRETCH_LUT[p_11 as usize],
        CM8_STRETCH_LUT[p_12 as usize],
        CM8_STRETCH_LUT[p_14 as usize],
        CM8_STRETCH_LUT[p_mm as usize],
    ];

    let mm_lk = usize::from(mm_idx.is_some());
    let hi_act = usize::from(st12 != 0 || st14 != 0);
    let mix_ctx = (codon_ph << 7) | ((node & 3) << 5) | ((c2 & 7) << 2) | (hi_act << 1) | mm_lk;
    let mut w = mdl.mix_w_q16[mix_ctx];
    if mm_idx.is_none() {
        w[7] += w[11] >> 1;
        w[11] = 0;
    }
    if st14 == 0 {
        w[9] += w[10];
        w[10] = 0;
    }
    if st12 == 0 {
        w[8] += w[9];
        w[9] = 0;
    }
    if st11 == 0 {
        w[7] += w[8];
        w[8] = 0;
    }
    let mut acc = 0i64;
    for k in 0..12 {
        acc += (st[k] as i64) * (w[k] as i64);
    }
    let lin = ((acc >> 16) as i32).clamp(-2048, 2048);
    let sse_ctx = (codon_ph << 8) | ((node & 3) << 6) | ((mm_lk << 5) | (hi_act << 4) | c2);
    let lg = (lin + 2048) as usize;
    let k1 = (lg >> 7).min(31);
    let f1 = (lg & 127) as u32;
    let p_sse = (((mdl.sse_knots[sse_ctx][k1] as u32) * (128 - f1)
        + (mdl.sse_knots[sse_ctx][k1 + 1] as u32) * f1)
        >> 7)
        .clamp(1, 2047);
    let l_sse = CM8_STRETCH_LUT[p_sse as usize] as i32;
    let l_fin = ((6 * lin + 2 * l_sse + 4) >> 3).clamp(-2048, 2048);
    let p_fin = (CM8_SQUASH_LUT[(l_fin + 2048) as usize] as u32).clamp(1, 2047);
    (p_fin, st, mm_idx, mix_ctx, sse_ctx, k1, f1)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn commit_dna_bit(
    mdl: &mut DnaModels,
    kmer: u64,
    codon_ph: usize,
    node: usize,
    loc11: (usize, usize),
    loc12: (usize, usize),
    loc14: (usize, usize),
    st11: u8,
    st12: u8,
    st14: u8,
    mm_idx: Option<usize>,
    mix_ctx: usize,
    sse_ctx: usize,
    k1: usize,
    f1: u32,
    p_pred: u32,
    st: [i16; 12],
    bit: u8,
) {
    let err = (if bit == 0 { 2048i32 } else { 0i32 }) - (p_pred as i32);
    let row = &mut mdl.mix_w_q16[mix_ctx];
    for k in 0..12 {
        row[k] = (row[k] + div_pow2_unbiased(err * (st[k] as i32), 7)).clamp(-64 << 8, 448 << 8);
    }
    let (pa, pb) = if f1 >= 64 { (k1 + 1, k1) } else { (k1, k1 + 1) };
    MolCm8Models::update_prob(&mut mdl.sse_knots[sse_ctx][pa], bit, 6);
    MolCm8Models::update_prob(&mut mdl.sse_knots[sse_ctx][pb], bit, 8);
    if let Some(mi) = mm_idx {
        MolCm8Models::update_prob(&mut mdl.mm_probs[mi], bit, 5);
    }

    let c2 = (kmer & 15) as usize;
    let c4 = (kmer & 255) as usize;
    let c6 = (kmer & 4095) as usize;
    let c7p = (((kmer & 16_383) as usize) << 2) | codon_ph;
    let c8 = (kmer & 65_535) as usize;
    let c8p = (c8 << 2) | codon_ph;
    let c9 = (kmer & 262_143) as usize;
    let c10 = (kmer & 1_048_575) as usize;
    MolCm8Models::update_prob(&mut mdl.o2[c2][node], bit, 6);
    MolCm8Models::update_prob(&mut mdl.o4[c4][node], bit, 6);
    MolCm8Models::update_prob(&mut mdl.o6[c6][node], bit, 5);
    MolCm8Models::update_prob(&mut mdl.o7_phase[c7p][node], bit, 5);
    MolCm8Models::update_prob(&mut mdl.o8[c8][node], bit, 5);
    MolCm8Models::update_prob(&mut mdl.o8_phase[c8p][node], bit, 5);
    MolCm8Models::update_prob(&mut mdl.o9[c9][node], bit, 4);
    MolCm8Models::update_prob(&mut mdl.o10[c10][node], bit, 4);

    let b = bit as usize;
    if st11 != 0 {
        let sh = ICM_AUTOMATON.adapt_shift[st11 as usize] as u32;
        MolCm8Models::update_prob(&mut mdl.icm_sp[node & 1][st11 as usize], bit, sh);
    }
    if st12 != 0 {
        let sh = ICM_AUTOMATON.adapt_shift[st12 as usize] as u32;
        MolCm8Models::update_prob(&mut mdl.icm_sp[2 + (node & 1)][st12 as usize], bit, sh);
    }
    if st14 != 0 {
        let sh = ICM_AUTOMATON.adapt_shift[st14 as usize] as u32;
        MolCm8Models::update_prob(&mut mdl.icm_sp[4 + (node & 1)][st14 as usize], bit, sh);
    }
    mdl.icm11
        .set_state(loc11, node, ICM_AUTOMATON.next[st11 as usize][b]);
    mdl.icm12
        .set_state(loc12, node, ICM_AUTOMATON.next[st12 as usize][b]);
    mdl.icm14
        .set_state(loc14, node, ICM_AUTOMATON.next[st14 as usize][b]);
}

fn encode_mode1_dna(raw: &[u8], upper: bool) -> (Vec<u8>, usize) {
    let mut seq = Vec::with_capacity(raw.len());
    let mut exc_pos: Vec<u32> = Vec::new();
    let mut exc_val: Vec<u8> = Vec::new();
    for (idx, &b) in raw.iter().enumerate() {
        if let Some(c2) = map_dna_base(b, upper) {
            seq.push(c2);
        } else {
            exc_pos.push(idx as u32);
            exc_val.push(b);
        }
    }

    let mut out = Vec::with_capacity(raw.len() / 4 + 64);
    out.push(u8::from(upper));
    out.extend_from_slice(&(exc_pos.len() as u32).to_le_bytes());
    if !exc_pos.is_empty() {
        let mut raw_exc = Vec::with_capacity(exc_pos.len() * 5);
        let mut prev_p = 0u32;
        for (&p, &v) in exc_pos.iter().zip(exc_val.iter()) {
            let d = p - prev_p;
            prev_p = p + 1;
            raw_exc.extend_from_slice(&d.to_le_bytes());
            raw_exc.push(v);
        }
        let mut emdl: Option<MolCm8Models> = None;
        let mut esctx = Cm8StreamCtx::new_raw_bytes_for_len(raw_exc.len());
        let (epay, _) =
            encode_cm8_wrt8_block_ext(&raw_exc, raw_exc.len(), &mut emdl, &mut esctx, true);
        out.extend_from_slice(&(raw_exc.len() as u32).to_le_bytes());
        out.extend_from_slice(&(epay.len() as u32).to_le_bytes());
        out.extend_from_slice(&epay);
    }

    let mut mdl = DnaModels::new();
    let mut dctx = DnaDualStrandCtx::new();
    let mut rc = RangeEncoder::with_capacity(seq.len() / 4 + 64);
    let mut rc_hits = 0usize;

    for (pos, &base2) in seq.iter().enumerate() {
        let mm_info = dctx.query(&seq, pos);
        let kmer = dctx.kmer28;
        let codon_ph = pos % 3;
        let c11 = ((kmer & ((1u64 << 22) - 1)) << 2) | (codon_ph as u64);
        let c12 = ((kmer & ((1u64 << 24) - 1)) << 2) | (codon_ph as u64);
        let c14 = kmer & ((1u64 << 28) - 1);
        let loc11 = mdl.icm11.lookup_or_alloc(c11);
        let loc12 = mdl.icm12.lookup_or_alloc(c12);
        let loc14 = mdl.icm14.lookup_or_alloc(c14);

        let b_hi = (base2 >> 1) & 1;
        let b_lo = base2 & 1;

        let st11_0 = mdl.icm11.get_state(loc11, 0);
        let st12_0 = mdl.icm12.get_state(loc12, 0);
        let st14_0 = mdl.icm14.get_state(loc14, 0);
        let (p0, s0, mmi0, mc0, sc0, k1_0, f1_0) = predict_dna_bit(
            &mdl, kmer, codon_ph, 0, st11_0, st12_0, st14_0, mm_info, true,
        );
        rc.encode_bit_prob(p0, b_hi);
        commit_dna_bit(
            &mut mdl, kmer, codon_ph, 0, loc11, loc12, loc14, st11_0, st12_0, st14_0, mmi0, mc0,
            sc0, k1_0, f1_0, p0, s0, b_hi,
        );

        let match_hi_ok = mm_info.is_some_and(|(pb, _, _)| ((pb >> 1) & 1) == b_hi);
        let node1 = 1 + (b_hi as usize);
        let st11_1 = mdl.icm11.get_state(loc11, node1);
        let st12_1 = mdl.icm12.get_state(loc12, node1);
        let st14_1 = mdl.icm14.get_state(loc14, node1);
        let (p1, s1, mmi1, mc1, sc1, k1_1, f1_1) = predict_dna_bit(
            &mdl,
            kmer,
            codon_ph,
            node1,
            st11_1,
            st12_1,
            st14_1,
            mm_info,
            match_hi_ok,
        );
        rc.encode_bit_prob(p1, b_lo);
        commit_dna_bit(
            &mut mdl, kmer, codon_ph, node1, loc11, loc12, loc14, st11_1, st12_1, st14_1, mmi1,
            mc1, sc1, k1_1, f1_1, p1, s1, b_lo,
        );

        if mm_info.is_some_and(|(pb, _, _)| pb == base2) {
            rc_hits += 1;
        } else {
            dctx.run = DnaMatchRun::None;
        }
        dctx.step(base2, pos);
    }

    let pay = rc.finish();
    out.extend_from_slice(&(pay.len() as u32).to_le_bytes());
    out.extend_from_slice(&pay);
    (out, rc_hits)
}

fn decode_mode1_dna(payload: &[u8], total_raw: usize) -> Result<Vec<u8>, &'static str> {
    if payload.len() < 9 {
        return Err("Truncated MLT1 Mode 1 header");
    }
    let upper = payload[0] != 0;
    let n_exc = u32::from_le_bytes(payload[1..5].try_into().unwrap()) as usize;
    let mut cur = 5usize;
    let mut exc_list: Vec<(usize, u8)> = Vec::with_capacity(n_exc);
    if n_exc > 0 {
        if cur + 8 > payload.len() {
            return Err("Truncated MLT1 Mode 1 exception header");
        }
        let raw_exc_len = u32::from_le_bytes(payload[cur..cur + 4].try_into().unwrap()) as usize;
        let epay_len = u32::from_le_bytes(payload[cur + 4..cur + 8].try_into().unwrap()) as usize;
        cur += 8;
        if cur + epay_len > payload.len() || raw_exc_len != n_exc * 5 {
            return Err("Corrupt MLT1 Mode 1 exception stream");
        }
        let mut emdl = MolCm8Models::new_for_raw_len_ext(raw_exc_len, true);
        let mut esctx = Cm8StreamCtx::new_raw_bytes_for_len(raw_exc_len);
        let dec_exc = decode_cm8_wrt8_block(
            &payload[cur..cur + epay_len],
            raw_exc_len,
            &mut emdl,
            &mut esctx,
        )?;
        cur += epay_len;
        let mut prev_p = 0u32;
        for chunk in dec_exc.chunks_exact(5) {
            let d = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            let p = prev_p.wrapping_add(d);
            prev_p = p.wrapping_add(1);
            exc_list.push((p as usize, chunk[4]));
        }
    }
    if n_exc > total_raw || cur + 4 > payload.len() {
        return Err("Invalid MLT1 Mode 1 DNA length");
    }
    let seq_len = total_raw - n_exc;
    let dpay_len = u32::from_le_bytes(payload[cur..cur + 4].try_into().unwrap()) as usize;
    cur += 4;
    if cur + dpay_len > payload.len() {
        return Err("Truncated MLT1 Mode 1 DNA payload");
    }

    let mut mdl = DnaModels::new();
    let mut dctx = DnaDualStrandCtx::new();
    let mut rc = RangeDecoder::new(&payload[cur..cur + dpay_len]);
    let mut seq = Vec::with_capacity(seq_len);

    for pos in 0..seq_len {
        let mm_info = dctx.query(&seq, pos);
        let kmer = dctx.kmer28;
        let codon_ph = pos % 3;
        let c11 = ((kmer & ((1u64 << 22) - 1)) << 2) | (codon_ph as u64);
        let c12 = ((kmer & ((1u64 << 24) - 1)) << 2) | (codon_ph as u64);
        let c14 = kmer & ((1u64 << 28) - 1);
        let loc11 = mdl.icm11.lookup_or_alloc(c11);
        let loc12 = mdl.icm12.lookup_or_alloc(c12);
        let loc14 = mdl.icm14.lookup_or_alloc(c14);

        let st11_0 = mdl.icm11.get_state(loc11, 0);
        let st12_0 = mdl.icm12.get_state(loc12, 0);
        let st14_0 = mdl.icm14.get_state(loc14, 0);
        let (p0, s0, mmi0, mc0, sc0, k1_0, f1_0) = predict_dna_bit(
            &mdl, kmer, codon_ph, 0, st11_0, st12_0, st14_0, mm_info, true,
        );
        let b_hi = rc.decode_bit_prob(p0);
        commit_dna_bit(
            &mut mdl, kmer, codon_ph, 0, loc11, loc12, loc14, st11_0, st12_0, st14_0, mmi0, mc0,
            sc0, k1_0, f1_0, p0, s0, b_hi,
        );

        let match_hi_ok = mm_info.is_some_and(|(pb, _, _)| ((pb >> 1) & 1) == b_hi);
        let node1 = 1 + (b_hi as usize);
        let st11_1 = mdl.icm11.get_state(loc11, node1);
        let st12_1 = mdl.icm12.get_state(loc12, node1);
        let st14_1 = mdl.icm14.get_state(loc14, node1);
        let (p1, s1, mmi1, mc1, sc1, k1_1, f1_1) = predict_dna_bit(
            &mdl,
            kmer,
            codon_ph,
            node1,
            st11_1,
            st12_1,
            st14_1,
            mm_info,
            match_hi_ok,
        );
        let b_lo = rc.decode_bit_prob(p1);
        commit_dna_bit(
            &mut mdl, kmer, codon_ph, node1, loc11, loc12, loc14, st11_1, st12_1, st14_1, mmi1,
            mc1, sc1, k1_1, f1_1, p1, s1, b_lo,
        );

        let base2 = (b_hi << 1) | b_lo;
        if !mm_info.is_some_and(|(pb, _, _)| pb == base2) {
            dctx.run = DnaMatchRun::None;
        }
        seq.push(base2);
        dctx.step(base2, pos);
    }

    let mut out = Vec::with_capacity(total_raw);
    let mut s_idx = 0usize;
    let mut e_idx = 0usize;
    for idx in 0..total_raw {
        if e_idx < exc_list.len() && exc_list[e_idx].0 == idx {
            out.push(exc_list[e_idx].1);
            e_idx += 1;
        } else {
            out.push(unmap_dna_base(seq[s_idx], upper));
            s_idx += 1;
        }
    }
    Ok(out)
}

// ============================================================================
// Mode 2: Blind 2D Raster Codec (`Submode 2A` 1-Bit Fax CM + `Submode 2B` LOCO-I MED)
// ============================================================================

fn detect_bilevel_1bit_width(sample: &[u8]) -> Option<usize> {
    if sample.len() < 4096 {
        return None;
    }
    let mut bw = 0usize;
    for &b in sample {
        if b == 0x00 || b == 0xFF {
            bw += 1;
        }
    }
    if bw * 100 < sample.len() * 72 {
        return None;
    }
    let probe = &sample[..sample.len().min(65_536)];
    let mut best_w = 0usize;
    let mut best_eq = 0usize;
    let mut sum_eq = 0usize;
    let mut cnt_w = 0usize;
    for w in 16..=512usize {
        if w * 4 > probe.len() {
            break;
        }
        let mut eq = 0usize;
        for i in w..probe.len() {
            // Weight non-zero matches heavily so blank margins don't dominate
            if probe[i] == probe[i - w] {
                eq += if probe[i] == 0 { 1 } else { 8 };
            } else {
                let x = probe[i] ^ probe[i - w];
                if x.count_ones() <= 2 {
                    eq += 3;
                }
            }
        }
        sum_eq += eq;
        cnt_w += 1;
        if eq > best_eq {
            best_eq = eq;
            best_w = w;
        }
    }
    if cnt_w > 0 && best_w >= 16 && best_eq * cnt_w > sum_eq * 12 / 10 {
        Some(best_w)
    } else {
        None
    }
}

#[inline(always)]
fn get_bit_2d(buf: &[u8], row: isize, bx: isize, w_bits: isize) -> u32 {
    if row < 0 || bx < 0 || bx >= w_bits {
        return 0;
    }
    let bit_idx = (row as usize) * (w_bits as usize) + (bx as usize);
    let byte_idx = bit_idx >> 3;
    if byte_idx >= buf.len() {
        return 0;
    }
    ((buf[byte_idx] >> (7 - (bit_idx & 7))) & 1) as u32
}

fn encode_mode2a_bilevel_1bit(raw: &[u8], w_bytes: usize) -> Vec<u8> {
    let w_bits = (w_bytes * 8) as isize;
    let total_bits = raw.len() * 8;
    let mut direct16 = vec![PROB_INIT; 65_536];
    let mut direct14_col = vec![PROB_INIT; 16_384 * 8];
    let mut icm_wide = IcmTable2Way::new(20);
    let mut icm_vwide = IcmTable2Way::new(20);
    let mut icm_sp = [ICM_AUTOMATON.init_prob_q11; 2];
    let mut mix_w = vec![[18 << 8, 16 << 8, 28 << 8, 34 << 8]; 256];
    let mut rc = RangeEncoder::with_capacity(raw.len() / 8 + 64);

    for bit_idx in 0..total_bits {
        let row = (bit_idx / (w_bytes * 8)) as isize;
        let bx = (bit_idx % (w_bytes * 8)) as isize;
        let b_cur = ((raw[bit_idx >> 3] >> (7 - (bit_idx & 7))) & 1) as u8;

        let l1 = get_bit_2d(raw, row, bx - 1, w_bits);
        let l2 = get_bit_2d(raw, row, bx - 2, w_bits);
        let l3 = get_bit_2d(raw, row, bx - 3, w_bits);
        let l4 = get_bit_2d(raw, row, bx - 4, w_bits);
        let n_m2 = get_bit_2d(raw, row - 1, bx - 2, w_bits);
        let n_m1 = get_bit_2d(raw, row - 1, bx - 1, w_bits);
        let n_0 = get_bit_2d(raw, row - 1, bx, w_bits);
        let n_p1 = get_bit_2d(raw, row - 1, bx + 1, w_bits);
        let n_p2 = get_bit_2d(raw, row - 1, bx + 2, w_bits);
        let nn_m2 = get_bit_2d(raw, row - 2, bx - 2, w_bits);
        let nn_m1 = get_bit_2d(raw, row - 2, bx - 1, w_bits);
        let nn_0 = get_bit_2d(raw, row - 2, bx, w_bits);
        let nn_p1 = get_bit_2d(raw, row - 2, bx + 1, w_bits);
        let nn_p2 = get_bit_2d(raw, row - 2, bx + 2, w_bits);
        let n3_m1 = get_bit_2d(raw, row - 3, bx - 1, w_bits);
        let n3_0 = get_bit_2d(raw, row - 3, bx, w_bits);

        let c16 = (l1
            | (l2 << 1)
            | (l3 << 2)
            | (l4 << 3)
            | (n_m2 << 4)
            | (n_m1 << 5)
            | (n_0 << 6)
            | (n_p1 << 7)
            | (n_p2 << 8)
            | (nn_m2 << 9)
            | (nn_m1 << 10)
            | (nn_0 << 11)
            | (nn_p1 << 12)
            | (nn_p2 << 13)
            | (n3_m1 << 14)
            | (n3_0 << 15)) as usize;
        let bphase = (bx as usize) & 7;
        let c14_col = ((c16 & 0x3FFF) << 3) | bphase;

        let l5 = get_bit_2d(raw, row, bx - 5, w_bits);
        let l6 = get_bit_2d(raw, row, bx - 6, w_bits);
        let n_m3 = get_bit_2d(raw, row - 1, bx - 3, w_bits);
        let n_p3 = get_bit_2d(raw, row - 1, bx + 3, w_bits);
        let n3_p1 = get_bit_2d(raw, row - 3, bx + 1, w_bits);
        let n4_0 = get_bit_2d(raw, row - 4, bx, w_bits);

        let h_wide = ((c16 as u64)
            | ((l5 as u64) << 16)
            | ((l6 as u64) << 17)
            | ((n_m3 as u64) << 18)
            | ((n_p3 as u64) << 19)
            | ((n3_p1 as u64) << 20)
            | ((n4_0 as u64) << 21))
            .wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let h_vwide = h_wide
            ^ (((get_bit_2d(raw, row, bx - 7, w_bits)
                | (get_bit_2d(raw, row, bx - 8, w_bits) << 1)
                | (get_bit_2d(raw, row - 4, bx - 1, w_bits) << 2)
                | (get_bit_2d(raw, row - 4, bx + 1, w_bits) << 3)) as u64)
                .wrapping_mul(0xBF58_476D_1CE4_E5B9))
            ^ ((bphase as u64) << 41);

        let loc_w = icm_wide.lookup_or_alloc(h_wide);
        let loc_vw = icm_vwide.lookup_or_alloc(h_vwide);
        let st_w = icm_wide.get_state(loc_w, 0);
        let st_vw = icm_vwide.get_state(loc_vw, 0);

        let p0 = direct16[c16];
        let p1 = direct14_col[c14_col];
        let p2 = if st_w != 0 { icm_sp[0][st_w as usize] } else { PROB_INIT };
        let p3 = if st_vw != 0 { icm_sp[1][st_vw as usize] } else { PROB_INIT };
        let st_l = [
            CM8_STRETCH_LUT[p0 as usize],
            CM8_STRETCH_LUT[p1 as usize],
            CM8_STRETCH_LUT[p2 as usize],
            CM8_STRETCH_LUT[p3 as usize],
        ];
        let mctx = (((l1 | (n_0 << 1) | (n_m1 << 2) | (n_p1 << 3)) as usize) << 4)
            | (usize::from(st_vw != 0) << 3)
            | bphase;
        let mut mw = mix_w[mctx];
        if st_vw == 0 {
            mw[2] += mw[3];
            mw[3] = 0;
        }
        if st_w == 0 {
            mw[0] += mw[2];
            mw[2] = 0;
        }
        let acc = (st_l[0] as i64) * (mw[0] as i64)
            + (st_l[1] as i64) * (mw[1] as i64)
            + (st_l[2] as i64) * (mw[2] as i64)
            + (st_l[3] as i64) * (mw[3] as i64);
        let l_fin = ((acc >> 16) as i32).clamp(-2048, 2048);
        let p_fin = (CM8_SQUASH_LUT[(l_fin + 2048) as usize] as u32).clamp(1, 2047);
        rc.encode_bit_prob(p_fin, b_cur);

        let err = (if b_cur == 0 { 2048i32 } else { 0i32 }) - (p_fin as i32);
        for k in 0..4 {
            mix_w[mctx][k] =
                (mix_w[mctx][k] + div_pow2_unbiased(err * (st_l[k] as i32), 7)).clamp(-64 << 8, 448 << 8);
        }
        MolCm8Models::update_prob(&mut direct16[c16], b_cur, 5);
        MolCm8Models::update_prob(&mut direct14_col[c14_col], b_cur, 5);
        if st_w != 0 {
            let sh = ICM_AUTOMATON.adapt_shift[st_w as usize] as u32;
            MolCm8Models::update_prob(&mut icm_sp[0][st_w as usize], b_cur, sh);
        }
        if st_vw != 0 {
            let sh = ICM_AUTOMATON.adapt_shift[st_vw as usize] as u32;
            MolCm8Models::update_prob(&mut icm_sp[1][st_vw as usize], b_cur, sh);
        }
        icm_wide.set_state(loc_w, 0, ICM_AUTOMATON.next[st_w as usize][b_cur as usize]);
        icm_vwide.set_state(loc_vw, 0, ICM_AUTOMATON.next[st_vw as usize][b_cur as usize]);
    }

    let pay = rc.finish();
    let mut out = Vec::with_capacity(7 + pay.len());
    out.push(RASTER_SUB_BILEVEL_1BIT);
    out.extend_from_slice(&(w_bytes as u16).to_le_bytes());
    out.extend_from_slice(&(pay.len() as u32).to_le_bytes());
    out.extend_from_slice(&pay);
    out
}

fn decode_mode2a_bilevel_1bit(payload: &[u8], total_raw: usize) -> Result<Vec<u8>, &'static str> {
    if payload.len() < 7 {
        return Err("Truncated MLT1 Mode 2A header");
    }
    let w_bytes = u16::from_le_bytes([payload[1], payload[2]]) as usize;
    let pay_len = u32::from_le_bytes([payload[3], payload[4], payload[5], payload[6]]) as usize;
    if w_bytes == 0 || 7 + pay_len > payload.len() {
        return Err("Invalid MLT1 Mode 2A payload");
    }
    let w_bits = (w_bytes * 8) as isize;
    let total_bits = total_raw * 8;
    let mut out = vec![0u8; total_raw];
    let mut direct16 = vec![PROB_INIT; 65_536];
    let mut direct14_col = vec![PROB_INIT; 16_384 * 8];
    let mut icm_wide = IcmTable2Way::new(20);
    let mut icm_vwide = IcmTable2Way::new(20);
    let mut icm_sp = [ICM_AUTOMATON.init_prob_q11; 2];
    let mut mix_w = vec![[18 << 8, 16 << 8, 28 << 8, 34 << 8]; 256];
    let mut rc = RangeDecoder::new(&payload[7..7 + pay_len]);

    for bit_idx in 0..total_bits {
        let row = (bit_idx / (w_bytes * 8)) as isize;
        let bx = (bit_idx % (w_bytes * 8)) as isize;

        let l1 = get_bit_2d(&out, row, bx - 1, w_bits);
        let l2 = get_bit_2d(&out, row, bx - 2, w_bits);
        let l3 = get_bit_2d(&out, row, bx - 3, w_bits);
        let l4 = get_bit_2d(&out, row, bx - 4, w_bits);
        let n_m2 = get_bit_2d(&out, row - 1, bx - 2, w_bits);
        let n_m1 = get_bit_2d(&out, row - 1, bx - 1, w_bits);
        let n_0 = get_bit_2d(&out, row - 1, bx, w_bits);
        let n_p1 = get_bit_2d(&out, row - 1, bx + 1, w_bits);
        let n_p2 = get_bit_2d(&out, row - 1, bx + 2, w_bits);
        let nn_m2 = get_bit_2d(&out, row - 2, bx - 2, w_bits);
        let nn_m1 = get_bit_2d(&out, row - 2, bx - 1, w_bits);
        let nn_0 = get_bit_2d(&out, row - 2, bx, w_bits);
        let nn_p1 = get_bit_2d(&out, row - 2, bx + 1, w_bits);
        let nn_p2 = get_bit_2d(&out, row - 2, bx + 2, w_bits);
        let n3_m1 = get_bit_2d(&out, row - 3, bx - 1, w_bits);
        let n3_0 = get_bit_2d(&out, row - 3, bx, w_bits);

        let c16 = (l1
            | (l2 << 1)
            | (l3 << 2)
            | (l4 << 3)
            | (n_m2 << 4)
            | (n_m1 << 5)
            | (n_0 << 6)
            | (n_p1 << 7)
            | (n_p2 << 8)
            | (nn_m2 << 9)
            | (nn_m1 << 10)
            | (nn_0 << 11)
            | (nn_p1 << 12)
            | (nn_p2 << 13)
            | (n3_m1 << 14)
            | (n3_0 << 15)) as usize;
        let bphase = (bx as usize) & 7;
        let c14_col = ((c16 & 0x3FFF) << 3) | bphase;

        let l5 = get_bit_2d(&out, row, bx - 5, w_bits);
        let l6 = get_bit_2d(&out, row, bx - 6, w_bits);
        let n_m3 = get_bit_2d(&out, row - 1, bx - 3, w_bits);
        let n_p3 = get_bit_2d(&out, row - 1, bx + 3, w_bits);
        let n3_p1 = get_bit_2d(&out, row - 3, bx + 1, w_bits);
        let n4_0 = get_bit_2d(&out, row - 4, bx, w_bits);

        let h_wide = ((c16 as u64)
            | ((l5 as u64) << 16)
            | ((l6 as u64) << 17)
            | ((n_m3 as u64) << 18)
            | ((n_p3 as u64) << 19)
            | ((n3_p1 as u64) << 20)
            | ((n4_0 as u64) << 21))
            .wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let h_vwide = h_wide
            ^ (((get_bit_2d(&out, row, bx - 7, w_bits)
                | (get_bit_2d(&out, row, bx - 8, w_bits) << 1)
                | (get_bit_2d(&out, row - 4, bx - 1, w_bits) << 2)
                | (get_bit_2d(&out, row - 4, bx + 1, w_bits) << 3)) as u64)
                .wrapping_mul(0xBF58_476D_1CE4_E5B9))
            ^ ((bphase as u64) << 41);

        let loc_w = icm_wide.lookup_or_alloc(h_wide);
        let loc_vw = icm_vwide.lookup_or_alloc(h_vwide);
        let st_w = icm_wide.get_state(loc_w, 0);
        let st_vw = icm_vwide.get_state(loc_vw, 0);

        let p0 = direct16[c16];
        let p1 = direct14_col[c14_col];
        let p2 = if st_w != 0 { icm_sp[0][st_w as usize] } else { PROB_INIT };
        let p3 = if st_vw != 0 { icm_sp[1][st_vw as usize] } else { PROB_INIT };
        let st_l = [
            CM8_STRETCH_LUT[p0 as usize],
            CM8_STRETCH_LUT[p1 as usize],
            CM8_STRETCH_LUT[p2 as usize],
            CM8_STRETCH_LUT[p3 as usize],
        ];
        let mctx = (((l1 | (n_0 << 1) | (n_m1 << 2) | (n_p1 << 3)) as usize) << 4)
            | (usize::from(st_vw != 0) << 3)
            | bphase;
        let mut mw = mix_w[mctx];
        if st_vw == 0 {
            mw[2] += mw[3];
            mw[3] = 0;
        }
        if st_w == 0 {
            mw[0] += mw[2];
            mw[2] = 0;
        }
        let acc = (st_l[0] as i64) * (mw[0] as i64)
            + (st_l[1] as i64) * (mw[1] as i64)
            + (st_l[2] as i64) * (mw[2] as i64)
            + (st_l[3] as i64) * (mw[3] as i64);
        let l_fin = ((acc >> 16) as i32).clamp(-2048, 2048);
        let p_fin = (CM8_SQUASH_LUT[(l_fin + 2048) as usize] as u32).clamp(1, 2047);
        let b_cur = rc.decode_bit_prob(p_fin);
        if b_cur != 0 {
            out[bit_idx >> 3] |= 1u8 << (7 - (bit_idx & 7));
        }

        let err = (if b_cur == 0 { 2048i32 } else { 0i32 }) - (p_fin as i32);
        for k in 0..4 {
            mix_w[mctx][k] =
                (mix_w[mctx][k] + div_pow2_unbiased(err * (st_l[k] as i32), 7)).clamp(-64 << 8, 448 << 8);
        }
        MolCm8Models::update_prob(&mut direct16[c16], b_cur, 5);
        MolCm8Models::update_prob(&mut direct14_col[c14_col], b_cur, 5);
        if st_w != 0 {
            let sh = ICM_AUTOMATON.adapt_shift[st_w as usize] as u32;
            MolCm8Models::update_prob(&mut icm_sp[0][st_w as usize], b_cur, sh);
        }
        if st_vw != 0 {
            let sh = ICM_AUTOMATON.adapt_shift[st_vw as usize] as u32;
            MolCm8Models::update_prob(&mut icm_sp[1][st_vw as usize], b_cur, sh);
        }
        icm_wide.set_state(loc_w, 0, ICM_AUTOMATON.next[st_w as usize][b_cur as usize]);
        icm_vwide.set_state(loc_vw, 0, ICM_AUTOMATON.next[st_vw as usize][b_cur as usize]);
    }
    Ok(out)
}

#[inline(always)]
fn zz16_encode(d: i16) -> u16 {
    ((d as u16) << 1) ^ ((d >> 15) as u16)
}

#[inline(always)]
fn zz16_decode(z: u16) -> i16 {
    ((z >> 1) ^ 0u16.wrapping_sub(z & 1)) as i16
}

#[inline(always)]
fn zz8_encode(d: i8) -> u8 {
    ((d as u8) << 1) ^ ((d >> 7) as u8)
}

#[inline(always)]
fn zz8_decode(z: u8) -> i8 {
    ((z >> 1) ^ 0u8.wrapping_sub(z & 1)) as i8
}

#[inline(always)]
fn quant_grad9(d: i32, scale_sh: u32) -> usize {
    let s = d >> scale_sh;
    if s <= -32 {
        0
    } else if s <= -8 {
        1
    } else if s <= -3 {
        2
    } else if s < 0 {
        3
    } else if s == 0 {
        4
    } else if s <= 3 {
        5
    } else if s <= 8 {
        6
    } else if s <= 32 {
        7
    } else {
        8
    }
}

/// Blindly detects 2D grayscale (`8`-bit or `16`-bit LE/BE) rasters by checking row-width
/// autocorrelation + exact `LOCO-I` `MED` `Order-0` bit gain over both raw and `1D` delta!
fn detect_med2d_raster(raw: &[u8]) -> Option<(u8, usize)> {
    if raw.len() < 16_384 {
        return None;
    }
    let start = (raw.len() / 4) & !1usize;
    let slen = raw.len().saturating_sub(start).min(131_072) & !1usize;
    if slen < 16_384 {
        return None;
    }
    let sample = &raw[start..start + slen];

    // Skip obvious ASCII prose/code:
    let mut ascii_word = 0usize;
    for &b in &sample[..4096] {
        if b.is_ascii_alphabetic() || b == b' ' {
            ascii_word += 1;
        }
    }
    if ascii_word * 100 > 4096 * 62 {
        return None;
    }

    let raw_h0 = estimate_order0_bits_q8(sample);
    let mut d1_buf = vec![0u8; sample.len()];
    for i in 1..sample.len() {
        d1_buf[i] = sample[i].wrapping_sub(sample[i - 1]);
    }
    let d1_h0 = estimate_order0_bits_q8(&d1_buf);

    // 1. Probe 16-bit (LE and BE) pixel grids:
    let n_px16 = sample.len() / 2;
    let mut px_le = vec![0u16; n_px16];
    let mut px_be = vec![0u16; n_px16];
    for i in 0..n_px16 {
        px_le[i] = u16::from_le_bytes([sample[2 * i], sample[2 * i + 1]]);
        px_be[i] = u16::from_be_bytes([sample[2 * i], sample[2 * i + 1]]);
    }

    let mut best_sub = 0u8;
    let mut best_w = 0usize;
    let mut best_h0 = raw_h0.min(d1_h0);

    for (sub_id, px) in [(RASTER_SUB_MED_U16_LE, &px_le), (RASTER_SUB_MED_U16_BE, &px_be)] {
        // 1D 16-bit baseline:
        let mut d16_hi = vec![0u8; n_px16];
        let mut d16_lo = vec![0u8; n_px16];
        for i in 1..n_px16 {
            let z = zz16_encode(px[i].wrapping_sub(px[i - 1]) as i16);
            d16_hi[i] = (z >> 8) as u8;
            d16_lo[i] = (z & 0xFF) as u8;
        }
        let h0_1d16 = estimate_order0_bits_q8(&d16_hi) + estimate_order0_bits_q8(&d16_lo);

        // Coarse + exact divisor width candidates in 64..=4096:
        let mut cand_widths: Vec<usize> = Vec::with_capacity(64);
        let total_px = raw.len() / 2;
        for w in 64..=4096usize {
            if total_px.is_multiple_of(w) || w.is_power_of_two() || w % 64 == 0 || w % 100 == 0 {
                cand_widths.push(w);
            }
        }
        // Also find top-3 pixel autocorrelation lags in 64..=2500 (normalized per sample!):
        let probe_px = n_px16.min(16_384);
        let mut top_lags = [(u64::MAX, 0usize); 3];
        for w in 64..=2500usize {
            if w * 3 >= probe_px {
                break;
            }
            let mut sad = 0u64;
            let mut cnt = 0u64;
            let mut k = w;
            while k < probe_px {
                sad += (px[k] as i32 - px[k - w] as i32).unsigned_abs() as u64;
                cnt += 1;
                k += 4;
            }
            let mean_sad = (sad << 8) / cnt.max(1);
            if mean_sad < top_lags[2].0 {
                top_lags[2] = (mean_sad, w);
                top_lags.sort_by(|a, b| a.0.cmp(&b.0));
            }
        }
        for &(_, lw) in &top_lags {
            if lw >= 64 && !cand_widths.contains(&lw) {
                cand_widths.push(lw);
            }
        }

        for w in cand_widths {
            if w * 4 >= n_px16 {
                continue;
            }
            for i in (w + 1)..n_px16 {
                let pred = loco_i_med_pred_u16(px[i - 1], px[i - w], px[i - w - 1]);
                let z = zz16_encode(px[i].wrapping_sub(pred) as i16);
                d16_hi[i] = (z >> 8) as u8;
                d16_lo[i] = (z & 0xFF) as u8;
            }
            let h0_2d = estimate_order0_bits_q8(&d16_hi[w + 1..])
                + estimate_order0_bits_q8(&d16_lo[w + 1..]);
            let scaled_2d = h0_2d * (n_px16 as u64) / ((n_px16 - w - 1) as u64);
            // Require genuine 2D gain over BOTH raw/1D-byte AND 1D-16bit:
            if scaled_2d + ((sample.len() as u64) * 24) < h0_1d16 && scaled_2d < best_h0 {
                best_h0 = scaled_2d;
                best_sub = sub_id;
                best_w = w;
            }
        }
    }

    // 2. Also probe 8-bit 2D rasters (1 byte/pixel, normalized SAD!):
    let probe8 = sample.len().min(32_768);
    let mut best_w8 = 0usize;
    let mut best_sad8 = u64::MAX;
    for w in 64..=2048usize {
        if w * 4 >= probe8 {
            break;
        }
        let mut sad = 0u64;
        let mut cnt = 0u64;
        let mut k = w;
        while k < probe8 {
            sad += (sample[k] as i32 - sample[k - w] as i32).unsigned_abs() as u64;
            cnt += 1;
            k += 4;
        }
        let mean_sad = (sad << 8) / cnt.max(1);
        if mean_sad < best_sad8 {
            best_sad8 = mean_sad;
            best_w8 = w;
        }
    }
    if best_w8 >= 64 && best_w8 * 4 < sample.len() {
        let mut med8 = vec![0u8; sample.len()];
        for i in (best_w8 + 1)..sample.len() {
            let pred = loco_i_med_pred_u8(sample[i - 1], sample[i - best_w8], sample[i - best_w8 - 1]);
            med8[i] = zz8_encode(sample[i].wrapping_sub(pred) as i8);
        }
        let h0_m8 = estimate_order0_bits_q8(&med8[best_w8 + 1..]) * (sample.len() as u64)
            / ((sample.len() - best_w8 - 1) as u64);
        if h0_m8 + ((sample.len() as u64) * 48) < d1_h0 && h0_m8 < best_h0 {
            best_sub = RASTER_SUB_MED_U8;
            best_w = best_w8;
        }
    }

    if best_sub != 0 && best_w >= 64 {
        Some((best_sub, best_w))
    } else {
        None
    }
}

#[inline(always)]
fn hb16_class(z: u16) -> usize {
    if z == 0 {
        0
    } else {
        (16 - z.leading_zeros()) as usize // z=1 -> 1 (0 extra bits), z=2..3 -> 2 (1 extra bit), z=32768..65535 -> 16 (15 extra bits)
    }
}

fn encode_mode2b_med_u16(raw: &[u8], w_px: usize, is_be: bool) -> Vec<u8> {
    let n_px = raw.len() / 2;
    let odd_tail = raw.len() & 1;
    let mut px = Vec::with_capacity(n_px);
    for i in 0..n_px {
        let v = if is_be {
            u16::from_be_bytes([raw[2 * i], raw[2 * i + 1]])
        } else {
            u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]])
        };
        px.push(v);
    }

    let mut bias_sum = vec![0i32; 729];
    let mut bias_cnt = vec![0u16; 729];
    let mut hb_probs = vec![[PROB_INIT; 32]; 729 * 16];
    let mut top_mant = vec![[PROB_INIT; 16]; 32 * 17];
    let mut low_bit_p = vec![PROB_INIT; 32 * 64];
    let mut hb_row = vec![0u8; n_px.max(1)];
    let mut rc = RangeEncoder::with_capacity(raw.len() / 2 + 64);

    for i in 0..n_px {
        let row = i / w_px;
        let col = i % w_px;
        let w = if col > 0 { px[i - 1] } else { if row > 0 { px[i - w_px] } else { 0 } };
        let n = if row > 0 { px[i - w_px] } else { w };
        let nw = if row > 0 && col > 0 { px[i - w_px - 1] } else { w };
        let ne = if row > 0 && col + 1 < w_px { px[i - w_px + 1] } else { n };

        let g1 = quant_grad9((w as i32) - (nw as i32), 2);
        let g2 = quant_grad9((nw as i32) - (n as i32), 2);
        let g3 = quant_grad9((n as i32) - (ne as i32), 2);
        let g_ctx = g1 * 81 + g2 * 9 + g3;

        let med = loco_i_med_pred_u16(w, n, nw);
        let cnt = bias_cnt[g_ctx] as i32;
        let bias = if cnt >= 4 {
            bias_sum[g_ctx] / cnt
        } else {
            0
        };
        let pred = ((med as i32) + bias).clamp(0, 65_535) as u16;
        let diff = px[i].wrapping_sub(pred) as i16;
        let z = zz16_encode(diff);
        let hb = hb16_class(z);
        hb_row[i] = hb.min(15) as u8;

        let p_hb = if col > 0 { hb_row[i - 1] as usize } else { 0 };
        let n_hb = if row > 0 { hb_row[i - w_px] as usize } else { p_hb };
        let act_bkt = ((p_hb + n_hb) >> 1).min(15);
        let h_ctx = g_ctx * 16 + act_bkt;
        if hb == 0 {
            rc.encode_bit(&mut hb_probs[h_ctx][0], 1);
        } else {
            rc.encode_bit(&mut hb_probs[h_ctx][0], 0);
            rc.encode_tree(&mut hb_probs[h_ctx][16..32], 4, (hb - 1) as u32);
            let extra = hb - 1;
            if extra > 0 {
                let rem = (z as u32) & ((1u32 << extra) - 1);
                let g_coarse = (g1 * 3 + g2 / 3).min(31);
                let top_b = extra.min(4);
                let top_v = rem >> (extra - top_b);
                rc.encode_tree(&mut top_mant[g_coarse * 17 + hb], top_b as u32, top_v);
                let left = extra - top_b;
                for bpos in (0..left).rev() {
                    let bit = ((rem >> bpos) & 1) as u8;
                    rc.encode_bit(
                        &mut low_bit_p[g_coarse * 64 + ((hb & 3) << 4) + (bpos & 15)],
                        bit,
                    );
                }
            }
        }

        if (-4096..=4096).contains(&(diff as i32)) {
            bias_sum[g_ctx] += diff as i32;
            bias_cnt[g_ctx] += 1;
            if bias_cnt[g_ctx] >= 128 {
                bias_sum[g_ctx] >>= 1;
                bias_cnt[g_ctx] >>= 1;
            }
        }
    }

    let pay = rc.finish();
    let mut out = Vec::with_capacity(9 + pay.len());
    out.push(if is_be {
        RASTER_SUB_MED_U16_BE
    } else {
        RASTER_SUB_MED_U16_LE
    });
    out.extend_from_slice(&(w_px as u16).to_le_bytes());
    out.push(if odd_tail == 1 { raw[raw.len() - 1] } else { 0 });
    out.extend_from_slice(&(pay.len() as u32).to_le_bytes());
    out.extend_from_slice(&pay);
    out
}

fn decode_mode2b_med_u16(
    payload: &[u8],
    total_raw: usize,
    is_be: bool,
) -> Result<Vec<u8>, &'static str> {
    if payload.len() < 8 {
        return Err("Truncated MLT1 Mode 2B u16 header");
    }
    let w_px = u16::from_le_bytes([payload[1], payload[2]]) as usize;
    let tail_b = payload[3];
    let pay_len = u32::from_le_bytes([payload[4], payload[5], payload[6], payload[7]]) as usize;
    if w_px == 0 || 8 + pay_len > payload.len() {
        return Err("Invalid MLT1 Mode 2B u16 payload");
    }
    let n_px = total_raw / 2;
    let mut px = Vec::with_capacity(n_px);
    let mut bias_sum = vec![0i32; 729];
    let mut bias_cnt = vec![0u16; 729];
    let mut hb_probs = vec![[PROB_INIT; 32]; 729 * 16];
    let mut top_mant = vec![[PROB_INIT; 16]; 32 * 17];
    let mut low_bit_p = vec![PROB_INIT; 32 * 64];
    let mut hb_row = vec![0u8; n_px.max(1)];
    let mut rc = RangeDecoder::new(&payload[8..8 + pay_len]);

    for i in 0..n_px {
        let row = i / w_px;
        let col = i % w_px;
        let w = if col > 0 { px[i - 1] } else { if row > 0 { px[i - w_px] } else { 0 } };
        let n = if row > 0 { px[i - w_px] } else { w };
        let nw = if row > 0 && col > 0 { px[i - w_px - 1] } else { w };
        let ne = if row > 0 && col + 1 < w_px { px[i - w_px + 1] } else { n };

        let g1 = quant_grad9((w as i32) - (nw as i32), 2);
        let g2 = quant_grad9((nw as i32) - (n as i32), 2);
        let g3 = quant_grad9((n as i32) - (ne as i32), 2);
        let g_ctx = g1 * 81 + g2 * 9 + g3;

        let med = loco_i_med_pred_u16(w, n, nw);
        let cnt = bias_cnt[g_ctx] as i32;
        let bias = if cnt >= 4 {
            bias_sum[g_ctx] / cnt
        } else {
            0
        };
        let pred = ((med as i32) + bias).clamp(0, 65_535) as u16;

        let p_hb = if col > 0 { hb_row[i - 1] as usize } else { 0 };
        let n_hb = if row > 0 { hb_row[i - w_px] as usize } else { p_hb };
        let act_bkt = ((p_hb + n_hb) >> 1).min(15);
        let h_ctx = g_ctx * 16 + act_bkt;

        let (hb, z) = if rc.decode_bit(&mut hb_probs[h_ctx][0]) == 1 {
            (0usize, 0u16)
        } else {
            let hb = (rc.decode_tree(&mut hb_probs[h_ctx][16..32], 4) as usize) + 1;
            let extra = hb - 1;
            let rem = if extra == 0 {
                0u32
            } else {
                let g_coarse = (g1 * 3 + g2 / 3).min(31);
                let top_b = extra.min(4);
                let mut r = rc.decode_tree(&mut top_mant[g_coarse * 17 + hb], top_b as u32);
                let left = extra - top_b;
                for bpos in (0..left).rev() {
                    let bit = rc
                        .decode_bit(&mut low_bit_p[g_coarse * 64 + ((hb & 3) << 4) + (bpos & 15)])
                        as u32;
                    r = (r << 1) | bit;
                }
                r
            };
            (hb, ((1u32 << extra) | rem) as u16)
        };
        hb_row[i] = hb.min(15) as u8;
        let diff = zz16_decode(z);
        let val = pred.wrapping_add(diff as u16);
        px.push(val);

        if (-4096..=4096).contains(&(diff as i32)) {
            bias_sum[g_ctx] += diff as i32;
            bias_cnt[g_ctx] += 1;
            if bias_cnt[g_ctx] >= 128 {
                bias_sum[g_ctx] >>= 1;
                bias_cnt[g_ctx] >>= 1;
            }
        }
    }

    let mut out = Vec::with_capacity(total_raw);
    for v in px {
        if is_be {
            out.extend_from_slice(&v.to_be_bytes());
        } else {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    if (total_raw & 1) == 1 {
        out.push(tail_b);
    }
    Ok(out)
}

fn encode_mode2b_med_u16_planes(raw: &[u8], w_px: usize, is_be: bool) -> Vec<u8> {
    let n_px = raw.len() / 2;
    let odd_tail = raw.len() & 1;
    let mut px = Vec::with_capacity(n_px);
    for i in 0..n_px {
        let v = if is_be {
            u16::from_be_bytes([raw[2 * i], raw[2 * i + 1]])
        } else {
            u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]])
        };
        px.push(v);
    }
    let mut planes = vec![0u8; n_px * 2];
    for i in 0..n_px {
        let row = i / w_px;
        let col = i % w_px;
        let w = if col > 0 { px[i - 1] } else { if row > 0 { px[i - w_px] } else { 0 } };
        let n = if row > 0 { px[i - w_px] } else { w };
        let nw = if row > 0 && col > 0 { px[i - w_px - 1] } else { w };
        let pred = loco_i_med_pred_u16(w, n, nw);
        let z = zz16_encode(px[i].wrapping_sub(pred) as i16);
        planes[i] = (z >> 8) as u8;
        planes[n_px + i] = (z & 0xFF) as u8;
    }
    let mut mdl: Option<MolCm8Models> = None;
    let mut sctx = Cm8StreamCtx::new_raw_bytes_for_len(planes.len());
    let (pay, _) = encode_cm8_wrt8_block_ext(&planes, planes.len(), &mut mdl, &mut sctx, true);
    let mut out = Vec::with_capacity(9 + pay.len());
    out.push(if is_be {
        RASTER_SUB_MED_U16_PLANES_BE
    } else {
        RASTER_SUB_MED_U16_PLANES_LE
    });
    out.extend_from_slice(&(w_px as u16).to_le_bytes());
    out.push(if odd_tail == 1 { raw[raw.len() - 1] } else { 0 });
    out.extend_from_slice(&(pay.len() as u32).to_le_bytes());
    out.extend_from_slice(&pay);
    out
}

fn decode_mode2b_med_u16_planes(
    payload: &[u8],
    total_raw: usize,
    is_be: bool,
) -> Result<Vec<u8>, &'static str> {
    if payload.len() < 8 {
        return Err("Truncated MLT1 Mode 2B planes header");
    }
    let w_px = u16::from_le_bytes([payload[1], payload[2]]) as usize;
    let tail_b = payload[3];
    let pay_len = u32::from_le_bytes([payload[4], payload[5], payload[6], payload[7]]) as usize;
    if w_px == 0 || 8 + pay_len > payload.len() {
        return Err("Invalid MLT1 Mode 2B planes payload");
    }
    let n_px = total_raw / 2;
    let planes_len = n_px * 2;
    let mut mdl = MolCm8Models::new_for_raw_len_ext(planes_len, true);
    let mut sctx = Cm8StreamCtx::new_raw_bytes_for_len(planes_len);
    let planes = decode_cm8_wrt8_block(&payload[8..8 + pay_len], planes_len, &mut mdl, &mut sctx)?;
    let mut px = Vec::with_capacity(n_px);
    for i in 0..n_px {
        let row = i / w_px;
        let col = i % w_px;
        let w = if col > 0 { px[i - 1] } else { if row > 0 { px[i - w_px] } else { 0 } };
        let n = if row > 0 { px[i - w_px] } else { w };
        let nw = if row > 0 && col > 0 { px[i - w_px - 1] } else { w };
        let pred = loco_i_med_pred_u16(w, n, nw);
        let z = ((planes[i] as u16) << 8) | (planes[n_px + i] as u16);
        let diff = zz16_decode(z);
        px.push(pred.wrapping_add(diff as u16));
    }
    let mut out = Vec::with_capacity(total_raw);
    for v in px {
        if is_be {
            out.extend_from_slice(&v.to_be_bytes());
        } else {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    if (total_raw & 1) == 1 {
        out.push(tail_b);
    }
    Ok(out)
}

fn encode_best_mode2b_u16(raw: &[u8], w_px: usize, is_be: bool) -> Vec<u8> {
    if raw.len() <= 524_288 {
        let a = encode_mode2b_med_u16(raw, w_px, is_be);
        let b = encode_mode2b_med_u16_planes(raw, w_px, is_be);
        if b.len() < a.len() { b } else { a }
    } else {
        let probe_len = raw.len().min((w_px * 2 * 48).max(65_536)) & !1usize;
        let pa = encode_mode2b_med_u16(&raw[..probe_len], w_px, is_be);
        let pb = encode_mode2b_med_u16_planes(&raw[..probe_len], w_px, is_be);
        if pb.len() < pa.len() {
            encode_mode2b_med_u16_planes(raw, w_px, is_be)
        } else {
            encode_mode2b_med_u16(raw, w_px, is_be)
        }
    }
}

fn encode_mode2b_med_u8(raw: &[u8], w_px: usize) -> Vec<u8> {
    let mut res = Vec::with_capacity(raw.len());
    for i in 0..raw.len() {
        let row = i / w_px;
        let col = i % w_px;
        let w = if col > 0 { raw[i - 1] } else { if row > 0 { raw[i - w_px] } else { 0 } };
        let n = if row > 0 { raw[i - w_px] } else { w };
        let nw = if row > 0 && col > 0 { raw[i - w_px - 1] } else { w };
        let pred = loco_i_med_pred_u8(w, n, nw);
        res.push(zz8_encode(raw[i].wrapping_sub(pred) as i8));
    }
    let mut mdl: Option<MolCm8Models> = None;
    let mut sctx = Cm8StreamCtx::new_raw_bytes_for_len(res.len());
    let (pay, _) = encode_cm8_wrt8_block_ext(&res, res.len(), &mut mdl, &mut sctx, true);
    let mut out = Vec::with_capacity(7 + pay.len());
    out.push(RASTER_SUB_MED_U8);
    out.extend_from_slice(&(w_px as u16).to_le_bytes());
    out.extend_from_slice(&(pay.len() as u32).to_le_bytes());
    out.extend_from_slice(&pay);
    out
}

fn decode_mode2b_med_u8(payload: &[u8], total_raw: usize) -> Result<Vec<u8>, &'static str> {
    if payload.len() < 7 {
        return Err("Truncated MLT1 Mode 2B u8 header");
    }
    let w_px = u16::from_le_bytes([payload[1], payload[2]]) as usize;
    let pay_len = u32::from_le_bytes([payload[3], payload[4], payload[5], payload[6]]) as usize;
    if w_px == 0 || 7 + pay_len > payload.len() {
        return Err("Invalid MLT1 Mode 2B u8 payload");
    }
    let mut mdl = MolCm8Models::new_for_raw_len_ext(total_raw, true);
    let mut sctx = Cm8StreamCtx::new_raw_bytes_for_len(total_raw);
    let res = decode_cm8_wrt8_block(&payload[7..7 + pay_len], total_raw, &mut mdl, &mut sctx)?;
    let mut out = Vec::with_capacity(total_raw);
    for i in 0..total_raw {
        let row = i / w_px;
        let col = i % w_px;
        let w = if col > 0 { out[i - 1] } else { if row > 0 { out[i - w_px] } else { 0 } };
        let n = if row > 0 { out[i - w_px] } else { w };
        let nw = if row > 0 && col > 0 { out[i - w_px - 1] } else { w };
        let pred = loco_i_med_pred_u8(w, n, nw);
        let d = zz8_decode(res[i]) as u8;
        out.push(pred.wrapping_add(d));
    }
    Ok(out)
}

// ============================================================================
// Mode 3: Blind Record-Stride Column Transpose + Unconditional Bijective BCJ
// ============================================================================

/// Unconditional bijective `x86 E8` (or `E8/E9`) relative-to-absolute filter (`Theorem 223`).
/// Because trigger byte `0xE8`/`0xE9` is untouched and `i` immediately advances by `5`,
/// encoder and decoder step through the EXACT same indices `i` over all `{0..255}^N`!
fn apply_x86_bcj_bijective(src: &[u8], include_e9: bool, encode: bool) -> Vec<u8> {
    let mut buf = src.to_vec();
    let n = buf.len();
    let mut i = 0usize;
    while i + 5 <= n {
        let op = buf[i];
        if op == 0xE8 || (include_e9 && op == 0xE9) {
            let v = u32::from_le_bytes([buf[i + 1], buf[i + 2], buf[i + 3], buf[i + 4]]);
            let nv = if encode {
                v.wrapping_add(i as u32)
            } else {
                v.wrapping_sub(i as u32)
            };
            let b4 = nv.to_le_bytes();
            buf[i + 1..i + 5].copy_from_slice(&b4);
            i += 5;
        } else {
            i += 1;
        }
    }
    buf
}

/// Unconditional bijective `SPARC` 4-byte aligned `CALL` (`op == 0b01`, `0x40..=0x7F`) filter!
fn apply_sparc_bcj_bijective(src: &[u8], encode: bool) -> Vec<u8> {
    let mut buf = src.to_vec();
    let n = buf.len();
    let mut i = 0usize;
    while i + 4 <= n {
        let w = u32::from_be_bytes([buf[i], buf[i + 1], buf[i + 2], buf[i + 3]]);
        if (w >> 30) == 1 {
            let off_w = (i >> 2) as u32;
            let disp30 = if encode {
                w.wrapping_add(off_w) & 0x3FFF_FFFF
            } else {
                w.wrapping_sub(off_w) & 0x3FFF_FFFF
            };
            let nw = 0x4000_0000 | disp30;
            buf[i..i + 4].copy_from_slice(&nw.to_be_bytes());
        }
        i += 4;
    }
    buf
}

fn encode_stride_transpose_filter(src: &[u8], stride: usize) -> (Vec<u8>, [u8; 32]) {
    let n_rec = src.len() / stride;
    let rem = src.len() % stride;
    let mut mask = [0u8; 32];
    let mut out = Vec::with_capacity(src.len());
    let mut col_raw = vec![0u8; n_rec];
    let mut col_del = vec![0u8; n_rec];

    for c in 0..stride {
        for r in 0..n_rec {
            col_raw[r] = src[r * stride + c];
        }
        if n_rec >= 32 {
            col_del[0] = col_raw[0];
            for r in 1..n_rec {
                col_del[r] = col_raw[r].wrapping_sub(col_raw[r - 1]);
            }
            let h_raw = estimate_order0_bits_q8(&col_raw);
            let h_del = estimate_order0_bits_q8(&col_del);
            if h_del + ((n_rec as u64) * 20) < h_raw {
                mask[c >> 3] |= 1u8 << (c & 7);
                out.extend_from_slice(&col_del);
                continue;
            }
        }
        out.extend_from_slice(&col_raw);
    }
    if rem > 0 {
        out.extend_from_slice(&src[n_rec * stride..]);
    }
    (out, mask)
}

fn decode_stride_transpose_filter(
    transposed: &[u8],
    stride: usize,
    mask: &[u8; 32],
) -> Vec<u8> {
    let total = transposed.len();
    let n_rec = total / stride;
    let mut out = vec![0u8; total];
    for c in 0..stride {
        let col = &transposed[c * n_rec..(c + 1) * n_rec];
        let use_del = ((mask[c >> 3] >> (c & 7)) & 1) != 0;
        if use_del {
            let mut acc = 0u8;
            for r in 0..n_rec {
                acc = acc.wrapping_add(col[r]);
                out[r * stride + c] = acc;
            }
        } else {
            for r in 0..n_rec {
                out[r * stride + c] = col[r];
            }
        }
    }
    if n_rec * stride < total {
        out[n_rec * stride..].copy_from_slice(&transposed[n_rec * stride..]);
    }
    out
}

fn detect_best_record_stride(sample: &[u8]) -> Option<usize> {
    if sample.len() < 1024 {
        return None;
    }
    let probe = &sample[..sample.len().min(65_536)];
    let mut eq1 = 0usize;
    for i in 1..probe.len() {
        if probe[i] == probe[i - 1] {
            eq1 += 2;
        } else if (probe[i] as i32 - probe[i - 1] as i32).unsigned_abs() <= 2 {
            eq1 += 1;
        }
    }
    let mut best_s = 0usize;
    let mut best_sc = 0usize;
    for s in 2..=256usize {
        if s * 8 > probe.len() {
            break;
        }
        let mut sc = 0usize;
        for i in s..probe.len() {
            if probe[i] == probe[i - s] {
                sc += 2;
            } else if (probe[i] as i32 - probe[i - s] as i32).unsigned_abs() <= 2 {
                sc += 1;
            }
        }
        // Favor fundamental period over harmonics unless harmonic is meaningfully stronger:
        if best_s > 0 && s.is_multiple_of(best_s) {
            if sc * 100 > best_sc * 106 {
                best_sc = sc;
                best_s = s;
            }
        } else if sc > best_sc {
            best_sc = sc;
            best_s = s;
        }
    }
    if best_s >= 2 && best_sc * 10 > eq1 * 12 && best_sc * 10 > probe.len() * 3 {
        Some(best_s)
    } else {
        None
    }
}

fn detect_exec_bcj_candidates(sample: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    if sample.len() < 512 {
        return out;
    }
    // Check x86 E8 call density & target collisions:
    let mut e8_cnt = 0usize;
    let mut e8_near = 0usize;
    let mut i = 0usize;
    while i + 5 <= sample.len() {
        if sample[i] == 0xE8 {
            e8_cnt += 1;
            let rel = i32::from_le_bytes([sample[i + 1], sample[i + 2], sample[i + 3], sample[i + 4]]);
            if (-8_388_608..=8_388_608).contains(&rel) {
                e8_near += 1;
            }
            i += 5;
        } else {
            i += 1;
        }
    }
    if e8_cnt >= 8 && e8_near * 10 >= e8_cnt * 3 {
        out.push(FILTER_X86_BCJ_E8E9);
        out.push(FILTER_X86_BCJ_E8_ONLY);
    }

    // Check SPARC 4-byte aligned CALL (0x40..=0x7F) small-displacement density:
    let mut sp_cnt = 0usize;
    let mut sp_near = 0usize;
    let mut j = 0usize;
    while j + 4 <= sample.len() {
        let w = u32::from_be_bytes([sample[j], sample[j + 1], sample[j + 2], sample[j + 3]]);
        if (w >> 30) == 1 {
            sp_cnt += 1;
            let top8 = (w >> 22) & 0xFF;
            if top8 == 0x00 || top8 == 0xFF {
                sp_near += 1;
            }
        }
        j += 4;
    }
    if sp_cnt >= 8 && sp_near * 10 >= sp_cnt * 3 {
        out.push(FILTER_SPARC_BCJ_RAW);
        out.push(FILTER_SPARC_BCJ_LANE4);
    }
    out
}

fn encode_mode3_stride_bcj(raw: &[u8], filter_kind: u8, stride: usize) -> (Vec<u8>, usize) {
    let mut hdr = Vec::with_capacity(40);
    hdr.push(filter_kind);
    let transformed = match filter_kind {
        FILTER_STRIDE_TRANSPOSE => {
            let (tr, mask) = encode_stride_transpose_filter(raw, stride);
            hdr.extend_from_slice(&(stride as u16).to_le_bytes());
            hdr.extend_from_slice(&mask);
            tr
        }
        FILTER_X86_BCJ_E8E9 => apply_x86_bcj_bijective(raw, true, true),
        FILTER_X86_BCJ_E8_ONLY => apply_x86_bcj_bijective(raw, false, true),
        FILTER_SPARC_BCJ_RAW => apply_sparc_bcj_bijective(raw, true),
        FILTER_SPARC_BCJ_LANE4 => {
            let bcj = apply_sparc_bcj_bijective(raw, true);
            let (tr, mask) = encode_stride_transpose_filter(&bcj, 4);
            hdr.extend_from_slice(&mask[..1]);
            tr
        }
        _ => raw.to_vec(),
    };
    let mut mdl: Option<MolCm8Models> = None;
    let mut sctx = Cm8StreamCtx::new_raw_bytes_for_len(transformed.len());
    let (pay, skips) =
        encode_cm8_wrt8_block_ext(&transformed, transformed.len(), &mut mdl, &mut sctx, true);
    let mut out = Vec::with_capacity(hdr.len() + 4 + pay.len());
    out.extend_from_slice(&hdr);
    out.extend_from_slice(&(pay.len() as u32).to_le_bytes());
    out.extend_from_slice(&pay);
    (out, skips)
}

fn decode_mode3_stride_bcj(payload: &[u8], total_raw: usize) -> Result<Vec<u8>, &'static str> {
    if payload.len() < 5 {
        return Err("Truncated MLT1 Mode 3 header");
    }
    let fkind = payload[0];
    let mut cur = 1usize;
    let mut stride = 1usize;
    let mut mask = [0u8; 32];
    if fkind == FILTER_STRIDE_TRANSPOSE {
        if cur + 34 > payload.len() {
            return Err("Truncated MLT1 Mode 3 stride header");
        }
        stride = u16::from_le_bytes([payload[cur], payload[cur + 1]]) as usize;
        if !(2..=256).contains(&stride) {
            return Err("Invalid MLT1 Mode 3 stride");
        }
        mask.copy_from_slice(&payload[cur + 2..cur + 34]);
        cur += 34;
    } else if fkind == FILTER_SPARC_BCJ_LANE4 {
        if cur + 1 > payload.len() {
            return Err("Truncated MLT1 Mode 3 lane4 header");
        }
        mask[0] = payload[cur];
        cur += 1;
    }
    if cur + 4 > payload.len() {
        return Err("Truncated MLT1 Mode 3 payload length");
    }
    let pay_len = u32::from_le_bytes(payload[cur..cur + 4].try_into().unwrap()) as usize;
    cur += 4;
    if cur + pay_len > payload.len() {
        return Err("Truncated MLT1 Mode 3 payload");
    }
    let mut mdl = MolCm8Models::new_for_raw_len_ext(total_raw, true);
    let mut sctx = Cm8StreamCtx::new_raw_bytes_for_len(total_raw);
    let dec = decode_cm8_wrt8_block(&payload[cur..cur + pay_len], total_raw, &mut mdl, &mut sctx)?;
    let raw = match fkind {
        FILTER_STRIDE_TRANSPOSE => decode_stride_transpose_filter(&dec, stride, &mask),
        FILTER_X86_BCJ_E8E9 => apply_x86_bcj_bijective(&dec, true, false),
        FILTER_X86_BCJ_E8_ONLY => apply_x86_bcj_bijective(&dec, false, false),
        FILTER_SPARC_BCJ_RAW => apply_sparc_bcj_bijective(&dec, false),
        FILTER_SPARC_BCJ_LANE4 => {
            let unl = decode_stride_transpose_filter(&dec, 4, &mask);
            apply_sparc_bcj_bijective(&unl, false)
        }
        _ => return Err("Unknown MLT1 Mode 3 filter kind"),
    };
    Ok(raw)
}

// ============================================================================
// Mode 0 (`WRT11 + PostMix5`) & Mode 4 (`RAW_CM11`) + Blind MDL Selector
// ============================================================================

fn encode_mode0_wrt11_slice(raw_src: &[u8]) -> (Vec<u8>, usize) {
    let total_raw = raw_src.len();
    let dict = Wrt8Dict::build_from_slice_ext(raw_src, true);
    let dict_bytes = dict.serialize_front_coded();
    let mut mdl: Option<MolCm8Models> = None;
    let mut sctx = Cm8StreamCtx::new_for_raw_len(total_raw, dict.t2_base, dict.t3_base);
    let num_blocks = if total_raw == 0 {
        0
    } else {
        total_raw.div_ceil(CM8_RAW_BLOCK_CAP)
    };
    let mut body = Vec::with_capacity((total_raw / 5) + 32 + dict_bytes.len());
    body.extend_from_slice(&(num_blocks as u32).to_le_bytes());
    body.extend_from_slice(&(dict_bytes.len() as u32).to_le_bytes());
    body.extend_from_slice(&dict_bytes);
    let mut rung0_skips = 0usize;
    for chunk in raw_src.chunks(CM8_RAW_BLOCK_CAP) {
        let (wrt_vec, meta_bytes, wrt_hits) = encode_wrt8_dynamic_ext(chunk, &dict, true);
        let (payload, lz_skips) =
            encode_cm8_wrt8_block_ext(&wrt_vec, total_raw, &mut mdl, &mut sctx, true);
        rung0_skips += wrt_hits.max(lz_skips);
        body.extend_from_slice(&(chunk.len() as u32).to_le_bytes());
        body.extend_from_slice(&(wrt_vec.len() as u32).to_le_bytes());
        body.extend_from_slice(&(meta_bytes.len() as u32).to_le_bytes());
        body.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        body.extend_from_slice(&meta_bytes);
        body.extend_from_slice(&payload);
    }
    (body, rung0_skips)
}

fn encode_mode4_raw_cm11_slice(raw_src: &[u8]) -> (Vec<u8>, usize) {
    let total_raw = raw_src.len();
    let mut mdl: Option<MolCm8Models> = None;
    let mut sctx = Cm8StreamCtx::new_raw_bytes_for_len(total_raw);
    let num_blocks = if total_raw == 0 {
        0
    } else {
        total_raw.div_ceil(CM8_RAW_BLOCK_CAP)
    };
    let mut body = Vec::with_capacity((total_raw / 4) + 16);
    body.extend_from_slice(&(num_blocks as u32).to_le_bytes());
    let mut rung0_skips = 0usize;
    for chunk in raw_src.chunks(CM8_RAW_BLOCK_CAP) {
        let (payload, lz_skips) =
            encode_cm8_wrt8_block_ext(chunk, total_raw, &mut mdl, &mut sctx, true);
        rung0_skips += lz_skips;
        body.extend_from_slice(&(chunk.len() as u32).to_le_bytes());
        body.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        body.extend_from_slice(&payload);
    }
    (body, rung0_skips)
}

fn wrap_mlt1_archive(total_raw: usize, mode_id: u8, body: Vec<u8>) -> Vec<u8> {
    let mut arc = Vec::with_capacity(13 + body.len());
    arc.extend_from_slice(&MAGIC_CM11);
    arc.extend_from_slice(&(total_raw as u64).to_le_bytes());
    arc.push(mode_id);
    arc.extend_from_slice(&body);
    arc
}

pub fn compress_mol_ltcb_cm11_slice(raw_src: &[u8]) -> (Vec<u8>, Cm5CompressStats) {
    let t0 = Instant::now();
    let total_raw = raw_src.len();
    if total_raw == 0 {
        let arc = wrap_mlt1_archive(0, MODE_RAW_CM11, vec![0, 0, 0, 0]);
        let clen = arc.len();
        return (
            arc,
            Cm5CompressStats {
                raw_bytes: 0,
                compressed_bytes: clen,
                rung0_skip_bytes: 0,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            },
        );
    }

    let sample_end = total_raw.min(262_144);
    let sample = &raw_src[..sample_end];

    // 1. Hardware LUT6-gated blind DNA check (`acgt == 1 && lex_gain == 0` -> Mode 1):
    if let Some(upper) = is_blind_dna_stream(sample) {
        let gate = eval_cm11_stride_dna_gate2_lut6(0b10_0001);
        debug_assert_eq!(gate, MODE_GENOMIC_DNA);
        let (body, skips) = encode_mode1_dna(raw_src, upper);
        let arc = wrap_mlt1_archive(total_raw, MODE_GENOMIC_DNA, body);
        let clen = arc.len();
        return (
            arc,
            Cm5CompressStats {
                raw_bytes: total_raw,
                compressed_bytes: clen,
                rung0_skip_bytes: skips,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            },
        );
    }

    let bilevel_w = detect_bilevel_1bit_width(sample);
    let med2d = if bilevel_w.is_none() {
        detect_med2d_raster(raw_src)
    } else {
        None
    };
    let stride_cand = detect_best_record_stride(sample);
    let bcj_cands = detect_exec_bcj_candidates(sample);

    // Exact MDL selection on <= 512 KiB streams:
    if total_raw <= 524_288 {
        let (b0, s0) = encode_mode0_wrt11_slice(raw_src);
        let mut best_mode = MODE_WRT11;
        let mut best_body = b0;
        let mut best_skips = s0;

        let (b4, s4) = encode_mode4_raw_cm11_slice(raw_src);
        if b4.len() < best_body.len() {
            best_mode = MODE_RAW_CM11;
            best_body = b4;
            best_skips = s4;
        }
        if let Some(wb) = bilevel_w {
            let b2 = encode_mode2a_bilevel_1bit(raw_src, wb);
            if b2.len() < best_body.len() {
                best_mode = MODE_RASTER_2D;
                best_body = b2;
                best_skips = total_raw / 2;
            }
        }
        if let Some((sub_id, wp)) = med2d {
            let b2 = match sub_id {
                RASTER_SUB_MED_U16_LE => encode_best_mode2b_u16(raw_src, wp, false),
                RASTER_SUB_MED_U16_BE => encode_best_mode2b_u16(raw_src, wp, true),
                _ => encode_mode2b_med_u8(raw_src, wp),
            };
            if b2.len() < best_body.len() {
                best_mode = MODE_RASTER_2D;
                best_body = b2;
                best_skips = total_raw / 2;
            }
        }
        if let Some(st) = stride_cand {
            let (b3, s3) = encode_mode3_stride_bcj(raw_src, FILTER_STRIDE_TRANSPOSE, st);
            if b3.len() < best_body.len() {
                best_mode = MODE_STRIDE_BCJ;
                best_body = b3;
                best_skips = s3;
            }
        }
        for fk in bcj_cands {
            let (b3, s3) = encode_mode3_stride_bcj(raw_src, fk, 1);
            if b3.len() < best_body.len() {
                best_mode = MODE_STRIDE_BCJ;
                best_body = b3;
                best_skips = s3;
            }
        }
        let arc = wrap_mlt1_archive(total_raw, best_mode, best_body);
        let clen = arc.len();
        return (
            arc,
            Cm5CompressStats {
                raw_bytes: total_raw,
                compressed_bytes: clen,
                rung0_skip_bytes: best_skips,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            },
        );
    }

    // For > 512 KiB in-memory streams, probe a 64 KiB representative interior slice (`< 30 ms`!):
    let p_off = (total_raw / 3) & !255usize;
    let p_len = total_raw.saturating_sub(p_off).min(65_536);
    let probe = &raw_src[p_off..p_off + p_len];

    let (pb0, _) = encode_mode0_wrt11_slice(probe);
    let pb0_dict = if pb0.len() >= 8 {
        u32::from_le_bytes(pb0[4..8].try_into().unwrap()) as usize
    } else {
        0
    };
    let pb0_amortized =
        pb0.len().saturating_sub(pb0_dict) + (pb0_dict * p_len) / total_raw.max(1);
    let (pb4, _) = encode_mode4_raw_cm11_slice(probe);
    let mut best_probe_len = pb0_amortized;
    let mut chosen_kind: (u8, u8, usize) = (MODE_WRT11, 0, 0);
    if pb4.len() < best_probe_len {
        best_probe_len = pb4.len();
        chosen_kind = (MODE_RAW_CM11, 0, 0);
    }
    if let Some(wb) = bilevel_w {
        let pb2 = encode_mode2a_bilevel_1bit(probe, wb);
        if pb2.len() < best_probe_len {
            best_probe_len = pb2.len();
            chosen_kind = (MODE_RASTER_2D, RASTER_SUB_BILEVEL_1BIT, wb);
        }
    }
    if let Some((sub_id, wp)) = med2d {
        let med_probe_len = total_raw.saturating_sub(p_off).min((wp * 2 * 48).max(65_536)) & !1usize;
        let med_probe = &raw_src[p_off..p_off + med_probe_len];
        let pb2 = match sub_id {
            RASTER_SUB_MED_U16_LE => encode_best_mode2b_u16(med_probe, wp, false),
            RASTER_SUB_MED_U16_BE => encode_best_mode2b_u16(med_probe, wp, true),
            _ => encode_mode2b_med_u8(med_probe, wp),
        };
        let scaled_pb2 = pb2.len() * p_len / med_probe.len().max(1);
        if scaled_pb2 < best_probe_len {
            best_probe_len = scaled_pb2;
            chosen_kind = (MODE_RASTER_2D, sub_id, wp);
        }
    }
    if let Some(st) = stride_cand {
        let (pb3, _) = encode_mode3_stride_bcj(probe, FILTER_STRIDE_TRANSPOSE, st);
        if pb3.len() < best_probe_len {
            best_probe_len = pb3.len();
            chosen_kind = (MODE_STRIDE_BCJ, FILTER_STRIDE_TRANSPOSE, st);
        }
    }
    for fk in bcj_cands {
        let (pb3, _) = encode_mode3_stride_bcj(probe, fk, 1);
        if pb3.len() < best_probe_len {
            best_probe_len = pb3.len();
            chosen_kind = (MODE_STRIDE_BCJ, fk, 1);
        }
    }

    // Consult hardware `CM11-Stride-DNA-MED LUT6` controller invariant:
    let addr6 = (u8::from(med2d.is_some() || bilevel_w.is_some()) << 1)
        | (u8::from(stride_cand.is_some()) << 2)
        | (u8::from(chosen_kind.0 == MODE_STRIDE_BCJ && chosen_kind.1 != FILTER_STRIDE_TRANSPOSE) << 3)
        | (u8::from(chosen_kind.0 == MODE_WRT11) << 4)
        | (1u8 << 5);
    let _lut6_gate = eval_cm11_stride_dna_gate2_lut6(addr6);

    let (mode_id, body, skips) = match chosen_kind {
        (MODE_WRT11, _, _) => {
            let (b, s) = encode_mode0_wrt11_slice(raw_src);
            (MODE_WRT11, b, s)
        }
        (MODE_RASTER_2D, RASTER_SUB_BILEVEL_1BIT, wb) => {
            (MODE_RASTER_2D, encode_mode2a_bilevel_1bit(raw_src, wb), total_raw / 2)
        }
        (MODE_RASTER_2D, RASTER_SUB_MED_U16_LE, wp) => {
            (MODE_RASTER_2D, encode_best_mode2b_u16(raw_src, wp, false), total_raw / 2)
        }
        (MODE_RASTER_2D, RASTER_SUB_MED_U16_BE, wp) => {
            (MODE_RASTER_2D, encode_best_mode2b_u16(raw_src, wp, true), total_raw / 2)
        }
        (MODE_RASTER_2D, _, wp) => {
            (MODE_RASTER_2D, encode_mode2b_med_u8(raw_src, wp), total_raw / 2)
        }
        (MODE_STRIDE_BCJ, fk, st) => {
            let (b, s) = encode_mode3_stride_bcj(raw_src, fk, st);
            (MODE_STRIDE_BCJ, b, s)
        }
        _ => {
            let (b, s) = encode_mode4_raw_cm11_slice(raw_src);
            (MODE_RAW_CM11, b, s)
        }
    };

    let arc = wrap_mlt1_archive(total_raw, mode_id, body);
    let clen = arc.len();
    (
        arc,
        Cm5CompressStats {
            raw_bytes: total_raw,
            compressed_bytes: clen,
            rung0_skip_bytes: skips,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        },
    )
}

/// Compresses an already-opened `File` descriptor `[..max_bytes]` using ONLY raw byte content
/// (`0` filename/extension inspection — this module never receives a file path!).
/// For `> 64 MiB` streams (e.g. `100 MB` `enwik8`, `1.00 GB` `enwik9`), streams directly from disk
/// with low peak RAM when the `128 KiB` blind probe selects `Mode 0 (WRT11 + PostMix5)`.
pub fn compress_mol_ltcb_cm11_file(
    mut f: File,
    max_bytes: Option<usize>,
) -> (Vec<u8>, Cm5CompressStats, String) {
    let t0 = Instant::now();
    let meta_len = f.metadata().expect("Failed to stat --input fd").len() as usize;
    let target_len = match max_bytes {
        Some(m) if m < meta_len => m,
        _ => meta_len,
    };

    if target_len <= 67_108_864 {
        f.seek(SeekFrom::Start(0))
            .expect("Failed to rewind --input fd");
        let mut raw_buf = vec![0u8; target_len];
        f.read_exact(&mut raw_buf).expect("Failed to read --input");
        let mut raw_hasher = Cm5StreamingSha256::new();
        raw_hasher.update(&raw_buf);
        let raw_sha = raw_hasher.finalize_hex();
        let (arc, mut st) = compress_mol_ltcb_cm11_slice(&raw_buf);
        st.elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        return (arc, st, raw_sha);
    }

    // Large streaming route (`> 64 MiB`): blind 128 KiB interior byte probe (`0` name inspection!):
    let probe_off = (target_len / 4).min(4_194_304) as u64;
    let _ = f.seek(SeekFrom::Start(probe_off));
    let mut probe_buf = vec![0u8; 131_072.min(target_len)];
    let n_read = f.read(&mut probe_buf).unwrap_or(0);
    probe_buf.truncate(n_read);

    let (pb0, _) = encode_mode0_wrt11_slice(&probe_buf);
    let pb0_dict = if pb0.len() >= 8 {
        u32::from_le_bytes(pb0[4..8].try_into().unwrap()) as usize
    } else {
        0
    };
    let pb0_amortized =
        pb0.len().saturating_sub(pb0_dict) + (pb0_dict * probe_buf.len()) / target_len.max(1);
    let (pb4, _) = encode_mode4_raw_cm11_slice(&probe_buf);
    if is_blind_dna_stream(&probe_buf).is_none() && pb0_amortized <= pb4.len() {
        let dict = Wrt8Dict::build_from_reader_full_ext(&mut f, target_len, true);
        let dict_bytes = dict.serialize_front_coded();
        let mut mdl: Option<MolCm8Models> = None;
        let mut sctx = Cm8StreamCtx::new_for_raw_len(target_len, dict.t2_base, dict.t3_base);
        let num_blocks = target_len.div_ceil(CM8_RAW_BLOCK_CAP);
        let mut archive = Vec::with_capacity((target_len / 5) + 64 + dict_bytes.len());
        archive.extend_from_slice(&MAGIC_CM11);
        archive.extend_from_slice(&(target_len as u64).to_le_bytes());
        archive.push(MODE_WRT11);
        archive.extend_from_slice(&(num_blocks as u32).to_le_bytes());
        archive.extend_from_slice(&(dict_bytes.len() as u32).to_le_bytes());
        archive.extend_from_slice(&dict_bytes);

        f.seek(SeekFrom::Start(0))
            .expect("Failed to rewind --input fd for Mode 0 blocks");
        let mut dict_opt = Some(dict);
        let mut f_opt = Some(f);
        let mut raw_hasher = Cm5StreamingSha256::new();
        let mut remaining = target_len;
        let mut chunk_buf = Vec::with_capacity(target_len.min(CM8_RAW_BLOCK_CAP));
        let mut rung0_skip_bytes = 0usize;

        while remaining > 0 {
            let want = remaining.min(CM8_RAW_BLOCK_CAP);
            chunk_buf.resize(want, 0);
            f_opt
                .as_mut()
                .unwrap()
                .read_exact(&mut chunk_buf)
                .expect("Failed to read input chunk");
            raw_hasher.update(&chunk_buf);
            let (wrt_vec, meta_bytes, wrt_hits) =
                encode_wrt8_dynamic_ext(&chunk_buf, dict_opt.as_ref().unwrap(), true);
            if remaining == want {
                chunk_buf = Vec::new();
                f_opt = None;
                dict_opt = None;
            }
            let (payload, lz_skips) =
                encode_cm8_wrt8_block_ext(&wrt_vec, target_len, &mut mdl, &mut sctx, true);
            rung0_skip_bytes += wrt_hits.max(lz_skips);
            archive.extend_from_slice(&(want as u32).to_le_bytes());
            archive.extend_from_slice(&(wrt_vec.len() as u32).to_le_bytes());
            archive.extend_from_slice(&(meta_bytes.len() as u32).to_le_bytes());
            archive.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            archive.extend_from_slice(&meta_bytes);
            archive.extend_from_slice(&payload);
            remaining -= want;
        }
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let compressed_bytes = archive.len();
        return (
            archive,
            Cm5CompressStats {
                raw_bytes: target_len,
                compressed_bytes,
                rung0_skip_bytes,
                elapsed_ms,
            },
            raw_hasher.finalize_hex(),
        );
    }

    f.seek(SeekFrom::Start(0))
        .expect("Failed to rewind --input fd");
    let mut raw_buf = vec![0u8; target_len];
    f.read_exact(&mut raw_buf).expect("Failed to read --input");
    let mut raw_hasher = Cm5StreamingSha256::new();
    raw_hasher.update(&raw_buf);
    let raw_sha = raw_hasher.finalize_hex();
    let (arc, mut st) = compress_mol_ltcb_cm11_slice(&raw_buf);
    st.elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    (arc, st, raw_sha)
}

pub fn decompress_mol_ltcb_cm11_streaming_sha256(
    archive: &[u8],
    mut collect_out: Option<&mut Vec<u8>>,
) -> Result<(usize, String, f64), &'static str> {
    let t0 = Instant::now();
    if archive.len() < 13 || archive[0..4] != MAGIC_CM11 {
        return Err("Invalid MLT1 archive header");
    }
    let total_raw = u64::from_le_bytes(archive[4..12].try_into().unwrap()) as usize;
    let mode_id = archive[12];
    let body = &archive[13..];
    let mut dec_hasher = Cm5StreamingSha256::new();

    match mode_id {
        MODE_WRT11 => {
            if body.len() < 8 {
                return Err("Truncated MLT1 Mode 0 header");
            }
            let num_blocks = u32::from_le_bytes(body[0..4].try_into().unwrap()) as usize;
            let dict_len = u32::from_le_bytes(body[4..8].try_into().unwrap()) as usize;
            if 8 + dict_len > body.len() {
                return Err("Truncated MLT1 global WRT11 dictionary");
            }
            let dict = Wrt8Dict::deserialize_front_coded_ext(&body[8..8 + dict_len], true)?;
            let mut mdl = MolCm8Models::new_for_raw_len_ext(total_raw, true);
            let mut sctx = Cm8StreamCtx::new_for_raw_len(total_raw, dict.t2_base, dict.t3_base);
            let mut cursor = 8 + dict_len;
            let mut decoded_total = 0usize;

            for _ in 0..num_blocks {
                if cursor + 16 > body.len() {
                    return Err("Truncated MLT1 Mode 0 block header");
                }
                let blk_raw_len =
                    u32::from_le_bytes(body[cursor..cursor + 4].try_into().unwrap()) as usize;
                let blk_wrt_len =
                    u32::from_le_bytes(body[cursor + 4..cursor + 8].try_into().unwrap()) as usize;
                let blk_meta_len =
                    u32::from_le_bytes(body[cursor + 8..cursor + 12].try_into().unwrap()) as usize;
                let blk_pay_len =
                    u32::from_le_bytes(body[cursor + 12..cursor + 16].try_into().unwrap()) as usize;
                cursor += 16;
                if cursor + blk_meta_len + blk_pay_len > body.len() {
                    return Err("Truncated MLT1 Mode 0 block payload");
                }
                let meta_slice = &body[cursor..cursor + blk_meta_len];
                cursor += blk_meta_len;
                let wrt_dec = decode_cm8_wrt8_block(
                    &body[cursor..cursor + blk_pay_len],
                    blk_wrt_len,
                    &mut mdl,
                    &mut sctx,
                )?;
                cursor += blk_pay_len;
                let raw_blk =
                    decode_wrt8_dynamic_ext(&wrt_dec, meta_slice, &dict, blk_raw_len, true)?;
                if raw_blk.len() != blk_raw_len {
                    return Err("MLT1 Mode 0 block raw length mismatch");
                }
                dec_hasher.update(&raw_blk);
                if let Some(ref mut dst) = collect_out {
                    dst.extend_from_slice(&raw_blk);
                }
                decoded_total += raw_blk.len();
            }
            if decoded_total != total_raw {
                return Err("MLT1 Mode 0 total raw length mismatch");
            }
            Ok((
                decoded_total,
                dec_hasher.finalize_hex(),
                t0.elapsed().as_secs_f64() * 1000.0,
            ))
        }
        MODE_RAW_CM11 => {
            if body.len() < 4 {
                return Err("Truncated MLT1 Mode 4 header");
            }
            let num_blocks = u32::from_le_bytes(body[0..4].try_into().unwrap()) as usize;
            let mut mdl = MolCm8Models::new_for_raw_len_ext(total_raw, true);
            let mut sctx = Cm8StreamCtx::new_raw_bytes_for_len(total_raw);
            let mut cursor = 4usize;
            let mut decoded_total = 0usize;
            for _ in 0..num_blocks {
                if cursor + 8 > body.len() {
                    return Err("Truncated MLT1 Mode 4 block header");
                }
                let blk_raw_len =
                    u32::from_le_bytes(body[cursor..cursor + 4].try_into().unwrap()) as usize;
                let blk_pay_len =
                    u32::from_le_bytes(body[cursor + 4..cursor + 8].try_into().unwrap()) as usize;
                cursor += 8;
                if cursor + blk_pay_len > body.len() {
                    return Err("Truncated MLT1 Mode 4 block payload");
                }
                let raw_blk = decode_cm8_wrt8_block(
                    &body[cursor..cursor + blk_pay_len],
                    blk_raw_len,
                    &mut mdl,
                    &mut sctx,
                )?;
                cursor += blk_pay_len;
                dec_hasher.update(&raw_blk);
                if let Some(ref mut dst) = collect_out {
                    dst.extend_from_slice(&raw_blk);
                }
                decoded_total += raw_blk.len();
            }
            if decoded_total != total_raw {
                return Err("MLT1 Mode 4 total raw length mismatch");
            }
            Ok((
                decoded_total,
                dec_hasher.finalize_hex(),
                t0.elapsed().as_secs_f64() * 1000.0,
            ))
        }
        MODE_GENOMIC_DNA => {
            let out = decode_mode1_dna(body, total_raw)?;
            if out.len() != total_raw {
                return Err("MLT1 Mode 1 length mismatch");
            }
            dec_hasher.update(&out);
            if let Some(ref mut dst) = collect_out {
                dst.extend_from_slice(&out);
            }
            Ok((
                total_raw,
                dec_hasher.finalize_hex(),
                t0.elapsed().as_secs_f64() * 1000.0,
            ))
        }
        MODE_RASTER_2D => {
            if body.is_empty() {
                return Err("Empty MLT1 Mode 2 body");
            }
            let out = match body[0] {
                RASTER_SUB_BILEVEL_1BIT => decode_mode2a_bilevel_1bit(body, total_raw)?,
                RASTER_SUB_MED_U8 => decode_mode2b_med_u8(body, total_raw)?,
                RASTER_SUB_MED_U16_LE => decode_mode2b_med_u16(body, total_raw, false)?,
                RASTER_SUB_MED_U16_BE => decode_mode2b_med_u16(body, total_raw, true)?,
                RASTER_SUB_MED_U16_PLANES_LE => {
                    decode_mode2b_med_u16_planes(body, total_raw, false)?
                }
                RASTER_SUB_MED_U16_PLANES_BE => {
                    decode_mode2b_med_u16_planes(body, total_raw, true)?
                }
                _ => return Err("Unknown MLT1 Mode 2 raster submode"),
            };
            if out.len() != total_raw {
                return Err("MLT1 Mode 2 length mismatch");
            }
            dec_hasher.update(&out);
            if let Some(ref mut dst) = collect_out {
                dst.extend_from_slice(&out);
            }
            Ok((
                total_raw,
                dec_hasher.finalize_hex(),
                t0.elapsed().as_secs_f64() * 1000.0,
            ))
        }
        MODE_STRIDE_BCJ => {
            let out = decode_mode3_stride_bcj(body, total_raw)?;
            if out.len() != total_raw {
                return Err("MLT1 Mode 3 length mismatch");
            }
            dec_hasher.update(&out);
            if let Some(ref mut dst) = collect_out {
                dst.extend_from_slice(&out);
            }
            Ok((
                total_raw,
                dec_hasher.finalize_hex(),
                t0.elapsed().as_secs_f64() * 1000.0,
            ))
        }
        _ => Err("Unknown MLT1 mode_id"),
    }
}

pub fn decompress_mol_ltcb_cm11_to_vec(archive: &[u8]) -> Result<(Vec<u8>, f64), &'static str> {
    if archive.len() < 13 {
        return Err("Invalid MLT1 archive");
    }
    let total_raw = u64::from_le_bytes(archive[4..12].try_into().unwrap()) as usize;
    let mut out = Vec::with_capacity(total_raw);
    let (_n, _sha, ms) = decompress_mol_ltcb_cm11_streaming_sha256(archive, Some(&mut out))?;
    Ok((out, ms))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cm11_universal_modes_lossless_roundtrip_and_beats_cm10() {
        // 0. Tiny & arbitrary 256^* binary edge cases:
        for sample in [
            b"".as_slice(),
            b"x".as_slice(),
            b"\x00\x7f\xfe\xffIn 1999 and [[2004]], 2005(a) [[1998]][[1999]] align=&quot;right&quot; &lt;td&gt;1945&lt;/td&gt;.".as_slice(),
        ] {
            let (arc, st) = compress_mol_ltcb_cm11_slice(sample);
            assert_eq!(st.raw_bytes, sample.len());
            let (dec, _) = decompress_mol_ltcb_cm11_to_vec(&arc).expect("decode tiny MLT1");
            assert_eq!(dec, sample);
        }

        // 1. Mode 0 (WRT11 + YearDeltaModel + PostMix5) strictly beats CM10 on MediaWiki XML:
        let mut wiki = Vec::new();
        for rep in 0..160usize {
            let pid = 10_000 + rep * 2;
            let rev_id = 40_100_000 + rep * 17;
            let yr = 1950 + (rep % 55);
            let page = format!(
                "  <page>\n    <title>History of {yr} ({rep})</title>\n    <id>{pid}</id>\n    <revision>\n      <id>{rev_id}</id>\n      <timestamp>2006-03-04T12:00:{:02}Z</timestamp>\n      <contributor>\n        <username>WikiBot{}</username>\n        <id>{}</id>\n      </contributor>\n      <text xml:space=\"preserve\">In [[{yr}]], born in {} and {} with &lt;table width=&quot;100%&quot;&gt;&lt;tr&gt;&lt;td align=&quot;right&quot; style=&quot;color:red&quot; bgcolor=&quot;#fff&quot;&gt;{}&lt;/td&gt;&lt;/tr&gt;&lt;/table&gt; == References ==\n</text>\n    </revision>\n  </page>\n",
                rep % 60,
                rep % 5,
                3000 + (rep % 5),
                yr - 1,
                yr + 1,
                yr
            );
            wiki.extend_from_slice(page.as_bytes());
        }
        let (arc11_w, st11_w) = compress_mol_ltcb_cm11_slice(&wiki);
        assert_eq!(arc11_w[12], MODE_WRT11);
        let (dec11_w, _) = decompress_mol_ltcb_cm11_to_vec(&arc11_w).expect("decode Mode 0");
        assert_eq!(dec11_w, wiki);
        let (_arc10_w, st10_w) = crate::cm10_codec::compress_mol_ltcb_cm10_slice(&wiki);
        assert!(
            st11_w.compressed_bytes < st10_w.compressed_bytes,
            "Expected CM11 ({}) < CM10 ({}) on MediaWiki XML",
            st11_w.compressed_bytes,
            st10_w.compressed_bytes
        );

        // 2. Mode 1 (Genomic 2-bit + Watson-Crick Reverse-Complement + non-ACGT exceptions):
        let mut operon = Vec::with_capacity(4096);
        let mut lfsr = 0xACE1_1234u32;
        for _ in 0..2048 {
            lfsr = (lfsr >> 1) ^ (0u32.wrapping_sub(lfsr & 1) & 0xD000_0001);
            operon.push(b"acgt"[(lfsr & 3) as usize]);
        }
        let mut revcomp_operon = Vec::with_capacity(2048);
        for &b in operon.iter().rev() {
            let c = match b {
                b'a' => b't',
                b'c' => b'g',
                b'g' => b'c',
                _ => b'a',
            };
            revcomp_operon.push(c);
        }
        let mut genome = Vec::new();
        genome.extend_from_slice(b">seq_hdr\n");
        for i in 0..8 {
            if i % 2 == 0 {
                genome.extend_from_slice(&operon);
            } else {
                genome.extend_from_slice(&revcomp_operon);
            }
            genome.push(b'n');
        }
        let (arc_dna, _) = compress_mol_ltcb_cm11_slice(&genome);
        assert_eq!(arc_dna[12], MODE_GENOMIC_DNA);
        let (dec_dna, _) = decompress_mol_ltcb_cm11_to_vec(&arc_dna).expect("decode DNA Mode 1");
        assert_eq!(dec_dna, genome);

        // 3. Mode 2A (1-bit 2D raster) & Mode 2B (16-bit LOCO-I MED raster):
        let mut fax = vec![0u8; 48 * 200];
        for r in 10..180usize {
            fax[r * 48 + 12] = 0xFF;
            fax[r * 48 + 13] = 0xF0;
        }
        let b2a = encode_mode2a_bilevel_1bit(&fax, 48);
        let d2a = decode_mode2a_bilevel_1bit(&b2a, fax.len()).expect("decode 2A");
        assert_eq!(d2a, fax);

        let w_xr = 192usize;
        let h_xr = 160usize;
        let mut grid = vec![2048i32; w_xr * h_xr];
        let mut prng = 0x1234_5678u32;
        for r in 0..h_xr {
            for c in 0..w_xr {
                prng = prng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let innov = (((prng >> 26) as i32) & 31) - 16;
                let pred = if r > 0 && c > 0 {
                    loco_i_med_pred_u16(
                        grid[r * w_xr + c - 1] as u16,
                        grid[(r - 1) * w_xr + c] as u16,
                        grid[(r - 1) * w_xr + c - 1] as u16,
                    ) as i32
                } else if c > 0 {
                    grid[r * w_xr + c - 1]
                } else if r > 0 {
                    grid[(r - 1) * w_xr + c]
                } else {
                    2048
                };
                grid[r * w_xr + c] = (pred + innov).clamp(64, 4000);
            }
        }
        let mut xray = Vec::with_capacity(w_xr * h_xr * 2 + 1);
        for &v in &grid {
            xray.extend_from_slice(&(v as u16).to_be_bytes());
        }
        xray.push(0xAB); // odd trailing byte test!
        let b2b = encode_mode2b_med_u16(&xray, w_xr, true);
        let d2b = decode_mode2b_med_u16(&b2b, xray.len(), true).expect("decode 2B direct");
        assert_eq!(d2b, xray);
        let b2bp = encode_mode2b_med_u16_planes(&xray, w_xr, true);
        let d2bp =
            decode_mode2b_med_u16_planes(&b2bp, xray.len(), true).expect("decode 2B planes");
        assert_eq!(d2bp, xray);
        let (arc_xr, _) = compress_mol_ltcb_cm11_slice(&xray);
        assert_eq!(arc_xr[12], MODE_RASTER_2D);
        let (dec_xr, _) = decompress_mol_ltcb_cm11_to_vec(&arc_xr).expect("decode Mode 2B");
        assert_eq!(dec_xr, xray);

        // 4. Mode 3 (Record-Stride 28 + x86/SPARC BCJ bijectivity over arbitrary bytes):
        let mut arb = Vec::with_capacity(2053);
        for k in 0..2053u32 {
            let b = match k % 9 {
                0 => 0xE8,
                1 => 0xE9,
                2 => 0x40 | ((k & 0x3F) as u8),
                _ => ((k.wrapping_mul(73)) & 0xFF) as u8,
            };
            arb.push(b);
        }
        assert_eq!(
            apply_x86_bcj_bijective(&apply_x86_bcj_bijective(&arb, true, true), true, false),
            arb
        );
        assert_eq!(
            apply_sparc_bcj_bijective(&apply_sparc_bcj_bijective(&arb, true), false),
            arb
        );
        let (b3s, _) = encode_mode3_stride_bcj(&arb, FILTER_STRIDE_TRANSPOSE, 28);
        assert_eq!(decode_mode3_stride_bcj(&b3s, arb.len()).unwrap(), arb);
        let (b3l, _) = encode_mode3_stride_bcj(&arb, FILTER_SPARC_BCJ_LANE4, 4);
        assert_eq!(decode_mode3_stride_bcj(&b3l, arb.len()).unwrap(), arb);
    }
}
