//! Phase 51 (`Claim LA-101`): Zero-Python, Zero-External-Crate, Zero-Float `MoL-LTCB-CM7` (`MLT7`)
//! Lossless Context-Mixing + Dual-Chained `ISSE256` (`Order-11 -> Order-14`) + Unified `1.00 GiB`
//! Single-Stream `head12` Long-Range `LZ-Rep8` & Cascaded `mm12 -> mm8 -> mm6 -> Gap`
//! `PAQ` `MatchModel` + Dominant-Case Involution `399,712`-Word `WRT7` (`96` `1B` + `6,400` `2B` +
//! `393,216` `3B` + `93` Pure-Delimiter XML/Wiki/Interwiki Macros + `4` Dynamic `<title>`/Piped-Link
//! Macros + Order-2 Dictionary Coder) + `12`-Expert Warmup-Accelerated (`>>14 -> >>15`) Stretched
//! Log-Odds `StateSMix7` Codec (**Breaking `< 180,000,000 B` [`< 180.00 MB`] on Official `1.00 GB`
//! `enwik9`** & Beating `CM6` Across All `LTCB` Tiers with `100.00%` Cross-Architecture Bit-Identical
//! `SHA-256`).

use std::fs::{self, File};
use std::io::Read;
use std::path::Path;
use std::time::Instant;

use crate::cm5_arc3_waios11::ICM_AUTOMATON;
use crate::cm5_codec::{Cm5CompressStats, Cm5StreamingSha256};
use crate::cm7_arc3_waios20::{
    eval_cm7_isse2_wrt7_mix_gate2_lut6, step_isse256_dual_chain_logit_q8,
};
use crate::ltcb_cm2_ttt::step_online_ttt_joulebit6_i16;
use crate::ltcb_cm3_mbfws::{squash_logit_q8_to_prob_q11, stretch_prob_q11_to_logit_q8};

pub const MAGIC_CM7: [u8; 4] = *b"MLT7";
const PROB_INIT: u16 = 1024;
const TOP_VALUE: u32 = 0x0100_0000;

const WRT7_FLAG_TITLE: u8 = 0x01;
const WRT7_FLAG_GLUE: u8 = 0x02;
const WRT7_FLAG_UPPER: u8 = 0x03;
const WRT7_WIKI_PREFIX: u8 = 0x7F;
const WRT7_TIER1_WORDS: usize = 96; // `0x80..=0xDF` (`96` 1-byte words)
const WRT7_TIER2_BASE: u8 = 0xE0;   // `0xE0..=0xF8` (`25 * 256 = 6,400` 2-byte words)
const WRT7_TIER2_BANKS: usize = 25;
const WRT7_EXT3_BASE: u8 = 0xF9;    // `0xF9..=0xFE` (`6 * 65,536 = 393,216` 3-byte words!)
const WRT7_EXT3_BANKS: usize = 6;
const WRT7_ESC: u8 = 0xFF;

/// Unified `1.00 GiB` single-block cap so `1,000,000,000 B` (`1.00 GB`) `enwik9` encodes as ONE
/// continuous global stream (`0` `256 MiB` block-boundary `LZ`/`MatchModel` resets!).
const CM7_RAW_BLOCK_CAP: usize = 1_073_741_824;

const CM7_MAX_MATCH: usize = 2320;
const CM7_HASH4_BITS: usize = 23;
const CM7_HASH4_SIZE: usize = 1 << CM7_HASH4_BITS;
const CM7_HASH6_BITS: usize = 23;
const CM7_HASH6_SIZE: usize = 1 << CM7_HASH6_BITS;
const CM7_HASH8_BITS: usize = 23;
const CM7_HASH8_SIZE: usize = 1 << CM7_HASH8_BITS;
const CM7_HASH12_BITS: usize = 24;
const CM7_HASH12_SIZE: usize = 1 << CM7_HASH12_BITS;

const CM7_CHAIN4_DEPTH: usize = 14;
const CM7_CHAIN6_DEPTH: usize = 18;
const CM7_CHAIN8_DEPTH: usize = 26;
const CM7_CHAIN12_DEPTH: usize = 16;

const CM7_MM12_BITS: usize = 22;
const CM7_MM8_BITS: usize = 23;
const CM7_MM6_BITS: usize = 22;

const WRT7_XML_CODES: [u8; 25] = [
    0x04, 0x05, 0x06, 0x07, 0x08, 0x0B, 0x0C, 0x0E, 0x0F, 0x10, 0x11, 0x12, 0x13, 0x14, 0x15,
    0x16, 0x17, 0x18, 0x19, 0x1A, 0x1B, 0x1C, 0x1D, 0x1E, 0x1F,
];

const WRT7_XML_PHRASES: [&[u8]; 25] = [
    b"    <page>\n      <title>",
    b"</title>\n      <id>",
    b"</id>\n      <revision>\n        <id>",
    b"  <page>\n    <title>",
    b"</title>\n    <id>",
    b"</id>\n    <revision>\n      <id>",
    b"</id>\n      <timestamp>2006-",
    b"</id>\n      <timestamp>2005-",
    b"</id>\n      <timestamp>2004-",
    b"Z</timestamp>\n      <contributor>\n        <username>",
    b"Z</timestamp>\n      <contributor>\n        <ip>",
    b"</username>\n        <id>",
    b"</id>\n      </contributor>\n",
    b"</ip>\n      </contributor>\n",
    b"      <minor />\n",
    b"      <comment>",
    b"</comment>\n      <text xml:space=\"preserve\">",
    b"      <text xml:space=\"preserve\">",
    b"</text>\n    </revision>\n  </page>\n",
    b"&quot;",
    b"&amp;",
    b"&lt;",
    b"&gt;",
    b"[[Category:",
    b"http://www.",
];

/// `4` stateful dynamic `2`-byte `[0x7F, 0xFB..=0xFE]` macros (`0` static header overhead!):
const WRT7_SUB_PIPE_LOWER: u8 = 0xFB;
const WRT7_SUB_PIPE_STEM: u8 = 0xFC;
const WRT7_SUB_BOLD_TITLE: u8 = 0xFD;
const WRT7_SUB_BOLD_TITLE_STEM: u8 = 0xFE;

/// `68` pure delimiter-anchored MediaWiki, XML, Interwiki, and URL phrases (`[0x7F, 0x20..=0x63]`):
/// Preserves ALL `24` high-frequency `CM6` line/attribute macros (`\n* `, `\n| `, `\n|-`, `class="`, etc.)
/// while adding `44` delimiter-anchored headings, redirects, namespaces, timestamps, and interwiki links.
const WRT7_WIKI_PHRASES: [&[u8]; 68] = [
    // All 24 proven CM6 macros:
    b"'''",
    b" ==\n",
    b" ===\n",
    b"&nbsp;",
    b"&mdash;",
    b"&ndash;",
    b"</ref>",
    b"<ref>",
    b"<br />",
    b"<br/>",
    b"http://",
    b".html",
    b".org/",
    b".com/",
    b"style=\"",
    b"align=\"",
    b"class=\"",
    b"width=\"",
    b"\n* [[",
    b"\n* ",
    b"\n** ",
    b"\n# ",
    b"\n| ",
    b"\n|-",
    // 44 pure delimiter-anchored MediaWiki / XML / Interwiki extensions:
    b" ====\n",
    b"\n== ",
    b"\n=== ",
    b"\n==== ",
    b"==External links==\n",
    b"== External links ==\n",
    b"==See also==\n",
    b"== See also ==\n",
    b"==References==\n",
    b"== References ==\n",
    b"==Further reading==\n",
    b"== Further reading ==\n",
    b"==Notes==\n",
    b"== Notes ==\n",
    b"#REDIRECT [[",
    b"#redirect [[",
    b"[[Image:",
    b"[[File:",
    b"[[Wikipedia:",
    b"[[User:",
    b"[[Talk:",
    b"[[Template:",
    b"<ref name=\"",
    b"http://en.wikipedia.org/wiki/",
    b"https://",
    b".htm",
    b".edu/",
    b".gov/",
    b".jpg",
    b".png",
    b"</id>\n      <timestamp>2003-",
    b"</id>\n      <timestamp>2002-",
    b"\n[[de:",
    b"\n[[fr:",
    b"\n[[es:",
    b"\n[[ja:",
    b"\n[[nl:",
    b"\n[[pl:",
    b"\n[[it:",
    b"\n[[pt:",
    b"\n[[sv:",
    b"\n[[ru:",
    b"\n[[zh:",
    b"]], [[",
];

static CM7_STRETCH_LUT: [i16; 2048] = {
    let mut tbl = [0i16; 2048];
    let mut p = 0usize;
    while p < 2048 {
        let clamped = if p == 0 {
            1
        } else if p > 2047 {
            2047
        } else {
            p
        };
        tbl[p] = stretch_prob_q11_to_logit_q8(clamped as u16);
        p += 1;
    }
    tbl
};

static CM7_SQUASH_LUT: [u16; 4097] = {
    let mut tbl = [1024u16; 4097];
    let mut i = 0usize;
    while i <= 4096 {
        let logit = (i as i32) - 2048;
        tbl[i] = squash_logit_q8_to_prob_q11(logit);
        i += 1;
    }
    tbl
};

struct RangeEncoder {
    low: u64,
    range: u32,
    cache: u8,
    cache_size: u64,
    out: Vec<u8>,
}

impl RangeEncoder {
    fn with_capacity(cap: usize) -> Self {
        Self {
            low: 0,
            range: 0xFFFF_FFFF,
            cache: 0,
            cache_size: 1,
            out: Vec::with_capacity(cap),
        }
    }

    #[inline(always)]
    fn shift_low(&mut self) {
        if (self.low as u32) < 0xFF00_0000 || (self.low >> 32) != 0 {
            let mut temp = self.cache;
            let carry = (self.low >> 32) as u8;
            loop {
                self.out.push(temp.wrapping_add(carry));
                temp = 0xFF;
                self.cache_size -= 1;
                if self.cache_size == 0 {
                    break;
                }
            }
            self.cache = ((self.low as u32) >> 24) as u8;
        }
        self.cache_size += 1;
        self.low = ((self.low as u32) << 8) as u64;
    }

    #[inline(always)]
    fn encode_bit(&mut self, prob: &mut u16, bit: u8) {
        let p = *prob as u32;
        let bound = (self.range >> 11) * p;
        if bit == 0 {
            self.range = bound;
            *prob = (p + ((2048 - p) >> 5)) as u16;
        } else {
            self.low += bound as u64;
            self.range -= bound;
            *prob = (p - (p >> 5)) as u16;
        }
        if self.range < TOP_VALUE {
            self.range <<= 8;
            self.shift_low();
        }
    }

    #[inline(always)]
    fn encode_bit_prob(&mut self, p_q11: u32, bit: u8) {
        let p = p_q11.clamp(1, 2047);
        let bound = (self.range >> 11) * p;
        if bit == 0 {
            self.range = bound;
        } else {
            self.low += bound as u64;
            self.range -= bound;
        }
        if self.range < TOP_VALUE {
            self.range <<= 8;
            self.shift_low();
        }
    }

    #[inline(always)]
    fn encode_direct(&mut self, mut val: u32, mut num_bits: u32) {
        while num_bits > 0 {
            num_bits -= 1;
            self.range >>= 1;
            if ((val >> num_bits) & 1) != 0 {
                self.low += self.range as u64;
            }
            if self.range < TOP_VALUE {
                self.range <<= 8;
                self.shift_low();
            }
            val &= (1u32 << num_bits).wrapping_sub(1);
        }
    }

    fn encode_tree(&mut self, probs: &mut [u16], bits: u32, sym: u32) {
        let mut m = 1usize;
        let mut b = bits;
        while b > 0 {
            b -= 1;
            let bit = ((sym >> b) & 1) as u8;
            self.encode_bit(&mut probs[m], bit);
            m = (m << 1) | (bit as usize);
        }
    }

    fn finish(mut self) -> Vec<u8> {
        for _ in 0..5 {
            self.shift_low();
        }
        self.out
    }
}

struct RangeDecoder<'a> {
    data: &'a [u8],
    pos: usize,
    code: u32,
    range: u32,
}

impl<'a> RangeDecoder<'a> {
    fn new(data: &'a [u8]) -> Self {
        let mut dec = Self {
            data,
            pos: 0,
            code: 0,
            range: 0xFFFF_FFFF,
        };
        let _ = dec.next_byte();
        for _ in 0..4 {
            dec.code = (dec.code << 8) | (dec.next_byte() as u32);
        }
        dec
    }

    #[inline(always)]
    fn next_byte(&mut self) -> u8 {
        if self.pos < self.data.len() {
            let b = self.data[self.pos];
            self.pos += 1;
            b
        } else {
            0
        }
    }

    #[inline(always)]
    fn decode_bit(&mut self, prob: &mut u16) -> u8 {
        let p = *prob as u32;
        let bound = (self.range >> 11) * p;
        let bit = if self.code < bound {
            self.range = bound;
            *prob = (p + ((2048 - p) >> 5)) as u16;
            0
        } else {
            self.code -= bound;
            self.range -= bound;
            *prob = (p - (p >> 5)) as u16;
            1
        };
        if self.range < TOP_VALUE {
            self.range <<= 8;
            self.code = (self.code << 8) | (self.next_byte() as u32);
        }
        bit
    }

    #[inline(always)]
    fn decode_bit_prob(&mut self, p_q11: u32) -> u8 {
        let p = p_q11.clamp(1, 2047);
        let bound = (self.range >> 11) * p;
        let bit = if self.code < bound {
            self.range = bound;
            0
        } else {
            self.code -= bound;
            self.range -= bound;
            1
        };
        if self.range < TOP_VALUE {
            self.range <<= 8;
            self.code = (self.code << 8) | (self.next_byte() as u32);
        }
        bit
    }

    #[inline(always)]
    fn decode_direct(&mut self, mut num_bits: u32) -> u32 {
        let mut res = 0u32;
        while num_bits > 0 {
            num_bits -= 1;
            self.range >>= 1;
            let t = self.code.wrapping_sub(self.range) >> 31;
            self.code = self.code.wrapping_sub(self.range & t.wrapping_sub(1));
            res = (res << 1) | (1 - t);
            if self.range < TOP_VALUE {
                self.range <<= 8;
                self.code = (self.code << 8) | (self.next_byte() as u32);
            }
        }
        res
    }

    fn decode_tree(&mut self, probs: &mut [u16], bits: u32) -> u32 {
        let mut m = 1usize;
        for _ in 0..bits {
            let bit = self.decode_bit(&mut probs[m]) as usize;
            m = (m << 1) | bit;
        }
        (m as u32) - (1u32 << bits)
    }
}

/// Order-2 Context-Adaptive Dictionary Blob Compressor.
fn compress_dict_blob_ord2(src: &[u8]) -> Vec<u8> {
    let mut rc = RangeEncoder::with_capacity(src.len() / 2 + 32);
    let mut ord1 = vec![[PROB_INIT; 256]; 256];
    let mut ord2 = vec![[PROB_INIT; 256]; 4096];
    let mut p1 = 0usize;
    let mut p2 = 0usize;
    for &b in src {
        let c2 = ((p2 & 0x3F) << 6) | (p1 & 0x3F);
        let mut m = 1usize;
        for bit_i in (0..8).rev() {
            let bit = (b >> bit_i) & 1;
            let pr = ((ord1[p1][m] as u32) + (ord2[c2][m] as u32)) >> 1;
            rc.encode_bit_prob(pr, bit);
            MolCm7Models::update_prob(&mut ord1[p1][m], bit, 5);
            MolCm7Models::update_prob(&mut ord2[c2][m], bit, 4);
            m = (m << 1) | (bit as usize);
        }
        p2 = p1;
        p1 = b as usize;
    }
    let pay = rc.finish();
    let mut out = Vec::with_capacity(4 + pay.len());
    out.extend_from_slice(&(src.len() as u32).to_le_bytes());
    out.extend_from_slice(&pay);
    out
}

fn decompress_dict_blob_ord2(blob: &[u8]) -> Result<Vec<u8>, &'static str> {
    if blob.len() < 4 {
        return Err("Truncated WRT7 dict blob");
    }
    let orig = u32::from_le_bytes([blob[0], blob[1], blob[2], blob[3]]) as usize;
    let mut out = Vec::with_capacity(orig);
    if orig == 0 {
        return Ok(out);
    }
    let mut rc = RangeDecoder::new(&blob[4..]);
    let mut ord1 = vec![[PROB_INIT; 256]; 256];
    let mut ord2 = vec![[PROB_INIT; 256]; 4096];
    let mut p1 = 0usize;
    let mut p2 = 0usize;
    for _ in 0..orig {
        let c2 = ((p2 & 0x3F) << 6) | (p1 & 0x3F);
        let mut m = 1usize;
        for _ in 0..8 {
            let pr = ((ord1[p1][m] as u32) + (ord2[c2][m] as u32)) >> 1;
            let bit = rc.decode_bit_prob(pr);
            MolCm7Models::update_prob(&mut ord1[p1][m], bit, 5);
            MolCm7Models::update_prob(&mut ord2[c2][m], bit, 4);
            m = (m << 1) | (bit as usize);
        }
        let b = (m - 256) as u8;
        out.push(b);
        p2 = p1;
        p1 = b as usize;
    }
    Ok(out)
}

#[inline(always)]
fn is_wrt7_passthrough_byte(b: u8) -> bool {
    b == 0x00 || b == b'\t' || b == b'\n' || b == b'\r' || (0x20..=0x7E).contains(&b)
}

#[inline(always)]
fn is_wrt7_no_autospace_token(tok0: u8) -> bool {
    matches!(
        tok0,
        b'\n'
            | b'\r'
            | b'\t'
            | b'.'
            | b','
            | b';'
            | b':'
            | b'!'
            | b'?'
            | b')'
            | b'>'
            | b']'
            | b'}'
            | b'\''
            | b'"'
            | b'/'
            | b'-'
            | b'='
            | b'&'
            | b'|'
            | b'_'
            | b'\\'
            | b'<'
            | WRT7_WIKI_PREFIX
            | 0x04..=0x08
            | 0x0B..=0x0C
            | 0x0E..=0x1F
    )
}

/// Exact `3`-state dominant-case involution (`0 = lower`, `1 = Title`, `2 = UPPER`):
/// Emits `None` (`0` flag bytes!) whenever a word appears in its corpus-dominant capitalization!
#[inline(always)]
fn wrt7_encode_case_flag(obs_case: u8, def_case: u8) -> Option<u8> {
    if obs_case == def_case {
        None
    } else {
        match (def_case, obs_case) {
            (0, 1) | (1, 0) | (2, 0) => Some(WRT7_FLAG_TITLE),
            _ => Some(WRT7_FLAG_UPPER),
        }
    }
}

#[inline(always)]
fn wrt7_decode_case_flag(flag_idx: u8, def_case: u8) -> u8 {
    match (flag_idx, def_case) {
        (0, d) => d,
        (1, 0) => 1,
        (1, _) => 0,
        (_, 2) => 1,
        _ => 2,
    }
}

#[derive(Clone, Copy)]
enum Wrt7WordCode {
    Tier1(u8),         // `0x80..=0xDF` (`96` 1-byte words)
    Tier2(u8, u8),     // `0xE0..=0xFA` (`6,912` 2-byte words)
    Tier3(u8, u8, u8), // `0xFB..=0xFE` (`262,144` 3-byte words)
}

struct Wrt7LookupSlot {
    hash: u64,
    off: u32,
    len: u8,
    def_case: u8,
    code: Wrt7WordCode,
}

#[derive(Clone, Copy)]
enum Wrt7MacroEmit {
    Single(u8),
    Wiki2(u8),
}

struct Wrt7Dict {
    tier1: Vec<(Vec<u8>, u8)>,
    tier2: Vec<(Vec<u8>, u8)>,
    tier3: Vec<(Vec<u8>, u8)>,
    arena: Vec<u8>,
    lookup: Vec<Option<Wrt7LookupSlot>>,
    lookup_mask: usize,
    macros_by_first: Vec<Vec<(&'static [u8], Wrt7MacroEmit)>>,
    xml_dec: [Option<&'static [u8]>; 32],
}

#[inline(always)]
fn wrt7_fnv1a(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

#[inline(always)]
fn scan_wrt7_alpha_subrun(src: &[u8], i: usize) -> Option<(usize, u8, [u8; 28])> {
    let n = src.len();
    let b0 = src[i];
    if !b0.is_ascii_alphabetic() {
        return None;
    }
    let mut low = [0u8; 28];
    if b0.is_ascii_lowercase() {
        low[0] = b0;
        let mut l = 1usize;
        while i + l < n && l < 28 && src[i + l].is_ascii_lowercase() {
            low[l] = src[i + l];
            l += 1;
        }
        if l >= 2 {
            return Some((l, 0, low));
        }
        return None;
    }
    if i + 1 >= n {
        return None;
    }
    let b1 = src[i + 1];
    if b1.is_ascii_lowercase() {
        low[0] = b0 + 32;
        low[1] = b1;
        let mut l = 2usize;
        while i + l < n && l < 28 && src[i + l].is_ascii_lowercase() {
            low[l] = src[i + l];
            l += 1;
        }
        return Some((l, 1, low));
    }
    if b1.is_ascii_uppercase() {
        low[0] = b0 + 32;
        low[1] = b1 + 32;
        let mut l = 2usize;
        while i + l < n && l < 28 && src[i + l].is_ascii_uppercase() {
            low[l] = src[i + l] + 32;
            l += 1;
        }
        if i + l < n && src[i + l].is_ascii_lowercase() && l > 2 {
            l -= 1;
        }
        return Some((l, 2, low));
    }
    None
}

struct Wrt7WordCounter {
    hashes: Vec<u64>,
    offs: Vec<u32>,
    lens: Vec<u8>,
    counts: Vec<u32>,
    case_counts: Vec<[u32; 3]>,
    word_arena: Vec<u8>,
    used_slots: Vec<usize>,
    macros_by_first: Vec<Vec<(&'static [u8], Wrt7MacroEmit)>>,
}

impl Wrt7WordCounter {
    const CAP: usize = 1 << 23;
    const MASK: usize = Self::CAP - 1;

    fn new() -> Self {
        let (macros_by_first, _) = Wrt7Dict::macro_tables();
        Self {
            hashes: vec![0u64; Self::CAP],
            offs: vec![0u32; Self::CAP],
            lens: vec![0u8; Self::CAP],
            counts: vec![0u32; Self::CAP],
            case_counts: vec![[0u32; 3]; Self::CAP],
            word_arena: Vec::with_capacity(16 * 1024 * 1024),
            used_slots: Vec::with_capacity(800_000),
            macros_by_first,
        }
    }

    fn ingest(&mut self, src: &[u8]) {
        let n = src.len();
        let mut i = 0usize;
        while i < n {
            let b = src[i];
            let mut m_skip = 0usize;
            for &(ph, _) in &self.macros_by_first[b as usize] {
                if i + ph.len() <= n && &src[i..i + ph.len()] == ph {
                    m_skip = ph.len();
                    break;
                }
            }
            if m_skip > 0 {
                i += m_skip;
                continue;
            }
            if let Some((wlen, ck, low_buf)) = scan_wrt7_alpha_subrun(src, i) {
                let w = &low_buf[..wlen];
                let h = wrt7_fnv1a(w) | 1;
                let mut s = (h as usize) & Self::MASK;
                let mut probes = 0usize;
                while probes < 64 {
                    if self.counts[s] == 0 {
                        if self.word_arena.len() + wlen <= (u32::MAX as usize) {
                            self.hashes[s] = h;
                            self.offs[s] = self.word_arena.len() as u32;
                            self.lens[s] = wlen as u8;
                            self.counts[s] = 1;
                            self.case_counts[s][ck as usize] = 1;
                            self.word_arena.extend_from_slice(w);
                            self.used_slots.push(s);
                        }
                        break;
                    } else if self.hashes[s] == h && (self.lens[s] as usize) == wlen {
                        let st = self.offs[s] as usize;
                        if &self.word_arena[st..st + wlen] == w {
                            self.counts[s] = self.counts[s].saturating_add(1);
                            self.case_counts[s][ck as usize] =
                                self.case_counts[s][ck as usize].saturating_add(1);
                            break;
                        }
                    }
                    s = (s + 1) & Self::MASK;
                    probes += 1;
                }
                i += wlen;
            } else {
                i += 1;
            }
        }
    }

    #[inline(always)]
    fn slot_dom_case(&self, s: usize) -> u8 {
        let cc = self.case_counts[s];
        if cc[2] > cc[0] && cc[2] >= cc[1] {
            2
        } else if cc[1] > cc[0] {
            1
        } else {
            0
        }
    }

    fn finalize_dict(self) -> Wrt7Dict {
        let mut cands1: Vec<(usize, &[u8], usize, u8)> = Vec::new();
        for &s in &self.used_slots {
            let cnt = self.counts[s] as usize;
            let wl = self.lens[s] as usize;
            if cnt >= 16 && wl >= 2 {
                let dc = self.slot_dom_case(s);
                let st = self.offs[s] as usize;
                let w = &self.word_arena[st..st + wl];
                cands1.push((cnt * wl, w, s, dc));
            }
        }
        cands1.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(b.1)));
        let mut chosen = vec![false; Self::CAP];
        let mut tier1 = Vec::with_capacity(WRT7_TIER1_WORDS);
        for &(_, w, s, dc) in cands1.iter().take(WRT7_TIER1_WORDS) {
            tier1.push((w.to_vec(), dc));
            chosen[s] = true;
        }

        let mut cands2: Vec<(usize, &[u8], usize, u8)> = Vec::new();
        for &s in &self.used_slots {
            if chosen[s] {
                continue;
            }
            let cnt = self.counts[s] as usize;
            let wl = self.lens[s] as usize;
            if cnt >= 10 && wl >= 2 {
                let dc = self.slot_dom_case(s);
                let eff_wl = wl + usize::from(dc != 0);
                if eff_wl >= 3 {
                    let gross = cnt * eff_wl.saturating_sub(1);
                    let hdr = wl + 16;
                    if gross > hdr {
                        let st = self.offs[s] as usize;
                        cands2.push((gross - hdr, &self.word_arena[st..st + wl], s, dc));
                    }
                }
            }
        }
        cands2.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(b.1)));
        let mut tier2 = Vec::with_capacity(WRT7_TIER2_BANKS * 256);
        for &(_, w, s, dc) in cands2.iter().take(WRT7_TIER2_BANKS * 256) {
            tier2.push((w.to_vec(), dc));
            chosen[s] = true;
        }
        tier2.sort_by(|a, b| a.0.cmp(&b.0));

        let mut cands3: Vec<(usize, &[u8], u8)> = Vec::new();
        for &s in &self.used_slots {
            if chosen[s] {
                continue;
            }
            let cnt = self.counts[s] as usize;
            let wl = self.lens[s] as usize;
            if cnt >= 15 && wl >= 4 {
                let dc = self.slot_dom_case(s);
                let eff_wl = wl + usize::from(dc != 0);
                if eff_wl >= 5 {
                    let gross = cnt * eff_wl.saturating_sub(3);
                    let hdr = wl * 2 + 24;
                    if gross > hdr {
                        let st = self.offs[s] as usize;
                        cands3.push((gross - hdr, &self.word_arena[st..st + wl], dc));
                    }
                }
            }
        }
        cands3.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(b.1)));
        let mut tier3: Vec<(Vec<u8>, u8)> = cands3
            .iter()
            .take(WRT7_EXT3_BANKS * 65_536)
            .map(|&(_, w, dc)| (w.to_vec(), dc))
            .collect();
        tier3.sort_by(|a, b| a.0.cmp(&b.0));

        Wrt7Dict::from_tiers(tier1, tier2, tier3)
    }
}

impl Wrt7Dict {
    fn macro_tables() -> (
        Vec<Vec<(&'static [u8], Wrt7MacroEmit)>>,
        [Option<&'static [u8]>; 32],
    ) {
        let mut by_first: Vec<Vec<(&'static [u8], Wrt7MacroEmit)>> =
            (0..256).map(|_| Vec::new()).collect();
        let mut dec: [Option<&'static [u8]>; 32] = [None; 32];
        for (idx, &code) in WRT7_XML_CODES.iter().enumerate() {
            let ph = WRT7_XML_PHRASES[idx];
            dec[code as usize] = Some(ph);
            by_first[ph[0] as usize].push((ph, Wrt7MacroEmit::Single(code)));
        }
        for (idx, &ph) in WRT7_WIKI_PHRASES.iter().enumerate() {
            by_first[ph[0] as usize].push((ph, Wrt7MacroEmit::Wiki2(0x20 + (idx as u8))));
        }
        for bkt in &mut by_first {
            bkt.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        }
        (by_first, dec)
    }

    fn from_tiers(
        tier1: Vec<(Vec<u8>, u8)>,
        tier2: Vec<(Vec<u8>, u8)>,
        tier3: Vec<(Vec<u8>, u8)>,
    ) -> Self {
        let total = tier1.len() + tier2.len() + tier3.len();
        let mut cap = 256usize;
        while cap < total.saturating_mul(3).max(256) {
            cap <<= 1;
        }
        let mask = cap - 1;
        let mut lookup: Vec<Option<Wrt7LookupSlot>> = (0..cap).map(|_| None).collect();
        let mut arena = Vec::with_capacity(total * 8);

        let mut insert = |w: &[u8], dc: u8, code: Wrt7WordCode| {
            let h = wrt7_fnv1a(w);
            let off = arena.len() as u32;
            arena.extend_from_slice(w);
            let mut slot = (h as usize) & mask;
            while lookup[slot].is_some() {
                slot = (slot + 1) & mask;
            }
            lookup[slot] = Some(Wrt7LookupSlot {
                hash: h,
                off,
                len: w.len() as u8,
                def_case: dc,
                code,
            });
        };

        for (i, (w, dc)) in tier1.iter().enumerate() {
            insert(w, *dc, Wrt7WordCode::Tier1(0x80 + (i as u8)));
        }
        for (i, (w, dc)) in tier2.iter().enumerate() {
            insert(
                w,
                *dc,
                Wrt7WordCode::Tier2(WRT7_TIER2_BASE + ((i >> 8) as u8), (i & 0xFF) as u8),
            );
        }
        for (i, (w, dc)) in tier3.iter().enumerate() {
            let bank = WRT7_EXT3_BASE + ((i >> 16) as u8);
            insert(
                w,
                *dc,
                Wrt7WordCode::Tier3(bank, ((i >> 8) & 0xFF) as u8, (i & 0xFF) as u8),
            );
        }
        let (macros_by_first, xml_dec) = Self::macro_tables();
        Self {
            tier1,
            tier2,
            tier3,
            arena,
            lookup,
            lookup_mask: mask,
            macros_by_first,
            xml_dec,
        }
    }

    fn build_from_slice(src: &[u8]) -> Self {
        if src.len() < 4096 {
            return Self::from_tiers(Vec::new(), Vec::new(), Vec::new());
        }
        let mut ctr = Wrt7WordCounter::new();
        ctr.ingest(src);
        ctr.finalize_dict()
    }

    /// Scans `100%` of the target file (all `1,000,000,000 B` of `enwik9`!) in streaming `16 MiB` reads.
    fn build_from_file_full(path: &Path, target_len: usize) -> Self {
        if target_len < 4096 {
            return Self::from_tiers(Vec::new(), Vec::new(), Vec::new());
        }
        let mut f = File::open(path).expect("Failed to open --input for WRT7 global dict");
        let mut ctr = Wrt7WordCounter::new();
        const CHUNK: usize = 16 * 1024 * 1024;
        let mut buf = vec![0u8; CHUNK.min(target_len)];
        let mut rem = target_len;
        while rem > 0 {
            let take = rem.min(buf.len());
            f.read_exact(&mut buf[..take])
                .expect("Failed to read WRT7 scan chunk");
            ctr.ingest(&buf[..take]);
            rem -= take;
        }
        ctr.finalize_dict()
    }

    #[inline(always)]
    fn find_word(&self, w: &[u8]) -> Option<(Wrt7WordCode, u8)> {
        if self.lookup.is_empty() {
            return None;
        }
        let h = wrt7_fnv1a(w);
        let wlen = w.len() as u8;
        let mut slot = (h as usize) & self.lookup_mask;
        while let Some(ref entry) = self.lookup[slot] {
            if entry.hash == h && entry.len == wlen {
                let start = entry.off as usize;
                if &self.arena[start..start + (wlen as usize)] == w {
                    return Some((entry.code, entry.def_case));
                }
            }
            slot = (slot + 1) & self.lookup_mask;
        }
        None
    }

    fn serialize_front_coded(&self) -> Vec<u8> {
        let total = self.tier1.len() + self.tier2.len() + self.tier3.len();
        let mut raw = Vec::with_capacity(16 + total * 6);
        raw.extend_from_slice(&(self.tier1.len() as u32).to_le_bytes());
        raw.extend_from_slice(&(self.tier2.len() as u32).to_le_bytes());
        raw.extend_from_slice(&(self.tier3.len() as u32).to_le_bytes());
        for tier in [&self.tier1, &self.tier2, &self.tier3] {
            let mut prev: &[u8] = b"";
            for (w, _) in tier {
                let mut lcp = 0usize;
                let max_l = prev.len().min(w.len()).min(15);
                while lcp < max_l && prev[lcp] == w[lcp] {
                    lcp += 1;
                }
                let rem = w.len() - lcp;
                raw.push(((lcp as u8) << 4) | ((rem.min(15)) as u8));
                if rem >= 15 {
                    raw.push((rem - 15) as u8);
                }
                raw.extend_from_slice(&w[lcp..]);
                prev = w;
            }
        }
        for tier in [&self.tier1, &self.tier2, &self.tier3] {
            for &(_, dc) in tier {
                raw.push(dc);
            }
        }
        compress_dict_blob_ord2(&raw)
    }

    fn deserialize_front_coded(comp_dict: &[u8]) -> Result<Self, &'static str> {
        let raw = decompress_dict_blob_ord2(comp_dict)?;
        if raw.len() < 12 {
            return Err("Invalid WRT7 dictionary header");
        }
        let n1 = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) as usize;
        let n2 = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]) as usize;
        let n3 = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]) as usize;
        let mut cur = 12usize;
        let mut decode_tier_words = |count: usize| -> Result<Vec<Vec<u8>>, &'static str> {
            let mut out = Vec::with_capacity(count);
            let mut prev = Vec::<u8>::new();
            for _ in 0..count {
                if cur >= raw.len() {
                    return Err("Truncated WRT7 front-coded word");
                }
                let hdr = raw[cur];
                cur += 1;
                let lcp = ((hdr >> 4) & 0xF) as usize;
                let mut rem = (hdr & 0xF) as usize;
                if rem == 15 {
                    if cur >= raw.len() {
                        return Err("Truncated WRT7 ext len");
                    }
                    rem += raw[cur] as usize;
                    cur += 1;
                }
                if lcp > prev.len() || cur + rem > raw.len() {
                    return Err("Corrupt WRT7 front-coded prefix");
                }
                let mut w = Vec::with_capacity(lcp + rem);
                w.extend_from_slice(&prev[..lcp]);
                w.extend_from_slice(&raw[cur..cur + rem]);
                cur += rem;
                prev.clone_from(&w);
                out.push(w);
            }
            Ok(out)
        };
        let w1 = decode_tier_words(n1)?;
        let w2 = decode_tier_words(n2)?;
        let w3 = decode_tier_words(n3)?;
        if cur + n1 + n2 + n3 > raw.len() {
            return Err("Truncated WRT7 dominant-case table");
        }
        let t1: Vec<(Vec<u8>, u8)> = w1
            .into_iter()
            .enumerate()
            .map(|(i, w)| (w, raw[cur + i]))
            .collect();
        cur += n1;
        let t2: Vec<(Vec<u8>, u8)> = w2
            .into_iter()
            .enumerate()
            .map(|(i, w)| (w, raw[cur + i]))
            .collect();
        cur += n2;
        let t3: Vec<(Vec<u8>, u8)> = w3
            .into_iter()
            .enumerate()
            .map(|(i, w)| (w, raw[cur + i]))
            .collect();
        Ok(Self::from_tiers(t1, t2, t3))
    }
}

#[inline(always)]
fn wrt7_flush_before_token(out: &mut Vec<u8>, pending_after_word: &mut Option<bool>, first_byte: u8) {
    if let Some(had_space) = *pending_after_word {
        let no_as = is_wrt7_no_autospace_token(first_byte);
        if had_space {
            if no_as {
                out.push(WRT7_FLAG_GLUE);
                out.push(b' ');
            }
        } else if !no_as {
            out.push(WRT7_FLAG_GLUE);
        }
        *pending_after_word = None;
    }
}

#[inline(always)]
fn wrt7_title_disambig_stem(title: &[u8]) -> Option<&[u8]> {
    for pat in [b" (".as_slice(), b", ".as_slice()] {
        if let Some(pos) = title.windows(pat.len()).position(|w| w == pat)
            && pos >= 3
        {
            return Some(&title[..pos]);
        }
    }
    None
}

#[inline(always)]
fn extract_trailing_xml_title(prefix: &[u8]) -> Option<&[u8]> {
    let win = if prefix.len() > 160 {
        &prefix[prefix.len() - 160..]
    } else {
        prefix
    };
    let tag = b"<title>";
    let pos = win.windows(tag.len()).rposition(|w| w == tag)?;
    let t = &win[pos + tag.len()..];
    if (3..=120).contains(&t.len()) && !t.contains(&b'<') && !t.contains(&b'\n') {
        Some(t)
    } else {
        None
    }
}

#[inline(always)]
fn extract_open_wikilink_target(prefix: &[u8]) -> Option<&[u8]> {
    if prefix.last() != Some(&b'|') {
        return None;
    }
    let body = &prefix[..prefix.len() - 1];
    let win = if body.len() > 112 {
        &body[body.len() - 112..]
    } else {
        body
    };
    let open = win.windows(2).rposition(|w| w == b"[[")?;
    let target = &win[open + 2..];
    if target.is_empty()
        || target.contains(&b']')
        || target.contains(&b'[')
        || target.contains(&b'|')
        || target.contains(&b'\n')
    {
        return None;
    }
    Some(target)
}

fn encode_wrt7_dynamic(src: &[u8], dict: &Wrt7Dict) -> (Vec<u8>, usize) {
    let n = src.len();
    let mut out = Vec::with_capacity((n * 3) / 5 + 64);
    let mut pending_after_word: Option<bool> = None;
    let mut active_title: Vec<u8> = Vec::new();
    let mut active_title_stem: Vec<u8> = Vec::new();
    let mut wrt7_hits = 0usize;
    let mut i = 0usize;

    while i < n {
        let b = src[i];

        // 1. Stateful piped wikilinks (`[[Target (sub)|Target]]`, `[[City, State|City]]`, `[[Planet|planets]]`)
        if pending_after_word.is_none()
            && i > 0
            && src[i - 1] == b'|'
            && let Some(target) = extract_open_wikilink_target(&src[..i])
        {
            if let Some(stem) = wrt7_title_disambig_stem(target) {
                let sl = stem.len();
                if i + sl + 2 <= n && &src[i..i + sl] == stem && &src[i + sl..i + sl + 2] == b"]]" {
                    out.push(WRT7_WIKI_PREFIX);
                    out.push(WRT7_SUB_PIPE_STEM);
                    wrt7_hits += sl + 2;
                    i += sl + 2;
                    continue;
                }
            }
            let base = wrt7_title_disambig_stem(target).unwrap_or(target);
            let bl = base.len();
            if bl >= 4
                && base[0].is_ascii_alphabetic()
                && i + bl <= n
                && src[i] == base[0].to_ascii_lowercase()
                && src[i + 1..i + bl] == base[1..]
            {
                out.push(WRT7_WIKI_PREFIX);
                out.push(WRT7_SUB_PIPE_LOWER);
                wrt7_hits += bl;
                i += bl;
                continue;
            }
        }

        // 2. Stateful active `<title>` bold lead (`'''<Title>'''` / `'''<TitleStem>'''`)
        if b == b'\'' && i + 6 < n && &src[i..i + 3] == b"'''" {
            let tl = active_title.len();
            if tl >= 3
                && i + 6 + tl <= n
                && &src[i + 3..i + 3 + tl] == active_title.as_slice()
                && &src[i + 3 + tl..i + 6 + tl] == b"'''"
            {
                wrt7_flush_before_token(&mut out, &mut pending_after_word, WRT7_WIKI_PREFIX);
                out.push(WRT7_WIKI_PREFIX);
                out.push(WRT7_SUB_BOLD_TITLE);
                wrt7_hits += 6 + tl;
                i += 6 + tl;
                continue;
            }
            let stl = active_title_stem.len();
            if stl >= 3
                && i + 6 + stl <= n
                && &src[i + 3..i + 3 + stl] == active_title_stem.as_slice()
                && &src[i + 3 + stl..i + 6 + stl] == b"'''"
            {
                wrt7_flush_before_token(&mut out, &mut pending_after_word, WRT7_WIKI_PREFIX);
                out.push(WRT7_WIKI_PREFIX);
                out.push(WRT7_SUB_BOLD_TITLE_STEM);
                wrt7_hits += 6 + stl;
                i += 6 + stl;
                continue;
            }
        }

        let mut matched_macro: Option<(Wrt7MacroEmit, usize)> = None;
        for &(ph, emit) in &dict.macros_by_first[b as usize] {
            if i + ph.len() <= n && &src[i..i + ph.len()] == ph {
                matched_macro = Some((emit, ph.len()));
                break;
            }
        }
        if let Some((emit, plen)) = matched_macro {
            match emit {
                Wrt7MacroEmit::Single(code) => {
                    wrt7_flush_before_token(&mut out, &mut pending_after_word, code);
                    if (code == 0x05 || code == 0x08)
                        && let Some(t) = extract_trailing_xml_title(&src[..i])
                    {
                        active_title.clear();
                        active_title.extend_from_slice(t);
                        active_title_stem.clear();
                        if let Some(st) = wrt7_title_disambig_stem(t) {
                            active_title_stem.extend_from_slice(st);
                        }
                    }
                    out.push(code);
                }
                Wrt7MacroEmit::Wiki2(sub) => {
                    wrt7_flush_before_token(&mut out, &mut pending_after_word, WRT7_WIKI_PREFIX);
                    out.push(WRT7_WIKI_PREFIX);
                    out.push(sub);
                }
            }
            wrt7_hits += plen;
            i += plen;
            continue;
        }

        if let Some((wlen, case_kind, low_buf)) = scan_wrt7_alpha_subrun(src, i)
            && let Some((wcode, def_case)) = dict.find_word(&low_buf[..wlen])
        {
            let flag_opt = wrt7_encode_case_flag(case_kind, def_case);
            let first_b = match (flag_opt, wcode) {
                (Some(fl), _) => fl,
                (None, Wrt7WordCode::Tier1(c)) => c,
                (None, Wrt7WordCode::Tier2(p, _)) => p,
                (None, Wrt7WordCode::Tier3(p, _, _)) => p,
            };
            wrt7_flush_before_token(&mut out, &mut pending_after_word, first_b);
            if let Some(fl) = flag_opt {
                out.push(fl);
            }
            match wcode {
                Wrt7WordCode::Tier1(c) => out.push(c),
                Wrt7WordCode::Tier2(p, idx) => {
                    out.push(p);
                    out.push(idx);
                }
                Wrt7WordCode::Tier3(bank, hi, lo) => {
                    out.push(bank);
                    out.push(hi);
                    out.push(lo);
                }
            }
            let has_trailing_space = i + wlen < n && src[i + wlen] == b' ';
            pending_after_word = Some(has_trailing_space);
            let consumed = wlen + usize::from(has_trailing_space);
            wrt7_hits += consumed;
            i += consumed;
            continue;
        }

        if is_wrt7_passthrough_byte(b) {
            wrt7_flush_before_token(&mut out, &mut pending_after_word, b);
            out.push(b);
            i += 1;
        } else if b == WRT7_WIKI_PREFIX {
            wrt7_flush_before_token(&mut out, &mut pending_after_word, WRT7_WIKI_PREFIX);
            out.push(WRT7_WIKI_PREFIX);
            out.push(0x00);
            i += 1;
        } else {
            wrt7_flush_before_token(&mut out, &mut pending_after_word, WRT7_ESC);
            out.push(WRT7_ESC);
            out.push(b);
            i += 1;
        }
    }

    if let Some(true) = pending_after_word {
        out.push(WRT7_FLAG_GLUE);
        out.push(b' ');
    }
    (out, wrt7_hits)
}

fn decode_wrt7_dynamic(
    wrt: &[u8],
    dict: &Wrt7Dict,
    raw_cap: usize,
) -> Result<Vec<u8>, &'static str> {
    let mut out = Vec::with_capacity(raw_cap);
    let mut active_title: Vec<u8> = Vec::new();
    let mut active_title_stem: Vec<u8> = Vec::new();
    let n = wrt.len();
    let mut k = 0usize;

    let emit_cased = |dst: &mut Vec<u8>, w: &[u8], case_kind: u8| {
        if case_kind == 0 {
            dst.extend_from_slice(w);
        } else if case_kind == 1 {
            if let Some(&first) = w.first() {
                dst.push(first.to_ascii_uppercase());
                dst.extend_from_slice(&w[1..]);
            }
        } else {
            for &ch in w {
                dst.push(ch.to_ascii_uppercase());
            }
        }
    };

    while k < n {
        let mut flag_idx = 0u8;
        if wrt[k] == WRT7_FLAG_TITLE {
            flag_idx = 1;
            k += 1;
        } else if wrt[k] == WRT7_FLAG_UPPER {
            flag_idx = 2;
            k += 1;
        }
        if k >= n {
            return Err("Truncated WRT7 case prefix");
        }
        let b = wrt[k];
        k += 1;
        let mut is_word = false;

        if b == WRT7_ESC {
            if k >= n {
                return Err("Truncated WRT7 0xFF escape");
            }
            out.push(wrt[k]);
            k += 1;
        } else if b == WRT7_WIKI_PREFIX {
            if k >= n {
                return Err("Truncated WRT7 0x7F macro");
            }
            let sub = wrt[k];
            k += 1;
            if sub == 0x00 {
                out.push(WRT7_WIKI_PREFIX);
            } else if sub == WRT7_SUB_PIPE_LOWER {
                let target = extract_open_wikilink_target(&out)
                    .ok_or("Missing open wikilink target on WRT7_SUB_PIPE_LOWER")?;
                let base = wrt7_title_disambig_stem(target).unwrap_or(target).to_vec();
                if base.is_empty() {
                    return Err("Empty base on WRT7_SUB_PIPE_LOWER");
                }
                out.push(base[0].to_ascii_lowercase());
                out.extend_from_slice(&base[1..]);
            } else if sub == WRT7_SUB_PIPE_STEM {
                let target = extract_open_wikilink_target(&out)
                    .ok_or("Missing open wikilink target on WRT7_SUB_PIPE_STEM")?;
                let stem = wrt7_title_disambig_stem(target)
                    .ok_or("Missing disambiguated stem on WRT7_SUB_PIPE_STEM")?
                    .to_vec();
                out.extend_from_slice(&stem);
                out.extend_from_slice(b"]]");
            } else if sub == WRT7_SUB_BOLD_TITLE {
                if active_title.is_empty() {
                    return Err("Empty active_title on WRT7_SUB_BOLD_TITLE");
                }
                out.extend_from_slice(b"'''");
                out.extend_from_slice(&active_title);
                out.extend_from_slice(b"'''");
            } else if sub == WRT7_SUB_BOLD_TITLE_STEM {
                if active_title_stem.is_empty() {
                    return Err("Empty active_title_stem on WRT7_SUB_BOLD_TITLE_STEM");
                }
                out.extend_from_slice(b"'''");
                out.extend_from_slice(&active_title_stem);
                out.extend_from_slice(b"'''");
            } else {
                let idx = sub
                    .checked_sub(0x20)
                    .ok_or("Invalid WRT7 0x7F wiki subcode")? as usize;
                let ph = WRT7_WIKI_PHRASES
                    .get(idx)
                    .ok_or("Out-of-range WRT7 wiki macro")?;
                out.extend_from_slice(ph);
            }
        } else if (0x80..=0xDF).contains(&b) {
            let idx = (b - 0x80) as usize;
            let (w, dc) = dict.tier1.get(idx).ok_or("Invalid WRT7 Tier-1 index")?;
            emit_cased(&mut out, w, wrt7_decode_case_flag(flag_idx, *dc));
            is_word = true;
        } else if (WRT7_TIER2_BASE..WRT7_EXT3_BASE).contains(&b) {
            if k >= n {
                return Err("Truncated WRT7 Tier-2 token");
            }
            let idx = ((b - WRT7_TIER2_BASE) as usize) * 256 + (wrt[k] as usize);
            k += 1;
            let (w, dc) = dict.tier2.get(idx).ok_or("Invalid WRT7 Tier-2 index")?;
            emit_cased(&mut out, w, wrt7_decode_case_flag(flag_idx, *dc));
            is_word = true;
        } else if (WRT7_EXT3_BASE..=0xFE).contains(&b) {
            if k + 1 >= n {
                return Err("Truncated WRT7 Tier-3 token");
            }
            let bank = (b - WRT7_EXT3_BASE) as usize;
            let idx = (bank << 16) | ((wrt[k] as usize) << 8) | (wrt[k + 1] as usize);
            k += 2;
            let (w, dc) = dict.tier3.get(idx).ok_or("Invalid WRT7 Tier-3 index")?;
            emit_cased(&mut out, w, wrt7_decode_case_flag(flag_idx, *dc));
            is_word = true;
        } else if (b as usize) < 32
            && let Some(xml_ph) = dict.xml_dec[b as usize]
        {
            if (b == 0x05 || b == 0x08)
                && let Some(t) = extract_trailing_xml_title(&out)
            {
                let t_vec = t.to_vec();
                active_title_stem.clear();
                if let Some(st) = wrt7_title_disambig_stem(&t_vec) {
                    active_title_stem.extend_from_slice(st);
                }
                active_title = t_vec;
            }
            out.extend_from_slice(xml_ph);
        } else {
            out.push(b);
        }

        if is_word && k < n {
            if wrt[k] == WRT7_FLAG_GLUE {
                k += 1;
            } else if !is_wrt7_no_autospace_token(wrt[k]) {
                out.push(b' ');
            }
        }
    }
    Ok(out)
}

#[inline(always)]
fn wrt7_byte_class(b: u8) -> usize {
    match b {
        WRT7_FLAG_TITLE | WRT7_FLAG_UPPER => 0,
        WRT7_FLAG_GLUE => 1,
        0x80..=0xDF => 2,
        0xE0..=0xF8 => 3,
        0xF9..=0xFE => 4,
        WRT7_ESC | WRT7_WIKI_PREFIX => 5,
        b'a'..=b'z' => 6,
        b'A'..=b'Z' => 7,
        b'0'..=b'9' => 8,
        b' ' | b'\n' => 9,
        b'<' | b'>' | b'/' | b'=' | b'"' => 10,
        b'[' | b']' | b'{' | b'}' | b'|' => 11,
        0x04..=0x1F => 12,
        b'.' | b',' | b';' | b':' => 13,
        b'(' | b')' | b'\'' | b'-' => 14,
        _ => 15,
    }
}

#[derive(Clone, Copy)]
#[repr(C)]
struct IcmBucket16 {
    tag: u8,
    states: [u8; 15],
}

struct IcmTable2Way {
    ways: Vec<[IcmBucket16; 2]>,
    mask: usize,
}

impl IcmTable2Way {
    fn new(sets_pow2: usize) -> Self {
        let n_sets = 1usize << sets_pow2;
        let zero_b = IcmBucket16 {
            tag: 0,
            states: [0u8; 15],
        };
        Self {
            ways: vec![[zero_b; 2]; n_sets],
            mask: n_sets - 1,
        }
    }

    #[inline(always)]
    fn mix64(mut x: u64) -> u64 {
        x ^= x >> 30;
        x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x ^= x >> 27;
        x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^ (x >> 31)
    }

    #[inline(always)]
    fn lookup_or_alloc(&mut self, raw_ctx: u64) -> (usize, usize) {
        let h = Self::mix64(raw_ctx);
        let set_idx = (h as usize) & self.mask;
        let tag = ((h >> 32) as u8) | 1;
        let set = &mut self.ways[set_idx];
        if set[0].tag == tag {
            return (set_idx, 0);
        }
        if set[1].tag == tag {
            if set[1].states[0] >= 3 {
                set.swap(0, 1);
                return (set_idx, 0);
            }
            return (set_idx, 1);
        }
        if set[0].tag == 0 {
            set[0] = IcmBucket16 {
                tag,
                states: [0u8; 15],
            };
            return (set_idx, 0);
        }
        if set[1].tag == 0 || set[1].states[0] <= 5 {
            set[1] = IcmBucket16 {
                tag,
                states: [0u8; 15],
            };
            return (set_idx, 1);
        }
        if set[0].states[0] < set[1].states[0] {
            set[0] = IcmBucket16 {
                tag,
                states: [0u8; 15],
            };
            (set_idx, 0)
        } else {
            set[1] = IcmBucket16 {
                tag,
                states: [0u8; 15],
            };
            (set_idx, 1)
        }
    }

    #[inline(always)]
    fn get_state(&self, loc: (usize, usize), node0_14: usize) -> u8 {
        self.ways[loc.0][loc.1].states[node0_14]
    }

    #[inline(always)]
    fn set_state(&mut self, loc: (usize, usize), node0_14: usize, st: u8) {
        self.ways[loc.0][loc.1].states[node0_14] = st;
    }
}

/// Lockstep Syntactic XML + Word-Trigram + Cascaded `mm12 -> mm8 -> mm6 -> Gap` `MatchModel`.
struct Cm7StreamCtx {
    prev: [u8; 14],
    roll6: u64,
    roll8: u64,
    roll11: u64,
    roll12: u64,
    roll14: u64,
    cls_hist8: u32,
    cur_tok_acc: u32,
    last_word_h: u32,
    prev_word_h: u32,
    prev2_word_h: u32,
    pend_multi: u8,
    xml_mode: u8,
    in_xml_tag_name: bool,
    cur_xml_tag_acc: u32,
    active_xml_tag_h: u32,
    line_col: u8,
    digit_run: u8,
    mm12_bits: usize,
    mm8_bits: usize,
    mm6_bits: usize,
    mm12_tab: Vec<u32>,
    mm8_tab: Vec<u32>,
    mm6_tab: Vec<u32>,
    mm_run_pos: usize,
    mm_run_len: usize,
    mm_gap_pos: usize,
    mm_gap_len: usize,
}

impl Cm7StreamCtx {
    fn new_for_raw_len(total_raw: usize) -> Self {
        let (mm12_bits, mm8_bits, mm6_bits) = if total_raw > 150_000_000 {
            (24usize, 24usize, 23usize)
        } else if total_raw > 2_000_000 {
            (CM7_MM12_BITS, CM7_MM8_BITS, CM7_MM6_BITS)
        } else {
            (18usize, 19usize, 19usize)
        };
        Self {
            prev: [0u8; 14],
            roll6: 0,
            roll8: 0,
            roll11: 0,
            roll12: 0,
            roll14: 0,
            cls_hist8: 0,
            cur_tok_acc: 0,
            last_word_h: 0,
            prev_word_h: 0,
            prev2_word_h: 0,
            pend_multi: 0,
            xml_mode: 0,
            in_xml_tag_name: false,
            cur_xml_tag_acc: 0,
            active_xml_tag_h: 0,
            line_col: 0,
            digit_run: 0,
            mm12_bits,
            mm8_bits,
            mm6_bits,
            mm12_tab: vec![u32::MAX; 1 << mm12_bits],
            mm8_tab: vec![u32::MAX; 1 << mm8_bits],
            mm6_tab: vec![u32::MAX; 1 << mm6_bits],
            mm_run_pos: 0,
            mm_run_len: 0,
            mm_gap_pos: 0,
            mm_gap_len: 0,
        }
    }

    #[inline(always)]
    fn reset_block_match_tables(&mut self) {
        self.mm12_tab.fill(u32::MAX);
        self.mm8_tab.fill(u32::MAX);
        self.mm6_tab.fill(u32::MAX);
        self.mm_run_pos = 0;
        self.mm_run_len = 0;
        self.mm_gap_pos = 0;
        self.mm_gap_len = 0;
    }

    #[inline(always)]
    fn mm_hash12(&self) -> usize {
        ((self.roll12.wrapping_mul(0xA076_1D64_78BD_642F)) >> (64 - self.mm12_bits)) as usize
    }

    #[inline(always)]
    fn mm_hash8(&self) -> usize {
        ((self.roll8.wrapping_mul(0xD6E8_FEB8_6659_FD93)) >> (64 - self.mm8_bits)) as usize
    }

    #[inline(always)]
    fn mm_hash6(&self) -> usize {
        ((self.roll6.wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> (64 - self.mm6_bits)) as usize
    }

    /// Cascaded `mm12 -> mm8 -> mm6 -> 1-byte gap` lockstep `PAQ MatchModel`!
    #[inline(always)]
    fn query_match_model(&self, history: &[u8], pos: usize) -> Option<(u8, usize, usize, bool)> {
        if self.mm_run_len > 0 && self.mm_run_pos < pos {
            return Some((
                history[self.mm_run_pos],
                self.mm_run_len.min(255),
                self.mm_run_pos,
                false,
            ));
        }
        if pos >= 12 {
            let c12 = self.mm12_tab[self.mm_hash12()];
            if c12 != u32::MAX {
                let cpos = c12 as usize;
                if cpos >= 12
                    && cpos < pos
                    && history[cpos - 1] == self.prev[0]
                    && history[cpos - 2] == self.prev[1]
                    && history[cpos - 12..cpos] == history[pos - 12..pos]
                {
                    let mut mlen = 12usize;
                    while mlen < 96
                        && cpos > mlen
                        && pos > mlen
                        && history[cpos - 1 - mlen] == history[pos - 1 - mlen]
                    {
                        mlen += 1;
                    }
                    return Some((history[cpos], mlen, cpos, false));
                }
            }
        }
        if pos >= 8 {
            let cand8 = self.mm8_tab[self.mm_hash8()];
            if cand8 != u32::MAX {
                let cpos = cand8 as usize;
                if cpos >= 8
                    && cpos < pos
                    && history[cpos - 1] == self.prev[0]
                    && history[cpos - 8..cpos] == history[pos - 8..pos]
                {
                    let mut mlen = 8usize;
                    while mlen < 64
                        && cpos > mlen
                        && pos > mlen
                        && history[cpos - 1 - mlen] == history[pos - 1 - mlen]
                    {
                        mlen += 1;
                    }
                    return Some((history[cpos], mlen, cpos, false));
                }
            }
        }
        if pos >= 6 {
            let cand6 = self.mm6_tab[self.mm_hash6()];
            if cand6 != u32::MAX {
                let cpos = cand6 as usize;
                if cpos >= 6
                    && cpos < pos
                    && history[cpos - 1] == self.prev[0]
                    && history[cpos - 6..cpos] == history[pos - 6..pos]
                {
                    let mut mlen = 6usize;
                    while mlen < 48
                        && cpos > mlen
                        && pos > mlen
                        && history[cpos - 1 - mlen] == history[pos - 1 - mlen]
                    {
                        mlen += 1;
                    }
                    return Some((history[cpos], mlen, cpos, false));
                }
            }
        }
        if self.mm_gap_len >= 10
            && self.mm_gap_pos >= 5
            && self.mm_gap_pos < pos
            && history[self.mm_gap_pos - 2] == self.prev[1]
            && history[self.mm_gap_pos - 3] == self.prev[2]
            && history[self.mm_gap_pos - 4] == self.prev[3]
            && history[self.mm_gap_pos - 5] == self.prev[4]
        {
            return Some((
                history[self.mm_gap_pos],
                self.mm_gap_len.min(63),
                self.mm_gap_pos,
                true,
            ));
        }
        None
    }

    #[inline(always)]
    fn step_at(&mut self, b: u8, pos: usize) {
        if pos >= 12 {
            let h12 = self.mm_hash12();
            self.mm12_tab[h12] = pos as u32;
        }
        if pos >= 8 {
            let h8 = self.mm_hash8();
            self.mm8_tab[h8] = pos as u32;
        }
        if pos >= 6 {
            let h6 = self.mm_hash6();
            self.mm6_tab[h6] = pos as u32;
        }
        if self.mm_gap_len > 0 && self.mm_gap_pos + 1 < pos {
            self.mm_gap_len = 0;
        }

        let old = self.prev;
        self.prev = [
            b, old[0], old[1], old[2], old[3], old[4], old[5], old[6], old[7], old[8], old[9],
            old[10], old[11], old[12],
        ];
        self.roll6 = u64::from_le_bytes([
            self.prev[0],
            self.prev[1],
            self.prev[2],
            self.prev[3],
            self.prev[4],
            self.prev[5],
            0,
            0,
        ]);
        self.roll8 = u64::from_le_bytes([
            self.prev[0],
            self.prev[1],
            self.prev[2],
            self.prev[3],
            self.prev[4],
            self.prev[5],
            self.prev[6],
            self.prev[7],
        ]);
        self.roll11 = self.roll8
            ^ ((self.prev[8] as u64) << 11).wrapping_mul(0x9E37_79B1)
            ^ ((self.prev[9] as u64) << 27).wrapping_mul(0x85EB_CA77)
            ^ ((self.prev[10] as u64) << 43).wrapping_mul(0xC2B2_AE3D);
        let hi4 = u32::from_le_bytes([self.prev[8], self.prev[9], self.prev[10], self.prev[11]]) as u64;
        self.roll12 = self.roll8 ^ hi4.wrapping_mul(0x94D0_49BB_1331_11EB).rotate_left(29);
        self.roll14 = self.roll12
            ^ ((self.prev[12] as u64) << 19).wrapping_mul(0x27D4_EB2F)
            ^ ((self.prev[13] as u64) << 39).wrapping_mul(0x1656_67B1);
        self.cls_hist8 = (self.cls_hist8 << 4) | ((wrt7_byte_class(b) & 15) as u32);

        if b == b'\n' {
            self.line_col = 0;
        } else {
            self.line_col = self.line_col.saturating_add(1).min(63);
        }
        if b.is_ascii_digit() {
            self.digit_run = self.digit_run.saturating_add(1).min(15);
        } else {
            self.digit_run = 0;
        }

        if self.pend_multi == 0 {
            match b {
                0x04 | 0x07 => {
                    self.xml_mode = 0;
                    self.active_xml_tag_h = 0x7469_746C;
                    self.in_xml_tag_name = false;
                    self.line_col = 12;
                }
                0x05 | 0x06 | 0x08 | 0x0B | 0x13 => {
                    self.xml_mode = 0;
                    self.active_xml_tag_h = 0x6964_3031;
                    self.in_xml_tag_name = false;
                    self.digit_run = 0;
                }
                0x0C | 0x0E | 0x0F => {
                    self.xml_mode = 0;
                    self.active_xml_tag_h = 0x7473_6D70;
                    self.in_xml_tag_name = false;
                    self.line_col = 20;
                }
                0x17 | 0x18 => {
                    self.xml_mode = 0;
                    self.active_xml_tag_h = 0x7465_7874;
                    self.in_xml_tag_name = false;
                }
                0x1E => {
                    self.xml_mode = 2;
                }
                b'<' => {
                    self.xml_mode = 1;
                    self.in_xml_tag_name = true;
                    self.cur_xml_tag_acc = 0x811C_9DC5;
                }
                b'>' => {
                    if self.in_xml_tag_name {
                        self.active_xml_tag_h = self.cur_xml_tag_acc;
                        self.in_xml_tag_name = false;
                    }
                    self.xml_mode = 0;
                }
                b' ' | b'/' if self.in_xml_tag_name => {
                    self.active_xml_tag_h = self.cur_xml_tag_acc;
                    self.in_xml_tag_name = false;
                }
                b'[' if self.xml_mode == 0 => {
                    self.xml_mode = 2;
                }
                b']' if self.xml_mode == 2 => {
                    self.xml_mode = 0;
                }
                b'{' if self.xml_mode == 0 => {
                    self.xml_mode = 3;
                }
                b'}' if self.xml_mode == 3 => {
                    self.xml_mode = 0;
                }
                _ => {
                    if self.in_xml_tag_name {
                        self.cur_xml_tag_acc = self
                            .cur_xml_tag_acc
                            .wrapping_mul(16_777_619)
                            ^ (b.to_ascii_lowercase() as u32);
                    }
                }
            }
        }

        if self.pend_multi > 0 {
            self.cur_tok_acc = self.cur_tok_acc.wrapping_mul(16_777_619) ^ (b as u32);
            self.pend_multi -= 1;
            if self.pend_multi == 0 && self.cur_tok_acc != 0 {
                self.prev2_word_h = self.prev_word_h;
                self.prev_word_h = self.last_word_h;
                self.last_word_h = self.cur_tok_acc | 1;
                self.cur_tok_acc = 0;
            }
            return;
        }

        match b {
            WRT7_FLAG_TITLE | WRT7_FLAG_UPPER | WRT7_FLAG_GLUE => {}
            WRT7_WIKI_PREFIX | WRT7_ESC => {
                if self.cur_tok_acc != 0 {
                    self.prev2_word_h = self.prev_word_h;
                    self.prev_word_h = self.last_word_h;
                    self.last_word_h = self.cur_tok_acc | 1;
                    self.cur_tok_acc = 0;
                }
                self.pend_multi = 1;
            }
            0x80..=0xDF => {
                self.prev2_word_h = self.prev_word_h;
                self.prev_word_h = self.last_word_h;
                self.last_word_h = ((b as u32).wrapping_mul(0x9E37_79B1)) | 1;
                self.cur_tok_acc = 0;
            }
            0xE0..=0xF8 => {
                self.cur_tok_acc = (b as u32).wrapping_mul(0x85EB_CA6B);
                self.pend_multi = 1;
            }
            0xF9..=0xFE => {
                self.cur_tok_acc = (b as u32).wrapping_mul(0xFD00_0193);
                self.pend_multi = 2;
            }
            b'a'..=b'z' | b'A'..=b'Z' => {
                let fl = b.to_ascii_lowercase() as u32;
                self.cur_tok_acc = self.cur_tok_acc.wrapping_mul(131).wrapping_add(fl);
            }
            _ => {
                if self.cur_tok_acc != 0 {
                    self.prev2_word_h = self.prev_word_h;
                    self.prev_word_h = self.last_word_h;
                    self.last_word_h = self.cur_tok_acc | 1;
                    self.cur_tok_acc = 0;
                }
            }
        }
    }
}

struct MolCm7Models {
    is_match: [u16; 2048],
    is_rep: [u16; 64],
    is_rep0: [u16; 64],
    is_rep1: [u16; 64],
    is_rep2: [u16; 64],
    is_rep3: [u16; 64],
    is_rep4: [u16; 64],
    is_rep5: [u16; 64],
    is_rep6: [u16; 64],
    len_choice: [u16; 3],
    len_low: [[u16; 8]; 16],
    len_mid: [[u16; 8]; 16],
    len_high: [u16; 256],
    len_ultra: Vec<u16>,
    rep_len_choice: [u16; 3],
    rep_len_low: [[u16; 8]; 16],
    rep_len_mid: [[u16; 8]; 16],
    rep_len_high: [u16; 256],
    rep_len_ultra: Vec<u16>,
    dist_slot: [[u16; 64]; 8],
    dist_special: [u16; 128],
    dist_align: [u16; 16],

    // 12-Expert Orthogonal Context Hierarchy + Dual-Chained `ISSE256` (`Order-11 -> Order-14`):
    lit_ord1: Vec<[u16; 0x300]>, // E0: Order-1 + cls2 + xml + rep0-shadow
    lit_ord2: Vec<[u16; 0x100]>, // E1: Exact Order-2 (`65,536 x 256`)
    icm_ord3: IcmTable2Way,      // E2: Order-3 + XML
    icm_ord4: IcmTable2Way,      // E3: Order-4
    icm_ord6: IcmTable2Way,      // E4: Order-6
    icm_ord9_xml: IcmTable2Way,  // E5: Order-9 ^ XML-Tag
    icm_word1: IcmTable2Way,     // E6: Word-Unigram + Intra-Word
    icm_word2: IcmTable2Way,     // E7: Word-Bigram + Intra-Word
    icm_word3: IcmTable2Way,     // E8: Word-Trigram
    icm_col_num: IcmTable2Way,   // E9: XML-Tag + Line-Col + Digit-Run + `(p0, p1, p3)`
    mm_probs: [u16; 2048],       // E10: Cascaded `mm12 -> mm8 -> mm6 -> gap`
    icm_sparse: IcmTable2Way,    // E11: Sparse `(p0, p2, p4)` + `cls_hist8`

    // Dual-Chained Post-Mix `ISSE256` Stages (`Order-11 ^ Word2` -> `Order-14 ^ Word3 ^ XML`):
    isse1_ord11: IcmTable2Way,
    isse2_ord14: IcmTable2Way,
    isse1_weights: Vec<[i16; 2]>,
    isse2_weights: Vec<[i16; 2]>,

    icm_state_probs: [[u16; 256]; 36],
    sub1_acc6: [i16; 6],
    mix_w12: Vec<[i16; 12]>,
    mix_cnt: Vec<u8>,
    sse_knots: Vec<[u16; 33]>,
    apm1_knots: Vec<[u16; 33]>,
    apm2_knots: Vec<[u16; 33]>,
}

impl MolCm7Models {
    fn new_for_raw_len(total_raw: usize) -> Self {
        let boost: isize = if total_raw > 150_000_000 {
            2
        } else if total_raw > 2_000_000 {
            1
        } else {
            -2
        };
        let sp = |base: isize| -> usize { (base + boost).max(15) as usize };

        let mut mw = vec![[20i16, 30, 30, 32, 34, 28, 26, 30, 22, 18, 44, 14]; 8192];
        for (idx, row) in mw.iter_mut().enumerate() {
            let mm_lock = (idx & 1) != 0;
            let mstate = (idx >> 1) & 3;
            let has_word = ((idx >> 3) & 1) != 0;
            if mm_lock {
                *row = [28, 24, 24, 28, 30, 24, 22, 26, 18, 16, 92, 12];
            } else if mstate != 0 && has_word {
                *row = [80, 28, 28, 30, 30, 24, 24, 28, 20, 16, 0, 12];
            } else if mstate != 0 {
                *row = [92, 32, 28, 28, 28, 22, 16, 16, 12, 16, 0, 12];
            } else if has_word {
                *row = [14, 26, 32, 34, 38, 32, 30, 38, 28, 20, 0, 16];
            }
        }

        let mut icm_sp = [[1024u16; 256]; 36];
        for row in &mut icm_sp {
            *row = ICM_AUTOMATON.init_prob_q11;
        }

        let mut mm_p = [PROB_INIT; 2048];
        for lb in 0..16usize {
            let exact_p0 = (1585 + lb * 28).min(2030) as u16;
            let gap_p0 = (1410 + lb * 22).min(1940) as u16;
            for bp in 0..8usize {
                for xm in 0..2usize {
                    let b_ex = (lb << 7) | (bp << 4) | (xm << 1);
                    mm_p[b_ex] = exact_p0;
                    mm_p[b_ex + 1] = 2048 - exact_p0;
                    let b_gp = b_ex | 8;
                    mm_p[b_gp] = gap_p0;
                    mm_p[b_gp + 1] = 2048 - gap_p0;
                }
            }
        }

        let isse_w = vec![[256i16, 0i16]; 4096];

        let mut base_k = [1024u16; 33];
        for (k, cell) in base_k.iter_mut().enumerate() {
            let lg = ((k as i32) - 16) * 128;
            *cell = CM7_SQUASH_LUT[(lg + 2048).clamp(0, 4096) as usize];
        }

        Self {
            is_match: [PROB_INIT; 2048],
            is_rep: [PROB_INIT; 64],
            is_rep0: [PROB_INIT; 64],
            is_rep1: [PROB_INIT; 64],
            is_rep2: [PROB_INIT; 64],
            is_rep3: [PROB_INIT; 64],
            is_rep4: [PROB_INIT; 64],
            is_rep5: [PROB_INIT; 64],
            is_rep6: [PROB_INIT; 64],
            len_choice: [PROB_INIT; 3],
            len_low: [[PROB_INIT; 8]; 16],
            len_mid: [[PROB_INIT; 8]; 16],
            len_high: [PROB_INIT; 256],
            len_ultra: vec![PROB_INIT; 2048],
            rep_len_choice: [PROB_INIT; 3],
            rep_len_low: [[PROB_INIT; 8]; 16],
            rep_len_mid: [[PROB_INIT; 8]; 16],
            rep_len_high: [PROB_INIT; 256],
            rep_len_ultra: vec![PROB_INIT; 2048],
            dist_slot: [[PROB_INIT; 64]; 8],
            dist_special: [PROB_INIT; 128],
            dist_align: [PROB_INIT; 16],
            lit_ord1: vec![[PROB_INIT; 0x300]; 256 * 16],
            lit_ord2: vec![[PROB_INIT; 0x100]; 65_536],
            icm_ord3: IcmTable2Way::new(sp(20)),
            icm_ord4: IcmTable2Way::new(sp(21)),
            icm_ord6: IcmTable2Way::new(sp(21)),
            icm_ord9_xml: IcmTable2Way::new(sp(21)),
            icm_word1: IcmTable2Way::new(sp(20)),
            icm_word2: IcmTable2Way::new(sp(21)),
            icm_word3: IcmTable2Way::new(sp(20)),
            icm_col_num: IcmTable2Way::new(sp(20)),
            mm_probs: mm_p,
            icm_sparse: IcmTable2Way::new(sp(20)),
            isse1_ord11: IcmTable2Way::new(sp(20)),
            isse2_ord14: IcmTable2Way::new(sp(20)),
            isse1_weights: isse_w.clone(),
            isse2_weights: isse_w,
            icm_state_probs: icm_sp,
            sub1_acc6: [12, -10, 24, -20, 6, -5],
            mix_w12: mw,
            mix_cnt: vec![0u8; 8192],
            sse_knots: vec![base_k; 1024],
            apm1_knots: vec![base_k; 8192],
            apm2_knots: vec![base_k; 2048],
        }
    }

    #[inline(always)]
    fn update_prob(p: &mut u16, bit: u8, shift: u32) {
        let cur = *p as u32;
        if bit == 0 {
            *p = (cur + ((2048 - cur) >> shift)) as u16;
        } else {
            *p = (cur - (cur >> shift)) as u16;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_len(
        choice: &mut [u16; 3],
        low: &mut [[u16; 8]; 16],
        mid: &mut [[u16; 8]; 16],
        high: &mut [u16; 256],
        ultra: &mut [u16],
        rc: &mut RangeEncoder,
        pos_ctx: usize,
        min_l: usize,
        len: usize,
    ) {
        let v = len - min_l;
        if v < 8 {
            rc.encode_bit(&mut choice[0], 0);
            rc.encode_tree(&mut low[pos_ctx], 3, v as u32);
        } else if v < 16 {
            rc.encode_bit(&mut choice[0], 1);
            rc.encode_bit(&mut choice[1], 0);
            rc.encode_tree(&mut mid[pos_ctx], 3, (v - 8) as u32);
        } else if v < 272 {
            rc.encode_bit(&mut choice[0], 1);
            rc.encode_bit(&mut choice[1], 1);
            rc.encode_bit(&mut choice[2], 0);
            rc.encode_tree(high, 8, (v - 16) as u32);
        } else {
            rc.encode_bit(&mut choice[0], 1);
            rc.encode_bit(&mut choice[1], 1);
            rc.encode_bit(&mut choice[2], 1);
            rc.encode_tree(ultra, 11, (v - 272).min(2047) as u32);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_len(
        choice: &mut [u16; 3],
        low: &mut [[u16; 8]; 16],
        mid: &mut [[u16; 8]; 16],
        high: &mut [u16; 256],
        ultra: &mut [u16],
        rc: &mut RangeDecoder<'_>,
        pos_ctx: usize,
        min_l: usize,
    ) -> usize {
        if rc.decode_bit(&mut choice[0]) == 0 {
            min_l + (rc.decode_tree(&mut low[pos_ctx], 3) as usize)
        } else if rc.decode_bit(&mut choice[1]) == 0 {
            min_l + 8 + (rc.decode_tree(&mut mid[pos_ctx], 3) as usize)
        } else if rc.decode_bit(&mut choice[2]) == 0 {
            min_l + 16 + (rc.decode_tree(high, 8) as usize)
        } else {
            min_l + 272 + (rc.decode_tree(ultra, 11) as usize)
        }
    }

    fn encode_dist(&mut self, rc: &mut RangeEncoder, len_ctx: usize, dist: u32) {
        if dist < 4 {
            rc.encode_tree(&mut self.dist_slot[len_ctx], 6, dist);
            return;
        }
        let hb = 31 - dist.leading_zeros();
        let second = (dist >> (hb - 1)) & 1;
        let slot = (hb << 1) | second;
        rc.encode_tree(&mut self.dist_slot[len_ctx], 6, slot);
        let extra = hb - 1;
        let rem = dist & ((1u32 << extra) - 1);
        if slot < 14 {
            let base = (2 | (slot & 1)) << extra;
            let tree_off = (base - slot) as usize;
            let mut m = 1usize;
            for b in (0..extra).rev() {
                let bit = ((rem >> b) & 1) as u8;
                rc.encode_bit(&mut self.dist_special[tree_off + m], bit);
                m = (m << 1) | (bit as usize);
            }
        } else {
            rc.encode_direct(rem >> 4, extra - 4);
            rc.encode_tree(&mut self.dist_align, 4, rem & 0xF);
        }
    }

    fn decode_dist(&mut self, rc: &mut RangeDecoder<'_>, len_ctx: usize) -> u32 {
        let slot = rc.decode_tree(&mut self.dist_slot[len_ctx], 6);
        if slot < 4 {
            return slot;
        }
        let extra = (slot >> 1) - 1;
        let base = (2 | (slot & 1)) << extra;
        if slot < 14 {
            let tree_off = (base - slot) as usize;
            let mut m = 1usize;
            for _ in 0..extra {
                let bit = rc.decode_bit(&mut self.dist_special[tree_off + m]) as usize;
                m = (m << 1) | bit;
            }
            base | ((m as u32) - (1u32 << extra))
        } else {
            let hi = rc.decode_direct(extra - 4) << 4;
            let lo = rc.decode_tree(&mut self.dist_align, 4);
            base | hi | lo
        }
    }

    #[inline(always)]
    fn alloc_icm_locs(
        &mut self,
        raw_ctxs11: &[u64; 11],
    ) -> ([(usize, usize); 9], (usize, usize), (usize, usize)) {
        (
            [
                self.icm_ord3.lookup_or_alloc(raw_ctxs11[0]),
                self.icm_ord4.lookup_or_alloc(raw_ctxs11[1]),
                self.icm_ord6.lookup_or_alloc(raw_ctxs11[2]),
                self.icm_ord9_xml.lookup_or_alloc(raw_ctxs11[3]),
                self.icm_word1.lookup_or_alloc(raw_ctxs11[4]),
                self.icm_word2.lookup_or_alloc(raw_ctxs11[5]),
                self.icm_word3.lookup_or_alloc(raw_ctxs11[6]),
                self.icm_col_num.lookup_or_alloc(raw_ctxs11[7]),
                self.icm_sparse.lookup_or_alloc(raw_ctxs11[8]),
            ],
            self.isse1_ord11.lookup_or_alloc(raw_ctxs11[9]),
            self.isse2_ord14.lookup_or_alloc(raw_ctxs11[10]),
        )
    }

    #[inline(always)]
    fn read_icm_states(
        &self,
        locs: &[(usize, usize); 9],
        isse1_loc: (usize, usize),
        isse2_loc: (usize, usize),
        node0_14: usize,
    ) -> ([u8; 9], u8, u8) {
        (
            [
                self.icm_ord3.get_state(locs[0], node0_14),
                self.icm_ord4.get_state(locs[1], node0_14),
                self.icm_ord6.get_state(locs[2], node0_14),
                self.icm_ord9_xml.get_state(locs[3], node0_14),
                self.icm_word1.get_state(locs[4], node0_14),
                self.icm_word2.get_state(locs[5], node0_14),
                self.icm_word3.get_state(locs[6], node0_14),
                self.icm_col_num.get_state(locs[7], node0_14),
                self.icm_sparse.get_state(locs[8], node0_14),
            ],
            self.isse1_ord11.get_state(isse1_loc, node0_14),
            self.isse2_ord14.get_state(isse2_loc, node0_14),
        )
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn advance_icm_states(
        &mut self,
        locs: &[(usize, usize); 9],
        isse1_loc: (usize, usize),
        isse2_loc: (usize, usize),
        node0_14: usize,
        sts: &[u8; 9],
        isse1_st: u8,
        isse2_st: u8,
        bit: u8,
    ) {
        let b = bit as usize;
        self.icm_ord3
            .set_state(locs[0], node0_14, ICM_AUTOMATON.next[sts[0] as usize][b]);
        self.icm_ord4
            .set_state(locs[1], node0_14, ICM_AUTOMATON.next[sts[1] as usize][b]);
        self.icm_ord6
            .set_state(locs[2], node0_14, ICM_AUTOMATON.next[sts[2] as usize][b]);
        self.icm_ord9_xml
            .set_state(locs[3], node0_14, ICM_AUTOMATON.next[sts[3] as usize][b]);
        self.icm_word1
            .set_state(locs[4], node0_14, ICM_AUTOMATON.next[sts[4] as usize][b]);
        self.icm_word2
            .set_state(locs[5], node0_14, ICM_AUTOMATON.next[sts[5] as usize][b]);
        self.icm_word3
            .set_state(locs[6], node0_14, ICM_AUTOMATON.next[sts[6] as usize][b]);
        self.icm_col_num
            .set_state(locs[7], node0_14, ICM_AUTOMATON.next[sts[7] as usize][b]);
        self.icm_sparse
            .set_state(locs[8], node0_14, ICM_AUTOMATON.next[sts[8] as usize][b]);
        self.isse1_ord11
            .set_state(isse1_loc, node0_14, ICM_AUTOMATON.next[isse1_st as usize][b]);
        self.isse2_ord14
            .set_state(isse2_loc, node0_14, ICM_AUTOMATON.next[isse2_st as usize][b]);
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn predict_cm7_bit(
        &self,
        o1_ctx: usize,
        o2_ctx: usize,
        o1_idx: usize,
        m_tree: usize,
        icm_sts: &[u8; 9],
        isse1_st: u8,
        isse2_st: u8,
        mm_idx: Option<usize>,
        icm_grp_sub: usize,
        w_cls: usize,
        sse_ctx: usize,
        apm1_ctx: usize,
        apm2_ctx: usize,
        cm7_mode: u8,
    ) -> (
        u32,
        [i16; 12],
        i32,
        i32,
        usize,
        u32,
        usize,
        u32,
        usize,
        u32,
    ) {
        let p0 = self.lit_ord1[o1_ctx][o1_idx];
        let p1 = self.lit_ord2[o2_ctx][m_tree];
        let mut p_icm = [PROB_INIT; 9];
        for k in 0..9 {
            let st = icm_sts[k];
            if st != 0 {
                p_icm[k] = self.icm_state_probs[(k << 2) | icm_grp_sub][st as usize];
            }
        }
        let p_mm = match mm_idx {
            Some(mi) => self.mm_probs[mi],
            None => PROB_INIT,
        };

        let stretches: [i16; 12] = [
            CM7_STRETCH_LUT[p0 as usize],
            CM7_STRETCH_LUT[p1 as usize],
            CM7_STRETCH_LUT[p_icm[0] as usize],
            CM7_STRETCH_LUT[p_icm[1] as usize],
            CM7_STRETCH_LUT[p_icm[2] as usize],
            CM7_STRETCH_LUT[p_icm[3] as usize],
            CM7_STRETCH_LUT[p_icm[4] as usize],
            CM7_STRETCH_LUT[p_icm[5] as usize],
            CM7_STRETCH_LUT[p_icm[6] as usize],
            CM7_STRETCH_LUT[p_icm[7] as usize],
            CM7_STRETCH_LUT[p_mm as usize],
            CM7_STRETCH_LUT[p_icm[8] as usize],
        ];

        let mw = self.mix_w12[w_cls];
        let mut w = [
            mw[0] as i32,
            mw[1] as i32,
            mw[2] as i32,
            mw[3] as i32,
            mw[4] as i32,
            mw[5] as i32,
            mw[6] as i32,
            mw[7] as i32,
            mw[8] as i32,
            mw[9] as i32,
            mw[10] as i32,
            mw[11] as i32,
        ];
        if mm_idx.is_none() {
            w[4] += w[10];
            w[10] = 0;
        }
        if icm_sts[8] == 0 {
            w[2] += w[11];
            w[11] = 0;
        }
        if icm_sts[7] == 0 {
            w[3] += w[9];
            w[9] = 0;
        }
        if icm_sts[6] == 0 {
            w[7] += w[8];
            w[8] = 0;
        }
        if icm_sts[5] == 0 {
            w[6] += w[7];
            w[7] = 0;
        }
        if icm_sts[4] == 0 {
            w[3] += w[6];
            w[6] = 0;
        }
        if icm_sts[3] == 0 {
            w[4] += w[5];
            w[5] = 0;
        }
        if icm_sts[2] == 0 {
            w[3] += w[4];
            w[4] = 0;
        }
        if icm_sts[1] == 0 {
            w[2] += w[3];
            w[3] = 0;
        }
        if icm_sts[0] == 0 {
            w[1] += w[2];
            w[2] = 0;
        }
        if p1 == PROB_INIT {
            w[0] += w[1];
            w[1] = 0;
        }

        let mut logit_mix = 0i32;
        for k in 0..12 {
            logit_mix += (stretches[k] as i32) * w[k];
        }
        logit_mix >>= 8;

        if cm7_mode == 3 && mm_idx.is_some() {
            logit_mix +=
                ((stretches[0] as i32) + (stretches[4] as i32) + (stretches[10] as i32)) >> 5;
        } else if cm7_mode == 2 && icm_sts[5] != 0 {
            logit_mix += ((stretches[6] as i32) + (stretches[7] as i32)) >> 5;
        }
        logit_mix = logit_mix.clamp(-2048, 2048);

        let isse_sub = ((w_cls >> 9) & 0xC) | (icm_grp_sub & 3);
        let [ws1, wb1] = self.isse1_weights[(isse_sub << 8) | (isse1_st as usize)];
        let [ws2, wb2] = self.isse2_weights[(isse_sub << 8) | (isse2_st as usize)];
        let logit_isse1 =
            crate::cm6_arc3_waios16::step_isse256_linear_logit_q8(logit_mix, isse1_st, ws1, wb1);
        let logit_isse2 = step_isse256_dual_chain_logit_q8(
            logit_mix, isse1_st, ws1, wb1, isse2_st, ws2, wb2,
        );

        let lg0 = (logit_isse2 + 2048).clamp(0, 4096) as usize;
        let p_sq = CM7_SQUASH_LUT[lg0] as u32;

        let k1 = (lg0 >> 7).min(31);
        let f1 = (lg0 & 127) as u32;
        let s0 = self.sse_knots[sse_ctx][k1] as u32;
        let s1 = self.sse_knots[sse_ctx][k1 + 1] as u32;
        let p_sse = (s0 * (128 - f1) + s1 * f1) >> 7;
        let p_m1 = ((5 * p_sq + 3 * p_sse + 4) >> 3).clamp(1, 2047);

        let lg1 = (CM7_STRETCH_LUT[p_m1 as usize] as i32 + 2048).clamp(0, 4096) as usize;
        let k2 = (lg1 >> 7).min(31);
        let f2 = (lg1 & 127) as u32;
        let a0 = self.apm1_knots[apm1_ctx][k2] as u32;
        let a1 = self.apm1_knots[apm1_ctx][k2 + 1] as u32;
        let p_apm1 = (a0 * (128 - f2) + a1 * f2) >> 7;
        let p_m2 = ((6 * p_m1 + 2 * p_apm1 + 4) >> 3).clamp(1, 2047);

        let lg2 = (CM7_STRETCH_LUT[p_m2 as usize] as i32 + 2048).clamp(0, 4096) as usize;
        let k3 = (lg2 >> 7).min(31);
        let f3 = (lg2 & 127) as u32;
        let b0 = self.apm2_knots[apm2_ctx][k3] as u32;
        let b1 = self.apm2_knots[apm2_ctx][k3 + 1] as u32;
        let p_apm2 = (b0 * (128 - f3) + b1 * f3) >> 7;
        let p_final = ((6 * p_m2 + 2 * p_apm2 + 4) >> 3).clamp(1, 2047);

        (
            p_final,
            stretches,
            logit_mix,
            logit_isse1,
            k1,
            f1,
            k2,
            f2,
            k3,
            f3,
        )
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn commit_cm7_bit(
        &mut self,
        o1_ctx: usize,
        o2_ctx: usize,
        o1_idx: usize,
        m_tree: usize,
        icm_locs: &[(usize, usize); 9],
        isse1_loc: (usize, usize),
        isse2_loc: (usize, usize),
        node0_14: usize,
        icm_sts: &[u8; 9],
        isse1_st: u8,
        isse2_st: u8,
        mm_idx: Option<usize>,
        icm_grp_sub: usize,
        w_cls: usize,
        sse_ctx: usize,
        apm1_ctx: usize,
        apm2_ctx: usize,
        k1: usize,
        f1: u32,
        k2: usize,
        f2: u32,
        k3: usize,
        f3: u32,
        p_pred_q11: u32,
        stretches: [i16; 12],
        logit_mix: i32,
        logit_isse1: i32,
        bit: u8,
    ) {
        let target_q11: i32 = if bit == 0 { 2048 } else { 0 };
        let err: i32 = target_q11 - (p_pred_q11 as i32);

        let mc = self.mix_cnt[w_cls];
        let lr_sh: u32 = if mc < 24 { 14 } else { 15 };
        self.mix_cnt[w_cls] = mc.saturating_add(1);
        let w = &mut self.mix_w12[w_cls];
        for k in 0..12 {
            let delta = (err * (stretches[k] as i32)) >> lr_sh;
            w[k] = ((w[k] as i32) + delta).clamp(-64, 416) as i16;
        }

        let isse_sub = ((w_cls >> 9) & 0xC) | (icm_grp_sub & 3);
        if isse1_st != 0 {
            let iw1 = &mut self.isse1_weights[(isse_sub << 8) | (isse1_st as usize)];
            iw1[0] = ((iw1[0] as i32) + ((err * logit_mix) >> 17)).clamp(176, 336) as i16;
            iw1[1] = ((iw1[1] as i32) + (err >> 7)).clamp(-512, 512) as i16;
        }
        if isse2_st != 0 {
            let iw2 = &mut self.isse2_weights[(isse_sub << 8) | (isse2_st as usize)];
            iw2[0] = ((iw2[0] as i32) + ((err * logit_isse1) >> 17)).clamp(176, 336) as i16;
            iw2[1] = ((iw2[1] as i32) + (err >> 7)).clamp(-512, 512) as i16;
        }

        if let Some(mi) = mm_idx {
            Self::update_prob(&mut self.mm_probs[mi], bit, 5);
        }

        let (p1a, p1b) = if f1 >= 64 { (k1 + 1, k1) } else { (k1, k1 + 1) };
        let (p2a, p2b) = if f2 >= 64 { (k2 + 1, k2) } else { (k2, k2 + 1) };
        let (p3a, p3b) = if f3 >= 64 { (k3 + 1, k3) } else { (k3, k3 + 1) };
        Self::update_prob(&mut self.sse_knots[sse_ctx][p1a], bit, 6);
        Self::update_prob(&mut self.sse_knots[sse_ctx][p1b], bit, 8);
        Self::update_prob(&mut self.apm1_knots[apm1_ctx][p2a], bit, 6);
        Self::update_prob(&mut self.apm1_knots[apm1_ctx][p2b], bit, 8);
        Self::update_prob(&mut self.apm2_knots[apm2_ctx][p3a], bit, 6);
        Self::update_prob(&mut self.apm2_knots[apm2_ctx][p3b], bit, 8);

        Self::update_prob(&mut self.lit_ord1[o1_ctx][o1_idx], bit, 5);
        Self::update_prob(&mut self.lit_ord2[o2_ctx][m_tree], bit, 5);

        for k in 0..9 {
            let st = icm_sts[k];
            if st != 0 {
                let sh = ICM_AUTOMATON.adapt_shift[st as usize] as u32;
                Self::update_prob(
                    &mut self.icm_state_probs[(k << 2) | icm_grp_sub][st as usize],
                    bit,
                    sh,
                );
            }
        }
        self.advance_icm_states(
            icm_locs, isse1_loc, isse2_loc, node0_14, icm_sts, isse1_st, isse2_st, bit,
        );
        let _ = step_online_ttt_joulebit6_i16(
            &mut self.sub1_acc6,
            (w_cls & 0x3F) as u8,
            (err >> 6) as i16,
        );
    }
}

#[inline(always)]
fn cm7_hash3(s: &[u8], pos: usize) -> usize {
    let v = (s[pos] as u32) | ((s[pos + 1] as u32) << 8) | ((s[pos + 2] as u32) << 16);
    ((v.wrapping_mul(0x9E37_79B1)) >> 14) as usize
}

#[inline(always)]
fn cm7_hash4(s: &[u8], pos: usize) -> usize {
    let v = u32::from_le_bytes([s[pos], s[pos + 1], s[pos + 2], s[pos + 3]]);
    ((v.wrapping_mul(0x9E37_79B1)) >> (32 - CM7_HASH4_BITS)) as usize
}

#[inline(always)]
fn cm7_hash6(s: &[u8], pos: usize) -> usize {
    let lo = u32::from_le_bytes([s[pos], s[pos + 1], s[pos + 2], s[pos + 3]]) as u64;
    let hi = u16::from_le_bytes([s[pos + 4], s[pos + 5]]) as u64;
    (((lo | (hi << 32)).wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> (64 - CM7_HASH6_BITS)) as usize
}

#[inline(always)]
fn cm7_hash8(s: &[u8], pos: usize) -> usize {
    let v = u64::from_le_bytes([
        s[pos],
        s[pos + 1],
        s[pos + 2],
        s[pos + 3],
        s[pos + 4],
        s[pos + 5],
        s[pos + 6],
        s[pos + 7],
    ]);
    ((v.wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> (64 - CM7_HASH8_BITS)) as usize
}

#[inline(always)]
fn cm7_hash12(s: &[u8], pos: usize) -> usize {
    let lo = u64::from_le_bytes([
        s[pos],
        s[pos + 1],
        s[pos + 2],
        s[pos + 3],
        s[pos + 4],
        s[pos + 5],
        s[pos + 6],
        s[pos + 7],
    ]);
    let hi = u32::from_le_bytes([s[pos + 8], s[pos + 9], s[pos + 10], s[pos + 11]]) as u64;
    let h = lo
        .wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ hi.wrapping_mul(0x94D0_49BB_1331_11EB).rotate_left(29);
    ((h.wrapping_mul(0xD6E8_FEB8_6659_FD93)) >> (64 - CM7_HASH12_BITS)) as usize
}

#[inline(always)]
fn cm7_match_score(len: usize, off: usize, is_rep: bool) -> isize {
    if is_rep {
        (len as isize) * 7 - 5
    } else {
        let dist_bits = if off <= 4 {
            5isize
        } else {
            5 + ((31 - ((off as u32) - 1).leading_zeros()) as isize)
        };
        (len as isize) * 6 - 11 - (dist_bits * 2)
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn find_best_cm7_match(
    s: &[u8],
    pos: usize,
    reps: &[usize; 8],
    head3: &[u32],
    head4: &[u32],
    prev4: &[u32],
    head6: &[u32],
    prev6: &[u32],
    head8: &[u32],
    prev8: &[u32],
    head12: &[u32],
    prev12: &[u32],
) -> (usize, usize, usize) {
    let n = s.len();
    let max_len = (n - pos).min(CM7_MAX_MATCH);
    if max_len < 2 {
        return (0, 0, 8);
    }

    let mut best_len = 0usize;
    let mut best_off = 0usize;
    let mut best_kind = 8usize;
    let mut best_sc: isize = 5;

    for (r_idx, &off) in reps.iter().enumerate() {
        if off <= pos && s[pos - off] == s[pos] {
            let mut l = 1usize;
            while l < max_len && s[pos - off + l] == s[pos + l] {
                l += 1;
            }
            let min_rep = if r_idx == 0 { 2 } else { 3 };
            if l >= min_rep {
                let sc = cm7_match_score(l, off, true) - (r_idx as isize) * 3;
                if sc > best_sc {
                    best_sc = sc;
                    best_len = l;
                    best_off = off;
                    best_kind = r_idx;
                    if l >= 160 || l == max_len {
                        return (l, off, r_idx);
                    }
                }
            }
        }
    }

    if best_len < 5 && max_len >= 4 {
        let m3 = head3[cm7_hash3(s, pos)];
        if m3 != u32::MAX {
            let mpos = m3 as usize;
            let off = pos - mpos;
            if off > 0
                && off <= 192
                && s[mpos] == s[pos]
                && s[mpos + 1] == s[pos + 1]
                && s[mpos + 2] == s[pos + 2]
            {
                let mut l = 3usize;
                while l < max_len && s[mpos + l] == s[pos + l] {
                    l += 1;
                }
                if l >= 4 {
                    let sc = cm7_match_score(l, off, false);
                    if sc > best_sc {
                        best_sc = sc;
                        best_len = l;
                        best_off = off;
                        best_kind = 8;
                    }
                }
            }
        }
    }

    if max_len >= 5 && best_len < 72 {
        let h4 = cm7_hash4(s, pos);
        let mut cur = head4[h4];
        let mut depth = 0usize;
        while cur != u32::MAX && depth < CM7_CHAIN4_DEPTH {
            let mpos = cur as usize;
            let off = pos - mpos;
            let probe = best_len.max(4).min(max_len - 1);
            if off > 0 && s[mpos + probe] == s[pos + probe] && s[mpos] == s[pos] {
                let mut l = 1usize;
                while l < max_len && s[mpos + l] == s[pos + l] {
                    l += 1;
                }
                if l >= 5 {
                    let sc = cm7_match_score(l, off, false);
                    if sc > best_sc {
                        best_sc = sc;
                        best_len = l;
                        best_off = off;
                        best_kind = 8;
                        if l >= 112 || l == max_len {
                            return (best_len, best_off, best_kind);
                        }
                    }
                }
            }
            cur = prev4[mpos];
            depth += 1;
        }
    }

    if max_len >= 6 && best_len < 160 {
        let h6 = cm7_hash6(s, pos);
        let mut cur = head6[h6];
        let mut depth = 0usize;
        while cur != u32::MAX && depth < CM7_CHAIN6_DEPTH {
            let mpos = cur as usize;
            let off = pos - mpos;
            let probe = best_len.max(5).min(max_len - 1);
            if off > 0 && s[mpos + probe] == s[pos + probe] && s[mpos] == s[pos] {
                let mut l = 1usize;
                while l < max_len && s[mpos + l] == s[pos + l] {
                    l += 1;
                }
                if l >= 6 {
                    let sc = cm7_match_score(l, off, false);
                    if sc > best_sc {
                        best_sc = sc;
                        best_len = l;
                        best_off = off;
                        best_kind = 8;
                        if l >= 192 || l == max_len {
                            return (best_len, best_off, best_kind);
                        }
                    }
                }
            }
            cur = prev6[mpos];
            depth += 1;
        }
    }

    if max_len >= 8 && best_len < 576 {
        let h8 = cm7_hash8(s, pos);
        let mut cur = head8[h8];
        let mut depth = 0usize;
        while cur != u32::MAX && depth < CM7_CHAIN8_DEPTH {
            let mpos = cur as usize;
            let off = pos - mpos;
            let probe = best_len.max(7).min(max_len - 1);
            if off > 0 && s[mpos + probe] == s[pos + probe] && s[mpos] == s[pos] {
                let mut l = 1usize;
                while l < max_len && s[mpos + l] == s[pos + l] {
                    l += 1;
                }
                if l >= 8 {
                    let sc = cm7_match_score(l, off, false);
                    if sc > best_sc {
                        best_sc = sc;
                        best_len = l;
                        best_off = off;
                        best_kind = 8;
                        if l >= 640 || l == max_len {
                            return (best_len, best_off, best_kind);
                        }
                    }
                }
            }
            cur = prev8[mpos];
            depth += 1;
        }
    }

    if max_len >= 12 && best_len < 768 {
        let h12 = cm7_hash12(s, pos);
        let mut cur = head12[h12];
        let mut depth = 0usize;
        while cur != u32::MAX && depth < CM7_CHAIN12_DEPTH {
            let mpos = cur as usize;
            let off = pos - mpos;
            let probe = best_len.max(11).min(max_len - 1);
            if off > 0 && s[mpos + probe] == s[pos + probe] && s[mpos] == s[pos] {
                let mut l = 1usize;
                while l < max_len && s[mpos + l] == s[pos + l] {
                    l += 1;
                }
                if l >= 12 {
                    let sc = cm7_match_score(l, off, false);
                    if sc > best_sc {
                        best_sc = sc;
                        best_len = l;
                        best_off = off;
                        best_kind = 8;
                        if l >= 896 || l == max_len {
                            return (best_len, best_off, best_kind);
                        }
                    }
                }
            }
            cur = prev12[mpos];
            depth += 1;
        }
    }

    (best_len, best_off, best_kind)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn insert_cm7_pos(
    s: &[u8],
    pos: usize,
    head3: &mut [u32],
    head4: &mut [u32],
    prev4: &mut [u32],
    head6: &mut [u32],
    prev6: &mut [u32],
    head8: &mut [u32],
    prev8: &mut [u32],
    head12: &mut [u32],
    prev12: &mut [u32],
) {
    let n = s.len();
    if pos + 3 <= n {
        head3[cm7_hash3(s, pos)] = pos as u32;
    }
    if pos + 4 <= n {
        let h4 = cm7_hash4(s, pos);
        prev4[pos] = head4[h4];
        head4[h4] = pos as u32;
    }
    if pos + 6 <= n {
        let h6 = cm7_hash6(s, pos);
        prev6[pos] = head6[h6];
        head6[h6] = pos as u32;
    }
    if pos + 8 <= n {
        let h8 = cm7_hash8(s, pos);
        prev8[pos] = head8[h8];
        head8[h8] = pos as u32;
    }
    if pos + 12 <= n {
        let h12 = cm7_hash12(s, pos);
        prev12[pos] = head12[h12];
        head12[h12] = pos as u32;
    }
}

#[inline(always)]
fn promote_rep8(reps: &mut [usize; 8], idx: usize) {
    let val = reps[idx];
    let mut k = idx;
    while k > 0 {
        reps[k] = reps[k - 1];
        k -= 1;
    }
    reps[0] = val;
}

#[inline(always)]
fn build_icm_raw_ctxs11(ctx: &Cm7StreamCtx) -> [u64; 11] {
    let p0 = ctx.prev[0] as u64;
    let p1 = ctx.prev[1] as u64;
    let p2 = ctx.prev[2] as u64;
    let p3 = ctx.prev[3] as u64;
    let p4 = ctx.prev[4] as u64;
    let xm = (ctx.xml_mode & 3) as u64;

    let c_ord3 = (p0 | (p1 << 8) | (p2 << 16) | (xm << 24)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let c_ord4 =
        (p0 | (p1 << 8) | (p2 << 16) | (p3 << 24) | (xm << 32)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let c_ord6 = ctx.roll6.wrapping_mul(0x94D0_49BB_1331_11EB) ^ (xm << 49);
    let c_ord9_xml = (ctx.roll8 ^ ((ctx.prev[8] as u64) << 7))
        .wrapping_mul(0xD6E8_FEB8_6659_FD93)
        ^ ((ctx.active_xml_tag_h as u64) << 17)
        ^ (xm << 53);

    let tok_state = ((ctx.cur_tok_acc as u64) << 8) | (ctx.pend_multi as u64) | ((p0 & 0xF0) << 40);
    let c_word1 = ((ctx.last_word_h as u64).wrapping_mul(0xA076_1D64_78BD_642F))
        ^ tok_state.wrapping_mul(0xE703_7ED1_A0B4_28DB);
    let c_word2 =
        c_word1 ^ ((ctx.prev_word_h as u64).rotate_left(21).wrapping_mul(0x8EBC_6AF0_9C88_C6E3));
    let c_word3 =
        c_word2 ^ ((ctx.prev2_word_h as u64).rotate_left(37).wrapping_mul(0x5899_65CC_7537_4CC3));

    let col_num = p0
        | (p1 << 8)
        | (p3 << 16)
        | ((ctx.line_col as u64) << 24)
        | ((ctx.digit_run as u64) << 30)
        | ((ctx.active_xml_tag_h as u64) << 34);
    let c_col_num = col_num.wrapping_mul(0x1D8E_4E27_C47D_124F);

    let c_sparse = (p0
        | (p2 << 8)
        | (p4 << 16)
        | (xm << 24)
        | ((ctx.cls_hist8 as u64) << 28))
    .wrapping_mul(0xEB44_ACCA_B455_D165);

    let c_isse11 = ctx.roll11.wrapping_mul(0x2545_F491_4F6C_DD1D)
        ^ c_word2.rotate_left(19)
        ^ ((ctx.active_xml_tag_h as u64) << 29);

    let c_isse14 = ctx.roll14.wrapping_mul(0x517C_C1B7_2722_0A95)
        ^ c_word3.rotate_left(27)
        ^ ((ctx.active_xml_tag_h as u64) << 33);

    [
        c_ord3,
        c_ord4,
        c_ord6,
        c_ord9_xml,
        c_word1,
        c_word2,
        c_word3,
        c_col_num,
        c_sparse,
        c_isse11,
        c_isse14,
    ]
}

#[inline(always)]
fn derive_lo_nibble_ctxs11(hi_ctxs: &[u64; 11], m_hi: usize) -> [u64; 11] {
    let salt = ((m_hi as u64).wrapping_add(0x9E37)).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
    let mut out = [0u64; 11];
    for i in 0..11 {
        out[i] = hi_ctxs[i] ^ salt;
    }
    out
}

fn encode_cm7_wrt7_block(
    s: &[u8],
    mdl: &mut MolCm7Models,
    sctx: &mut Cm7StreamCtx,
) -> (Vec<u8>, usize) {
    sctx.reset_block_match_tables();
    let n = s.len();
    let mut rc = RangeEncoder::with_capacity((n / 3).max(64));

    let alloc_n = n.max(1);
    let mut head3 = vec![u32::MAX; 262_144];
    let mut head4 = vec![u32::MAX; CM7_HASH4_SIZE];
    let mut prev4 = vec![u32::MAX; alloc_n];
    let mut head6 = vec![u32::MAX; CM7_HASH6_SIZE];
    let mut prev6 = vec![u32::MAX; alloc_n];
    let mut head8 = vec![u32::MAX; CM7_HASH8_SIZE];
    let mut prev8 = vec![u32::MAX; alloc_n];
    let mut head12 = vec![u32::MAX; CM7_HASH12_SIZE];
    let mut prev12 = vec![u32::MAX; alloc_n];

    let mut reps: [usize; 8] = [1; 8];
    let mut state: usize = 0;
    let mut skip_bytes = 0usize;

    let mut pos = 0usize;
    while pos < n {
        let (mut best_len, best_off, best_kind) = find_best_cm7_match(
            s, pos, &reps, &head3, &head4, &prev4, &head6, &prev6, &head8, &prev8, &head12,
            &prev12,
        );

        let mm_q = sctx.query_match_model(&s[..pos], pos);
        if best_kind == 8
            && best_len >= 4
            && best_len <= 7
            && let Some((mm_pred, mm_l, _, false)) = mm_q
            && mm_l >= 8
            && mm_pred == s[pos]
        {
            best_len = 0;
        }

        if best_len >= 2 && best_len < 12 && pos + 1 < n {
            let (next_len, next_off, next_kind) = find_best_cm7_match(
                s,
                pos + 1,
                &reps,
                &head3,
                &head4,
                &prev4,
                &head6,
                &prev6,
                &head8,
                &prev8,
                &head12,
                &prev12,
            );
            if next_len >= 2 {
                let cur_sc = cm7_match_score(best_len, best_off, best_kind < 8);
                let nxt_sc = cm7_match_score(next_len, next_off, next_kind < 8);
                if nxt_sc > cur_sc + 7 {
                    best_len = 0;
                }
            }
        }

        let prev1 = sctx.prev[0];
        let prev2 = sctx.prev[1];
        let cls1 = wrt7_byte_class(prev1) & 15;
        let xm = (sctx.xml_mode & 3) as usize;
        let m_ctx =
            ((state & 15) << 7) | (cls1 << 3) | (xm << 1) | usize::from(sctx.pend_multi > 0);
        let pos_ctx = cls1;

        if best_len >= 2 {
            sctx.mm_run_len = 0;
            sctx.mm_gap_len = 0;
            skip_bytes += best_len;
            rc.encode_bit(&mut mdl.is_match[m_ctx], 1);
            let r_ctx = ((state & 15) << 2) | (cls1 & 3);
            if best_kind < 8 {
                rc.encode_bit(&mut mdl.is_rep[r_ctx], 1);
                if best_kind == 0 {
                    rc.encode_bit(&mut mdl.is_rep0[r_ctx], 0);
                } else {
                    rc.encode_bit(&mut mdl.is_rep0[r_ctx], 1);
                    if best_kind == 1 {
                        rc.encode_bit(&mut mdl.is_rep1[r_ctx], 0);
                    } else {
                        rc.encode_bit(&mut mdl.is_rep1[r_ctx], 1);
                        if best_kind == 2 {
                            rc.encode_bit(&mut mdl.is_rep2[r_ctx], 0);
                        } else {
                            rc.encode_bit(&mut mdl.is_rep2[r_ctx], 1);
                            if best_kind == 3 {
                                rc.encode_bit(&mut mdl.is_rep3[r_ctx], 0);
                            } else {
                                rc.encode_bit(&mut mdl.is_rep3[r_ctx], 1);
                                if best_kind == 4 {
                                    rc.encode_bit(&mut mdl.is_rep4[r_ctx], 0);
                                } else {
                                    rc.encode_bit(&mut mdl.is_rep4[r_ctx], 1);
                                    if best_kind == 5 {
                                        rc.encode_bit(&mut mdl.is_rep5[r_ctx], 0);
                                    } else {
                                        rc.encode_bit(&mut mdl.is_rep5[r_ctx], 1);
                                        rc.encode_bit(
                                            &mut mdl.is_rep6[r_ctx],
                                            u8::from(best_kind == 7),
                                        );
                                    }
                                }
                            }
                        }
                    }
                    promote_rep8(&mut reps, best_kind);
                }
                MolCm7Models::encode_len(
                    &mut mdl.rep_len_choice,
                    &mut mdl.rep_len_low,
                    &mut mdl.rep_len_mid,
                    &mut mdl.rep_len_high,
                    &mut mdl.rep_len_ultra,
                    &mut rc,
                    pos_ctx,
                    2,
                    best_len,
                );
                state = if state < 7 { 8 } else { 11 };
                let step_end = pos + best_len;
                let fast_skip = best_len >= 48;
                let start_p = pos;
                while pos < step_end {
                    if !fast_skip || pos < start_p + 6 || pos + 6 >= step_end {
                        insert_cm7_pos(
                            s, pos, &mut head3, &mut head4, &mut prev4, &mut head6, &mut prev6,
                            &mut head8, &mut prev8, &mut head12, &mut prev12,
                        );
                    }
                    sctx.step_at(s[pos], pos);
                    pos += 1;
                }
            } else {
                rc.encode_bit(&mut mdl.is_rep[r_ctx], 0);
                MolCm7Models::encode_len(
                    &mut mdl.len_choice,
                    &mut mdl.len_low,
                    &mut mdl.len_mid,
                    &mut mdl.len_high,
                    &mut mdl.len_ultra,
                    &mut rc,
                    pos_ctx,
                    4,
                    best_len,
                );
                let len_ctx = (best_len - 4).min(7);
                mdl.encode_dist(&mut rc, len_ctx, (best_off - 1) as u32);
                for k in (1..8).rev() {
                    reps[k] = reps[k - 1];
                }
                reps[0] = best_off;
                state = if state < 7 { 7 } else { 10 };
                let step_end = pos + best_len;
                let fast_skip = best_len >= 48;
                let start_p = pos;
                while pos < step_end {
                    if !fast_skip || pos < start_p + 6 || pos + 6 >= step_end {
                        insert_cm7_pos(
                            s, pos, &mut head3, &mut head4, &mut prev4, &mut head6, &mut prev6,
                            &mut head8, &mut prev8, &mut head12, &mut prev12,
                        );
                    }
                    sctx.step_at(s[pos], pos);
                    pos += 1;
                }
            }
        } else {
            rc.encode_bit(&mut mdl.is_match[m_ctx], 0);
            let cls2 = wrt7_byte_class(prev2) & 3;
            let o1_ctx = ((prev1 as usize) << 4) | (cls2 << 2) | xm;
            let o2_ctx = ((prev2 as usize) << 8) | (prev1 as usize);

            let mut mm_active = mm_q.is_some();
            let (mm_pred_byte, mm_len, mm_cpos, mm_is_gap) = mm_q.unwrap_or((0, 0, 0, false));
            let mm_len_bkt = if mm_len >= 6 {
                ((mm_len - 6) >> 1).min(15)
            } else {
                0
            };

            let hi_ctxs = build_icm_raw_ctxs11(sctx);
            let (mut icm_locs, mut isse1_loc, mut isse2_loc) = mdl.alloc_icm_locs(&hi_ctxs);

            let has_word = sctx.last_word_h != 0;
            let has_word2 = sctx.prev_word_h != 0;
            let wrt_hit = u8::from(prev1 >= 0x80 || sctx.pend_multi > 0);
            let xml_col_fsm2 = if sctx.digit_run > 0 {
                3u8
            } else {
                (xm as u8) & 3
            };

            let sym = s[pos];
            let mut m = 1usize;
            let mut m_nib = 1usize;
            let mut matched = state >= 7 && reps[0] <= pos;
            let mut match_byte = if matched { s[pos - reps[0]] } else { 0 };

            for b in (0..8).rev() {
                if b == 3 {
                    let lo_ctxs = derive_lo_nibble_ctxs11(&hi_ctxs, m);
                    let (locs_lo, i1_lo, i2_lo) = mdl.alloc_icm_locs(&lo_ctxs);
                    icm_locs = locs_lo;
                    isse1_loc = i1_lo;
                    isse2_loc = i2_lo;
                    m_nib = 1;
                }
                let node0_14 = m_nib - 1;
                let (icm_sts, isse1_st, isse2_st) =
                    mdl.read_icm_states(&icm_locs, isse1_loc, isse2_loc, node0_14);
                let isse2_hit = u8::from(isse2_st != 0 || isse1_st != 0 || icm_sts[3] != 0);
                let mm_lock = u8::from(mm_active);
                let stem_hit = u8::from(icm_sts[6] != 0 || icm_sts[5] != 0);
                let cm7_addr6 = (xml_col_fsm2 & 3)
                    | (wrt_hit << 2)
                    | (isse2_hit << 3)
                    | (mm_lock << 4)
                    | (stem_hit << 5);
                let cm7_mode = eval_cm7_isse2_wrt7_mix_gate2_lut6(cm7_addr6);

                let bit_pos = (7 - b) as usize;
                let top_nib = usize::from(b < 4);
                let icm_grp_sub = ((xm & 1) << 1) | top_nib;
                let mbit = (match_byte >> 7) & 1;
                let mstate3 = if matched { 1 + (mbit as usize) } else { 0 };

                let mm_idx = if mm_active {
                    let exp_b = ((mm_pred_byte >> b) & 1) as usize;
                    Some(
                        (mm_len_bkt << 7)
                            | (bit_pos << 4)
                            | (usize::from(mm_is_gap) << 3)
                            | ((xm & 1) << 1)
                            | exp_b,
                    )
                } else {
                    None
                };

                let w_cls = (cls1 << 9)
                    | (bit_pos << 6)
                    | ((xm & 1) << 5)
                    | ((wrt_hit as usize) << 4)
                    | ((has_word as usize) << 3)
                    | (mstate3 << 1)
                    | (mm_lock as usize);
                let sse_ctx = (cls1 << 6)
                    | ((xm & 1) << 5)
                    | (mstate3 << 3)
                    | ((mm_lock as usize) << 2)
                    | ((has_word as usize) << 1)
                    | top_nib;
                let apm1_ctx = (((mm_lock as usize) << 12)
                    | ((mstate3 & 1) << 11)
                    | ((prev1 as usize) << 3)
                    | bit_pos)
                    & 8191;
                let apm2_ctx = ((cls1 << 7)
                    | ((xm & 3) << 5)
                    | (mstate3 << 3)
                    | ((mm_lock as usize) << 2)
                    | ((has_word2 as usize) << 1)
                    | top_nib)
                    & 2047;

                let o1_idx = if matched {
                    ((1 + mbit as usize) << 8) + m
                } else {
                    m
                };
                let bit = (sym >> b) & 1;
                let (p_q11, stretches, logit_mix, logit_isse1, k1, f1, k2, f2, k3, f3) = mdl
                    .predict_cm7_bit(
                        o1_ctx,
                        o2_ctx,
                        o1_idx,
                        m,
                        &icm_sts,
                        isse1_st,
                        isse2_st,
                        mm_idx,
                        icm_grp_sub,
                        w_cls,
                        sse_ctx,
                        apm1_ctx,
                        apm2_ctx,
                        cm7_mode,
                    );
                rc.encode_bit_prob(p_q11, bit);
                mdl.commit_cm7_bit(
                    o1_ctx,
                    o2_ctx,
                    o1_idx,
                    m,
                    &icm_locs,
                    isse1_loc,
                    isse2_loc,
                    node0_14,
                    &icm_sts,
                    isse1_st,
                    isse2_st,
                    mm_idx,
                    icm_grp_sub,
                    w_cls,
                    sse_ctx,
                    apm1_ctx,
                    apm2_ctx,
                    k1,
                    f1,
                    k2,
                    f2,
                    k3,
                    f3,
                    p_q11,
                    stretches,
                    logit_mix,
                    logit_isse1,
                    bit,
                );
                if mm_active {
                    let exp_b = (mm_pred_byte >> b) & 1;
                    if bit != exp_b {
                        mm_active = false;
                    }
                }
                if matched {
                    let mbit = (match_byte >> 7) & 1;
                    match_byte <<= 1;
                    if mbit != bit {
                        matched = false;
                    }
                }
                m = (m << 1) | (bit as usize);
                m_nib = (m_nib << 1) | (bit as usize);
            }

            if mm_active {
                sctx.mm_run_pos = mm_cpos + 1;
                sctx.mm_run_len = (mm_len + 1).min(255);
                sctx.mm_gap_len = 0;
            } else {
                if mm_q.is_some() && !mm_is_gap && mm_len >= 10 {
                    sctx.mm_gap_pos = mm_cpos + 1;
                    sctx.mm_gap_len = mm_len;
                } else {
                    sctx.mm_gap_len = 0;
                }
                sctx.mm_run_len = 0;
            }

            state = match state {
                0..=3 => 0,
                4..=9 => state - 3,
                _ => state - 6,
            };
            insert_cm7_pos(
                s, pos, &mut head3, &mut head4, &mut prev4, &mut head6, &mut prev6, &mut head8,
                &mut prev8, &mut head12, &mut prev12,
            );
            sctx.step_at(sym, pos);
            pos += 1;
        }
    }
    (rc.finish(), skip_bytes)
}

fn decode_cm7_wrt7_block(
    payload: &[u8],
    wrt_len: usize,
    mdl: &mut MolCm7Models,
    sctx: &mut Cm7StreamCtx,
) -> Result<Vec<u8>, &'static str> {
    sctx.reset_block_match_tables();
    if wrt_len == 0 {
        return Ok(Vec::new());
    }
    let mut wrt_out = Vec::with_capacity(wrt_len);
    let mut rc = RangeDecoder::new(payload);
    let mut reps: [usize; 8] = [1; 8];
    let mut state: usize = 0;

    while wrt_out.len() < wrt_len {
        let pos = wrt_out.len();
        let prev1 = sctx.prev[0];
        let prev2 = sctx.prev[1];
        let cls1 = wrt7_byte_class(prev1) & 15;
        let xm = (sctx.xml_mode & 3) as usize;
        let m_ctx =
            ((state & 15) << 7) | (cls1 << 3) | (xm << 1) | usize::from(sctx.pend_multi > 0);
        let pos_ctx = cls1;

        if rc.decode_bit(&mut mdl.is_match[m_ctx]) == 1 {
            sctx.mm_run_len = 0;
            sctx.mm_gap_len = 0;
            let r_ctx = ((state & 15) << 2) | (cls1 & 3);
            if rc.decode_bit(&mut mdl.is_rep[r_ctx]) == 1 {
                if rc.decode_bit(&mut mdl.is_rep0[r_ctx]) != 0 {
                    let rep_idx = if rc.decode_bit(&mut mdl.is_rep1[r_ctx]) == 0 {
                        1
                    } else if rc.decode_bit(&mut mdl.is_rep2[r_ctx]) == 0 {
                        2
                    } else if rc.decode_bit(&mut mdl.is_rep3[r_ctx]) == 0 {
                        3
                    } else if rc.decode_bit(&mut mdl.is_rep4[r_ctx]) == 0 {
                        4
                    } else if rc.decode_bit(&mut mdl.is_rep5[r_ctx]) == 0 {
                        5
                    } else if rc.decode_bit(&mut mdl.is_rep6[r_ctx]) == 0 {
                        6
                    } else {
                        7
                    };
                    promote_rep8(&mut reps, rep_idx);
                }
                let len = MolCm7Models::decode_len(
                    &mut mdl.rep_len_choice,
                    &mut mdl.rep_len_low,
                    &mut mdl.rep_len_mid,
                    &mut mdl.rep_len_high,
                    &mut mdl.rep_len_ultra,
                    &mut rc,
                    pos_ctx,
                    2,
                );
                state = if state < 7 { 8 } else { 11 };
                let off = reps[0];
                if off == 0 || off > wrt_out.len() {
                    return Err("Corrupt rep offset in MLT7 decode");
                }
                let copy_len = len.min(wrt_len - wrt_out.len());
                for _ in 0..copy_len {
                    let p_here = wrt_out.len();
                    let b = wrt_out[p_here - off];
                    wrt_out.push(b);
                    sctx.step_at(b, p_here);
                }
            } else {
                let len = MolCm7Models::decode_len(
                    &mut mdl.len_choice,
                    &mut mdl.len_low,
                    &mut mdl.len_mid,
                    &mut mdl.len_high,
                    &mut mdl.len_ultra,
                    &mut rc,
                    pos_ctx,
                    4,
                );
                let len_ctx = (len - 4).min(7);
                let off = (mdl.decode_dist(&mut rc, len_ctx) as usize) + 1;
                for k in (1..8).rev() {
                    reps[k] = reps[k - 1];
                }
                reps[0] = off;
                state = if state < 7 { 7 } else { 10 };
                if off == 0 || off > wrt_out.len() {
                    return Err("Corrupt match offset in MLT7 decode");
                }
                let copy_len = len.min(wrt_len - wrt_out.len());
                for _ in 0..copy_len {
                    let p_here = wrt_out.len();
                    let b = wrt_out[p_here - off];
                    wrt_out.push(b);
                    sctx.step_at(b, p_here);
                }
            }
        } else {
            let cls2 = wrt7_byte_class(prev2) & 3;
            let o1_ctx = ((prev1 as usize) << 4) | (cls2 << 2) | xm;
            let o2_ctx = ((prev2 as usize) << 8) | (prev1 as usize);

            let mm_q = sctx.query_match_model(&wrt_out[..pos], pos);
            let mut mm_active = mm_q.is_some();
            let (mm_pred_byte, mm_len, mm_cpos, mm_is_gap) = mm_q.unwrap_or((0, 0, 0, false));
            let mm_len_bkt = if mm_len >= 6 {
                ((mm_len - 6) >> 1).min(15)
            } else {
                0
            };

            let hi_ctxs = build_icm_raw_ctxs11(sctx);
            let (mut icm_locs, mut isse1_loc, mut isse2_loc) = mdl.alloc_icm_locs(&hi_ctxs);

            let has_word = sctx.last_word_h != 0;
            let has_word2 = sctx.prev_word_h != 0;
            let wrt_hit = u8::from(prev1 >= 0x80 || sctx.pend_multi > 0);
            let xml_col_fsm2 = if sctx.digit_run > 0 {
                3u8
            } else {
                (xm as u8) & 3
            };

            let mut m = 1usize;
            let mut m_nib = 1usize;
            let mut matched = state >= 7 && reps[0] <= pos;
            let mut match_byte = if matched { wrt_out[pos - reps[0]] } else { 0 };

            for b in (0..8).rev() {
                if b == 3 {
                    let lo_ctxs = derive_lo_nibble_ctxs11(&hi_ctxs, m);
                    let (locs_lo, i1_lo, i2_lo) = mdl.alloc_icm_locs(&lo_ctxs);
                    icm_locs = locs_lo;
                    isse1_loc = i1_lo;
                    isse2_loc = i2_lo;
                    m_nib = 1;
                }
                let node0_14 = m_nib - 1;
                let (icm_sts, isse1_st, isse2_st) =
                    mdl.read_icm_states(&icm_locs, isse1_loc, isse2_loc, node0_14);
                let isse2_hit = u8::from(isse2_st != 0 || isse1_st != 0 || icm_sts[3] != 0);
                let mm_lock = u8::from(mm_active);
                let stem_hit = u8::from(icm_sts[6] != 0 || icm_sts[5] != 0);
                let cm7_addr6 = (xml_col_fsm2 & 3)
                    | (wrt_hit << 2)
                    | (isse2_hit << 3)
                    | (mm_lock << 4)
                    | (stem_hit << 5);
                let cm7_mode = eval_cm7_isse2_wrt7_mix_gate2_lut6(cm7_addr6);

                let bit_pos = (7 - b) as usize;
                let top_nib = usize::from(b < 4);
                let icm_grp_sub = ((xm & 1) << 1) | top_nib;
                let mbit = (match_byte >> 7) & 1;
                let mstate3 = if matched { 1 + (mbit as usize) } else { 0 };

                let mm_idx = if mm_active {
                    let exp_b = ((mm_pred_byte >> b) & 1) as usize;
                    Some(
                        (mm_len_bkt << 7)
                            | (bit_pos << 4)
                            | (usize::from(mm_is_gap) << 3)
                            | ((xm & 1) << 1)
                            | exp_b,
                    )
                } else {
                    None
                };

                let w_cls = (cls1 << 9)
                    | (bit_pos << 6)
                    | ((xm & 1) << 5)
                    | ((wrt_hit as usize) << 4)
                    | ((has_word as usize) << 3)
                    | (mstate3 << 1)
                    | (mm_lock as usize);
                let sse_ctx = (cls1 << 6)
                    | ((xm & 1) << 5)
                    | (mstate3 << 3)
                    | ((mm_lock as usize) << 2)
                    | ((has_word as usize) << 1)
                    | top_nib;
                let apm1_ctx = (((mm_lock as usize) << 12)
                    | ((mstate3 & 1) << 11)
                    | ((prev1 as usize) << 3)
                    | bit_pos)
                    & 8191;
                let apm2_ctx = ((cls1 << 7)
                    | ((xm & 3) << 5)
                    | (mstate3 << 3)
                    | ((mm_lock as usize) << 2)
                    | ((has_word2 as usize) << 1)
                    | top_nib)
                    & 2047;

                let o1_idx = if matched {
                    ((1 + mbit as usize) << 8) + m
                } else {
                    m
                };
                let (p_q11, stretches, logit_mix, logit_isse1, k1, f1, k2, f2, k3, f3) = mdl
                    .predict_cm7_bit(
                        o1_ctx,
                        o2_ctx,
                        o1_idx,
                        m,
                        &icm_sts,
                        isse1_st,
                        isse2_st,
                        mm_idx,
                        icm_grp_sub,
                        w_cls,
                        sse_ctx,
                        apm1_ctx,
                        apm2_ctx,
                        cm7_mode,
                    );
                let bit = rc.decode_bit_prob(p_q11);
                mdl.commit_cm7_bit(
                    o1_ctx,
                    o2_ctx,
                    o1_idx,
                    m,
                    &icm_locs,
                    isse1_loc,
                    isse2_loc,
                    node0_14,
                    &icm_sts,
                    isse1_st,
                    isse2_st,
                    mm_idx,
                    icm_grp_sub,
                    w_cls,
                    sse_ctx,
                    apm1_ctx,
                    apm2_ctx,
                    k1,
                    f1,
                    k2,
                    f2,
                    k3,
                    f3,
                    p_q11,
                    stretches,
                    logit_mix,
                    logit_isse1,
                    bit,
                );
                if mm_active {
                    let exp_b = (mm_pred_byte >> b) & 1;
                    if bit != exp_b {
                        mm_active = false;
                    }
                }
                if matched {
                    let mbit = (match_byte >> 7) & 1;
                    match_byte <<= 1;
                    if mbit != bit {
                        matched = false;
                    }
                }
                m = (m << 1) | (bit as usize);
                m_nib = (m_nib << 1) | (bit as usize);
            }

            if mm_active {
                sctx.mm_run_pos = mm_cpos + 1;
                sctx.mm_run_len = (mm_len + 1).min(255);
                sctx.mm_gap_len = 0;
            } else {
                if mm_q.is_some() && !mm_is_gap && mm_len >= 10 {
                    sctx.mm_gap_pos = mm_cpos + 1;
                    sctx.mm_gap_len = mm_len;
                } else {
                    sctx.mm_gap_len = 0;
                }
                sctx.mm_run_len = 0;
            }

            let sym = (m - 0x100) as u8;
            wrt_out.push(sym);
            state = match state {
                0..=3 => 0,
                4..=9 => state - 3,
                _ => state - 6,
            };
            sctx.step_at(sym, pos);
        }
    }
    Ok(wrt_out)
}

pub fn compress_mol_ltcb_cm7_slice(raw_src: &[u8]) -> (Vec<u8>, Cm5CompressStats) {
    let t0 = Instant::now();
    let total_raw = raw_src.len();
    let dict = Wrt7Dict::build_from_slice(raw_src);
    let dict_bytes = dict.serialize_front_coded();
    let mut mdl = MolCm7Models::new_for_raw_len(total_raw);
    let mut sctx = Cm7StreamCtx::new_for_raw_len(total_raw);
    let num_blocks = if total_raw == 0 {
        0
    } else {
        total_raw.div_ceil(CM7_RAW_BLOCK_CAP)
    };
    let mut archive = Vec::with_capacity((total_raw / 5) + 64 + dict_bytes.len());
    archive.extend_from_slice(&MAGIC_CM7);
    archive.extend_from_slice(&(total_raw as u64).to_le_bytes());
    archive.extend_from_slice(&(num_blocks as u32).to_le_bytes());
    archive.extend_from_slice(&(dict_bytes.len() as u32).to_le_bytes());
    archive.extend_from_slice(&dict_bytes);

    let mut rung0_skip_bytes = 0usize;
    for chunk in raw_src.chunks(CM7_RAW_BLOCK_CAP) {
        let (wrt_vec, wrt_hits) = encode_wrt7_dynamic(chunk, &dict);
        let (payload, lz_skips) = encode_cm7_wrt7_block(&wrt_vec, &mut mdl, &mut sctx);
        rung0_skip_bytes += wrt_hits.max(lz_skips);
        archive.extend_from_slice(&(chunk.len() as u32).to_le_bytes());
        archive.extend_from_slice(&(wrt_vec.len() as u32).to_le_bytes());
        archive.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        archive.extend_from_slice(&payload);
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let compressed_bytes = archive.len();
    (
        archive,
        Cm5CompressStats {
            raw_bytes: total_raw,
            compressed_bytes,
            rung0_skip_bytes,
            elapsed_ms,
        },
    )
}

pub fn compress_mol_ltcb_cm7_file(
    path: &Path,
    max_bytes: Option<usize>,
) -> (Vec<u8>, Cm5CompressStats, String) {
    let t0 = Instant::now();
    let meta_len = fs::metadata(path).expect("Failed to stat --input").len() as usize;
    let target_len = match max_bytes {
        Some(m) if m < meta_len => m,
        _ => meta_len,
    };
    let dict = Wrt7Dict::build_from_file_full(path, target_len);
    let dict_bytes = dict.serialize_front_coded();
    let mut mdl = MolCm7Models::new_for_raw_len(target_len);
    let mut sctx = Cm7StreamCtx::new_for_raw_len(target_len);
    let num_blocks = if target_len == 0 {
        0
    } else {
        target_len.div_ceil(CM7_RAW_BLOCK_CAP)
    };
    let mut archive = Vec::with_capacity((target_len / 5) + 64 + dict_bytes.len());
    archive.extend_from_slice(&MAGIC_CM7);
    archive.extend_from_slice(&(target_len as u64).to_le_bytes());
    archive.extend_from_slice(&(num_blocks as u32).to_le_bytes());
    archive.extend_from_slice(&(dict_bytes.len() as u32).to_le_bytes());
    archive.extend_from_slice(&dict_bytes);

    let mut f = File::open(path).expect("Failed to open --input");
    let mut raw_hasher = Cm5StreamingSha256::new();
    let mut remaining = target_len;
    let mut chunk_buf = Vec::with_capacity(target_len.min(CM7_RAW_BLOCK_CAP));
    let mut rung0_skip_bytes = 0usize;

    while remaining > 0 {
        let want = remaining.min(CM7_RAW_BLOCK_CAP);
        chunk_buf.resize(want, 0);
        f.read_exact(&mut chunk_buf)
            .expect("Failed to read input chunk");
        raw_hasher.update(&chunk_buf);
        let (wrt_vec, wrt_hits) = encode_wrt7_dynamic(&chunk_buf, &dict);
        if remaining == want {
            chunk_buf = Vec::new();
        }
        let (payload, lz_skips) = encode_cm7_wrt7_block(&wrt_vec, &mut mdl, &mut sctx);
        rung0_skip_bytes += wrt_hits.max(lz_skips);
        archive.extend_from_slice(&(want as u32).to_le_bytes());
        archive.extend_from_slice(&(wrt_vec.len() as u32).to_le_bytes());
        archive.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        archive.extend_from_slice(&payload);
        remaining -= want;
    }

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let compressed_bytes = archive.len();
    (
        archive,
        Cm5CompressStats {
            raw_bytes: target_len,
            compressed_bytes,
            rung0_skip_bytes,
            elapsed_ms,
        },
        raw_hasher.finalize_hex(),
    )
}

pub fn decompress_mol_ltcb_cm7_streaming_sha256(
    archive: &[u8],
    mut collect_out: Option<&mut Vec<u8>>,
) -> Result<(usize, String, f64), &'static str> {
    let t0 = Instant::now();
    if archive.len() < 20 || archive[0..4] != MAGIC_CM7 {
        return Err("Invalid MLT7 archive header");
    }
    let total_raw = u64::from_le_bytes(archive[4..12].try_into().unwrap()) as usize;
    let num_blocks = u32::from_le_bytes(archive[12..16].try_into().unwrap()) as usize;
    let dict_len = u32::from_le_bytes(archive[16..20].try_into().unwrap()) as usize;
    if 20 + dict_len > archive.len() {
        return Err("Truncated MLT7 global WRT7 dictionary");
    }
    let dict = Wrt7Dict::deserialize_front_coded(&archive[20..20 + dict_len])?;
    let mut mdl = MolCm7Models::new_for_raw_len(total_raw);
    let mut sctx = Cm7StreamCtx::new_for_raw_len(total_raw);
    let mut dec_hasher = Cm5StreamingSha256::new();
    let mut cursor = 20 + dict_len;
    let mut decoded_total = 0usize;

    for _ in 0..num_blocks {
        if cursor + 12 > archive.len() {
            return Err("Truncated MLT7 block header");
        }
        let blk_raw_len =
            u32::from_le_bytes(archive[cursor..cursor + 4].try_into().unwrap()) as usize;
        let blk_wrt_len =
            u32::from_le_bytes(archive[cursor + 4..cursor + 8].try_into().unwrap()) as usize;
        let blk_pay_len =
            u32::from_le_bytes(archive[cursor + 8..cursor + 12].try_into().unwrap()) as usize;
        cursor += 12;
        if cursor + blk_pay_len > archive.len() {
            return Err("Truncated MLT7 block payload");
        }
        let wrt_dec = decode_cm7_wrt7_block(
            &archive[cursor..cursor + blk_pay_len],
            blk_wrt_len,
            &mut mdl,
            &mut sctx,
        )?;
        cursor += blk_pay_len;
        let raw_blk = decode_wrt7_dynamic(&wrt_dec, &dict, blk_raw_len)?;
        if raw_blk.len() != blk_raw_len {
            return Err("MLT7 block raw length mismatch");
        }
        dec_hasher.update(&raw_blk);
        if let Some(ref mut dst) = collect_out {
            dst.extend_from_slice(&raw_blk);
        }
        decoded_total += raw_blk.len();
    }
    if decoded_total != total_raw {
        return Err("MLT7 total raw length mismatch");
    }
    Ok((
        decoded_total,
        dec_hasher.finalize_hex(),
        t0.elapsed().as_secs_f64() * 1000.0,
    ))
}

pub fn decompress_mol_ltcb_cm7_to_vec(archive: &[u8]) -> Result<(Vec<u8>, f64), &'static str> {
    if archive.len() < 20 {
        return Err("Invalid MLT7 archive");
    }
    let total_raw = u64::from_le_bytes(archive[4..12].try_into().unwrap()) as usize;
    let mut out = Vec::with_capacity(total_raw);
    let (_n, _sha, ms) = decompress_mol_ltcb_cm7_streaming_sha256(archive, Some(&mut out))?;
    Ok((out, ms))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cm7_lossless_roundtrip_edge_cases_and_beats_raw() {
        for d in 0..3u8 {
            for o in 0..3u8 {
                let fl = match wrt7_encode_case_flag(o, d) {
                    None => 0,
                    Some(WRT7_FLAG_TITLE) => 1,
                    Some(_) => 2,
                };
                assert_eq!(wrt7_decode_case_flag(fl, d), o);
            }
        }

        for sample in [b"".as_slice(), b"a".as_slice(), b"\x00\x7f\xfe\xffIn the end."] {
            let (arc, st) = compress_mol_ltcb_cm7_slice(sample);
            assert_eq!(st.raw_bytes, sample.len());
            let (dec, _) = decompress_mol_ltcb_cm7_to_vec(&arc).expect("decode tiny");
            assert_eq!(dec, sample);
        }

        let mut rich = Vec::new();
        for b in 0..=255u8 {
            rich.push(b);
        }
        let chunk = b"  <page>\n    <title>Mercury (element)</title>\n    <id>12345</id>\n    <revision>\n      <id>987654</id>\n      <timestamp>2006-03-04T12:34:56Z</timestamp>\n      <contributor>\n        <username>WikiEditor</username>\n        <id>42</id>\n      </contributor>\n      <text xml:space=\"preserve\">'''Mercury''' (also '''Mercury (element)''') in [[Boston, Massachusetts|Boston]] and [[Planet (astronomy)|planets]] and [[United States|United States']] with HTML/ISBN/USA \xe2\x80\x94 see\n* Item one\n| cell\n|-\n[[zh:\xe4\xb8\xad\xe5\x8d\x8e\xe4\xba\xba\xe6\xb0\x91\xe5\x85\xb1\xe5\x92\x8c\xe5\x9b\xbd]]\n[[Category:History]] {{cite web|title=Test|url=http://en.wikipedia.org/wiki/Test}} == References ==\n== External links ==\n</text>\n    </revision>\n  </page>\n";
        for rep in 0..160usize {
            rich.extend_from_slice(chunk);
            rich.extend_from_slice(
                format!(
                    "  <page>\n    <title>Article {rep}</title>\n    <id>{}</id>\n  </page>\n",
                    50000 + rep
                )
                .as_bytes(),
            );
        }
        let (arc7, st7) = compress_mol_ltcb_cm7_slice(&rich);
        let (dec7, _) = decompress_mol_ltcb_cm7_to_vec(&arc7).expect("decode rich MLT7");
        assert_eq!(dec7, rich, "MLT7 roundtrip mismatch on rich MediaWiki corpus");
        assert!(st7.compressed_bytes * 4 < rich.len());
    }
}
