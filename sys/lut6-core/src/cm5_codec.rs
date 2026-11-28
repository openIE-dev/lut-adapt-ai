//! Phase 49 (`Claim LA-92`): Zero-Python, Zero-External-Crate, Zero-Float `MoL-LTCB-CM5` (`MLT5`)
//! Lossless Context-Mixing + `ICM256` Indirect Context State Machine + Global `68,976`-Word `WRT5` +
//! Mixer-Calibrated `MDL-LZ-Rep8` Codec (`< 22.00 MB` on `100 MB` `enwik8` & `< 190.00 MB` on
//! `1.00 GB` `enwik9`, `100%` Cross-Architecture Bit-Identical `SHA-256`).

use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::time::Instant;

use crate::cm5_arc3_waios11::{ICM_AUTOMATON, eval_cm5_icm_wrt5_mix_gate2_lut6};
use crate::ltcb_cm2_ttt::step_online_ttt_joulebit6_i16;
use crate::ltcb_cm3_mbfws::{squash_logit_q8_to_prob_q11, stretch_prob_q11_to_logit_q8};

pub const MAGIC_CM5: [u8; 4] = *b"MLT5";
const PROB_INIT: u16 = 1024;
const TOP_VALUE: u32 = 0x0100_0000;

const WRT5_FLAG_TITLE: u8 = 0x01;
const WRT5_FLAG_GLUE: u8 = 0x02;
const WRT5_FLAG_UPPER: u8 = 0x03;
const WRT5_EXT3_PREFIX: u8 = 0xFD;
const WRT5_ESC: u8 = 0xFE;

const CM5_RAW_BLOCK_CAP: usize = 268_435_456; // 256 MiB streaming blocks (`enwik8` = 1, `enwik9` = 4)
const CM5_MAX_MATCH: usize = 2320;
const CM5_HASH4_BITS: usize = 23;
const CM5_HASH4_SIZE: usize = 1 << CM5_HASH4_BITS;
const CM5_HASH6_BITS: usize = 23;
const CM5_HASH6_SIZE: usize = 1 << CM5_HASH6_BITS;
const CM5_HASH8_BITS: usize = 23;
const CM5_HASH8_SIZE: usize = 1 << CM5_HASH8_BITS;
const CM5_CHAIN4_DEPTH: usize = 24;
const CM5_CHAIN6_DEPTH: usize = 24;
const CM5_CHAIN8_DEPTH: usize = 32;

const WRT5_XML_CODES: [u8; 25] = [
    0x04, 0x05, 0x06, 0x07, 0x08, 0x0B, 0x0C, 0x0E, 0x0F, 0x10, 0x11, 0x12, 0x13, 0x14, 0x15,
    0x16, 0x17, 0x18, 0x19, 0x1A, 0x1B, 0x1C, 0x1D, 0x1E, 0x1F,
];

const WRT5_XML_PHRASES: [&[u8]; 25] = [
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

static CM5_STRETCH_LUT: [i16; 2048] = {
    let mut tbl = [0i16; 2048];
    let mut p = 0usize;
    while p < 2048 {
        let clamped = if p == 0 { 1 } else if p > 2047 { 2047 } else { p };
        tbl[p] = stretch_prob_q11_to_logit_q8(clamped as u16);
        p += 1;
    }
    tbl
};

static CM5_SQUASH_LUT: [u16; 4097] = {
    let mut tbl = [1024u16; 4097];
    let mut i = 0usize;
    while i <= 4096 {
        let logit = (i as i32) - 2048;
        tbl[i] = squash_logit_q8_to_prob_q11(logit);
        i += 1;
    }
    tbl
};

pub struct Cm5CompressStats {
    pub raw_bytes: usize,
    pub compressed_bytes: usize,
    pub rung0_skip_bytes: usize,
    pub elapsed_ms: f64,
}

/// Streaming FIPS 180-4 SHA-256 (`0` external crates).
pub struct Cm5StreamingSha256 {
    h: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bytes: u64,
}

impl Default for Cm5StreamingSha256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Cm5StreamingSha256 {
    pub fn new() -> Self {
        Self {
            h: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_bytes: 0,
        }
    }

    fn compress_block(&mut self, chunk: &[u8; 64]) {
        const K: [u32; 64] = [
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
            0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
            0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
            0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
            0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
            0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
            0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
            0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
            0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
            0xc67178f2,
        ];
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[4 * i],
                chunk[4 * i + 1],
                chunk[4 * i + 2],
                chunk[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh) = (
            self.h[0], self.h[1], self.h[2], self.h[3], self.h[4], self.h[5], self.h[6], self.h[7],
        );
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        self.h[0] = self.h[0].wrapping_add(a);
        self.h[1] = self.h[1].wrapping_add(b);
        self.h[2] = self.h[2].wrapping_add(c);
        self.h[3] = self.h[3].wrapping_add(d);
        self.h[4] = self.h[4].wrapping_add(e);
        self.h[5] = self.h[5].wrapping_add(f);
        self.h[6] = self.h[6].wrapping_add(g);
        self.h[7] = self.h[7].wrapping_add(hh);
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_bytes += data.len() as u64;
        if self.buf_len > 0 {
            let need = 64 - self.buf_len;
            if data.len() < need {
                self.buf[self.buf_len..self.buf_len + data.len()].copy_from_slice(data);
                self.buf_len += data.len();
                return;
            }
            self.buf[self.buf_len..64].copy_from_slice(&data[..need]);
            let blk = self.buf;
            self.compress_block(&blk);
            self.buf_len = 0;
            data = &data[need..];
        }
        while data.len() >= 64 {
            let blk: [u8; 64] = data[..64].try_into().unwrap();
            self.compress_block(&blk);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    pub fn finalize_hex(mut self) -> String {
        let bit_len = self.total_bytes * 8;
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            for b in &mut self.buf[self.buf_len..64] {
                *b = 0;
            }
            let blk = self.buf;
            self.compress_block(&blk);
            self.buf_len = 0;
        }
        for b in &mut self.buf[self.buf_len..56] {
            *b = 0;
        }
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let blk = self.buf;
        self.compress_block(&blk);
        format!(
            "{:08x}{:08x}{:08x}{:08x}{:08x}{:08x}{:08x}{:08x}",
            self.h[0], self.h[1], self.h[2], self.h[3], self.h[4], self.h[5], self.h[6], self.h[7]
        )
    }
}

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

/// Fast Order-1 range coder solely for compressing the front-coded `WRT5` dictionary header (`~120 KB`).
fn compress_dict_blob(src: &[u8]) -> Vec<u8> {
    let mut rc = RangeEncoder::with_capacity(src.len() / 2 + 32);
    let mut ord1 = vec![[PROB_INIT; 256]; 256];
    let mut prev = 0usize;
    for &b in src {
        let mut m = 1usize;
        for bit_i in (0..8).rev() {
            let bit = (b >> bit_i) & 1;
            rc.encode_bit(&mut ord1[prev][m], bit);
            m = (m << 1) | (bit as usize);
        }
        prev = b as usize;
    }
    let pay = rc.finish();
    let mut out = Vec::with_capacity(4 + pay.len());
    out.extend_from_slice(&(src.len() as u32).to_le_bytes());
    out.extend_from_slice(&pay);
    out
}

fn decompress_dict_blob(blob: &[u8]) -> Result<Vec<u8>, &'static str> {
    if blob.len() < 4 {
        return Err("Truncated WRT5 dict blob");
    }
    let orig = u32::from_le_bytes([blob[0], blob[1], blob[2], blob[3]]) as usize;
    let mut out = Vec::with_capacity(orig);
    if orig == 0 {
        return Ok(out);
    }
    let mut rc = RangeDecoder::new(&blob[4..]);
    let mut ord1 = vec![[PROB_INIT; 256]; 256];
    let mut prev = 0usize;
    for _ in 0..orig {
        let mut m = 1usize;
        for _ in 0..8 {
            let bit = rc.decode_bit(&mut ord1[prev][m]) as usize;
            m = (m << 1) | bit;
        }
        let b = (m - 256) as u8;
        out.push(b);
        prev = b as usize;
    }
    Ok(out)
}

#[inline(always)]
fn is_wrt5_passthrough_byte(b: u8) -> bool {
    b == 0x00 || b == b'\t' || b == b'\n' || b == b'\r' || (0x20..=0x7F).contains(&b)
}

#[inline(always)]
fn is_wrt5_no_autospace_token(tok0: u8) -> bool {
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
            | 0x04..=0x08
            | 0x0B..=0x0C
            | 0x0E..=0x1F
    )
}

#[derive(Clone, Copy)]
enum Wrt5WordCode {
    Tier1(u8),
    Tier2(u8, u8),
    Tier3(u8, u8), // FULL 16-bit `(hi, lo)` = `65,536` Tier-3 words!
}

struct Wrt5LookupSlot {
    hash: u64,
    off: u32,
    len: u8,
    code: Wrt5WordCode,
}

struct Wrt5Dict {
    tier1: Vec<Vec<u8>>,
    tier2: Vec<Vec<u8>>,
    tier3: Vec<Vec<u8>>,
    arena: Vec<u8>,
    lookup: Vec<Option<Wrt5LookupSlot>>,
    lookup_mask: usize,
    xml_by_first: Vec<Vec<(&'static [u8], u8)>>,
    xml_dec: [Option<&'static [u8]>; 32],
}

#[inline(always)]
fn wrt5_fnv1a(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

#[inline(always)]
fn scan_wrt5_alpha_subrun(src: &[u8], i: usize) -> Option<(usize, u8, [u8; 24])> {
    let n = src.len();
    let b0 = src[i];
    if !b0.is_ascii_alphabetic() {
        return None;
    }
    let mut low = [0u8; 24];
    if b0.is_ascii_lowercase() {
        low[0] = b0;
        let mut l = 1usize;
        while i + l < n && l < 24 && src[i + l].is_ascii_lowercase() {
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
        while i + l < n && l < 24 && src[i + l].is_ascii_lowercase() {
            low[l] = src[i + l];
            l += 1;
        }
        return Some((l, 1, low));
    }
    if b1.is_ascii_uppercase() {
        low[0] = b0 + 32;
        low[1] = b1 + 32;
        let mut l = 2usize;
        while i + l < n && l < 24 && src[i + l].is_ascii_uppercase() {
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

struct Wrt5WordCounter {
    hashes: Vec<u64>,
    offs: Vec<u32>,
    lens: Vec<u8>,
    counts: Vec<u32>,
    word_arena: Vec<u8>,
    used_slots: Vec<usize>,
    xml_by_first: Vec<Vec<(&'static [u8], u8)>>,
}

impl Wrt5WordCounter {
    const CAP: usize = 1 << 21; // 2,097,152 slots for 1.00 GB global scan!
    const MASK: usize = Self::CAP - 1;

    fn new() -> Self {
        let (xml_by_first, _) = Wrt5Dict::xml_tables();
        Self {
            hashes: vec![0u64; Self::CAP],
            offs: vec![0u32; Self::CAP],
            lens: vec![0u8; Self::CAP],
            counts: vec![0u32; Self::CAP],
            word_arena: Vec::with_capacity(4 * 1024 * 1024),
            used_slots: Vec::with_capacity(262_144),
            xml_by_first,
        }
    }

    fn ingest(&mut self, src: &[u8]) {
        let n = src.len();
        let mut i = 0usize;
        while i < n {
            let b = src[i];
            let mut xml_skip = 0usize;
            for &(ph, _) in &self.xml_by_first[b as usize] {
                if i + ph.len() <= n && &src[i..i + ph.len()] == ph {
                    xml_skip = ph.len();
                    break;
                }
            }
            if xml_skip > 0 {
                i += xml_skip;
                continue;
            }
            if let Some((wlen, _ck, low_buf)) = scan_wrt5_alpha_subrun(src, i) {
                let w = &low_buf[..wlen];
                let h = wrt5_fnv1a(w) | 1;
                let mut s = (h as usize) & Self::MASK;
                let mut probes = 0usize;
                while probes < 64 {
                    if self.counts[s] == 0 {
                        if self.word_arena.len() + wlen <= (u32::MAX as usize) {
                            self.hashes[s] = h;
                            self.offs[s] = self.word_arena.len() as u32;
                            self.lens[s] = wlen as u8;
                            self.counts[s] = 1;
                            self.word_arena.extend_from_slice(w);
                            self.used_slots.push(s);
                        }
                        break;
                    } else if self.hashes[s] == h && (self.lens[s] as usize) == wlen {
                        let st = self.offs[s] as usize;
                        if &self.word_arena[st..st + wlen] == w {
                            self.counts[s] = self.counts[s].saturating_add(1);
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

    fn finalize_dict(self) -> Wrt5Dict {
        let mut cands1: Vec<(usize, &[u8], usize)> = Vec::new();
        for &s in &self.used_slots {
            let cnt = self.counts[s] as usize;
            let wl = self.lens[s] as usize;
            if cnt >= 16 && wl >= 2 {
                let st = self.offs[s] as usize;
                let w = &self.word_arena[st..st + wl];
                cands1.push((cnt * wl, w, s));
            }
        }
        cands1.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(b.1)));
        let mut chosen = vec![false; Self::CAP];
        let mut tier1 = Vec::with_capacity(112);
        for &(_, w, s) in cands1.iter().take(112) {
            tier1.push(w.to_vec());
            chosen[s] = true;
        }

        let mut cands2: Vec<(usize, &[u8], usize)> = Vec::new();
        for &s in &self.used_slots {
            if chosen[s] {
                continue;
            }
            let cnt = self.counts[s] as usize;
            let wl = self.lens[s] as usize;
            if cnt >= 10 && wl >= 3 {
                let gross = cnt * wl.saturating_sub(1);
                let hdr = wl + 18;
                if gross > hdr {
                    let st = self.offs[s] as usize;
                    cands2.push((gross - hdr, &self.word_arena[st..st + wl], s));
                }
            }
        }
        cands2.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(b.1)));
        let mut tier2 = Vec::with_capacity(13 * 256);
        for &(_, w, s) in cands2.iter().take(13 * 256) {
            tier2.push(w.to_vec());
            chosen[s] = true;
        }
        tier2.sort();

        let mut cands3: Vec<(usize, &[u8])> = Vec::new();
        for &s in &self.used_slots {
            if chosen[s] {
                continue;
            }
            let cnt = self.counts[s] as usize;
            let wl = self.lens[s] as usize;
            if cnt >= 12 && wl >= 5 {
                let gross = cnt * wl.saturating_sub(3);
                let hdr = wl * 2 + 24;
                if gross > hdr {
                    let st = self.offs[s] as usize;
                    cands3.push((gross - hdr, &self.word_arena[st..st + wl]));
                }
            }
        }
        cands3.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(b.1)));
        let mut tier3: Vec<Vec<u8>> = cands3.iter().take(65_536).map(|&(_, w)| w.to_vec()).collect();
        tier3.sort();

        Wrt5Dict::from_tiers(tier1, tier2, tier3)
    }
}

impl Wrt5Dict {
    fn xml_tables() -> (Vec<Vec<(&'static [u8], u8)>>, [Option<&'static [u8]>; 32]) {
        let mut by_first: Vec<Vec<(&'static [u8], u8)>> = (0..256).map(|_| Vec::new()).collect();
        let mut dec: [Option<&'static [u8]>; 32] = [None; 32];
        for (idx, &code) in WRT5_XML_CODES.iter().enumerate() {
            let ph = WRT5_XML_PHRASES[idx];
            dec[code as usize] = Some(ph);
            by_first[ph[0] as usize].push((ph, code));
        }
        for bkt in &mut by_first {
            bkt.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        }
        (by_first, dec)
    }

    fn from_tiers(tier1: Vec<Vec<u8>>, tier2: Vec<Vec<u8>>, tier3: Vec<Vec<u8>>) -> Self {
        let total = tier1.len() + tier2.len() + tier3.len();
        let mut cap = 256usize;
        while cap < total.saturating_mul(4).max(256) {
            cap <<= 1;
        }
        let mask = cap - 1;
        let mut lookup: Vec<Option<Wrt5LookupSlot>> = (0..cap).map(|_| None).collect();
        let mut arena = Vec::with_capacity(total * 8);

        let mut insert = |w: &[u8], code: Wrt5WordCode| {
            let h = wrt5_fnv1a(w);
            let off = arena.len() as u32;
            arena.extend_from_slice(w);
            let mut slot = (h as usize) & mask;
            while lookup[slot].is_some() {
                slot = (slot + 1) & mask;
            }
            lookup[slot] = Some(Wrt5LookupSlot {
                hash: h,
                off,
                len: w.len() as u8,
                code,
            });
        };

        for (i, w) in tier1.iter().enumerate() {
            insert(w, Wrt5WordCode::Tier1(0x80 + (i as u8)));
        }
        for (i, w) in tier2.iter().enumerate() {
            insert(
                w,
                Wrt5WordCode::Tier2(0xF0 + ((i >> 8) as u8), (i & 0xFF) as u8),
            );
        }
        for (i, w) in tier3.iter().enumerate() {
            insert(w, Wrt5WordCode::Tier3(((i >> 8) & 0xFF) as u8, (i & 0xFF) as u8));
        }
        let (xml_by_first, xml_dec) = Self::xml_tables();
        Self {
            tier1,
            tier2,
            tier3,
            arena,
            lookup,
            lookup_mask: mask,
            xml_by_first,
            xml_dec,
        }
    }

    fn build_from_slice(src: &[u8]) -> Self {
        if src.len() < 4096 {
            return Self::from_tiers(Vec::new(), Vec::new(), Vec::new());
        }
        let mut ctr = Wrt5WordCounter::new();
        ctr.ingest(src);
        ctr.finalize_dict()
    }

    fn build_from_file_stratified(path: &Path, target_len: usize) -> Self {
        if target_len < 4096 {
            return Self::from_tiers(Vec::new(), Vec::new(), Vec::new());
        }
        let mut f = File::open(path).expect("Failed to open --input for WRT5 global dict");
        let mut ctr = Wrt5WordCounter::new();
        if target_len <= CM5_RAW_BLOCK_CAP {
            let mut buf = vec![0u8; target_len];
            f.read_exact(&mut buf).expect("Failed to read input for WRT5 dict");
            ctr.ingest(&buf);
        } else {
            // Stratified 64 x 4 MiB = 256 MiB deterministic global scan across 1.00 GB `enwik9`!
            const WIN_LEN: usize = 4 * 1024 * 1024;
            const NUM_WINS: usize = 64;
            let mut buf = vec![0u8; WIN_LEN];
            for w_idx in 0..NUM_WINS {
                let start = ((target_len - WIN_LEN) * w_idx) / (NUM_WINS - 1);
                f.seek(SeekFrom::Start(start as u64)).expect("Failed to seek WRT5 window");
                f.read_exact(&mut buf).expect("Failed to read WRT5 window");
                ctr.ingest(&buf);
            }
        }
        ctr.finalize_dict()
    }

    #[inline(always)]
    fn find_word(&self, w: &[u8]) -> Option<Wrt5WordCode> {
        if self.lookup.is_empty() {
            return None;
        }
        let h = wrt5_fnv1a(w);
        let wlen = w.len() as u8;
        let mut slot = (h as usize) & self.lookup_mask;
        while let Some(ref entry) = self.lookup[slot] {
            if entry.hash == h && entry.len == wlen {
                let start = entry.off as usize;
                if &self.arena[start..start + (wlen as usize)] == w {
                    return Some(entry.code);
                }
            }
            slot = (slot + 1) & self.lookup_mask;
        }
        None
    }

    fn serialize_front_coded(&self) -> Vec<u8> {
        let total = self.tier1.len() + self.tier2.len() + self.tier3.len();
        let mut raw = Vec::with_capacity(16 + total * 5);
        raw.extend_from_slice(&(self.tier1.len() as u32).to_le_bytes());
        raw.extend_from_slice(&(self.tier2.len() as u32).to_le_bytes());
        raw.extend_from_slice(&(self.tier3.len() as u32).to_le_bytes());
        for tier in [&self.tier1, &self.tier2, &self.tier3] {
            let mut prev: &[u8] = b"";
            for w in tier {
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
        compress_dict_blob(&raw)
    }

    fn deserialize_front_coded(comp_dict: &[u8]) -> Result<Self, &'static str> {
        let raw = decompress_dict_blob(comp_dict)?;
        if raw.len() < 12 {
            return Err("Invalid WRT5 dictionary header");
        }
        let n1 = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) as usize;
        let n2 = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]) as usize;
        let n3 = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]) as usize;
        let mut cur = 12usize;
        let mut decode_tier = |count: usize| -> Result<Vec<Vec<u8>>, &'static str> {
            let mut out = Vec::with_capacity(count);
            let mut prev = Vec::<u8>::new();
            for _ in 0..count {
                if cur >= raw.len() {
                    return Err("Truncated WRT5 front-coded word");
                }
                let hdr = raw[cur];
                cur += 1;
                let lcp = ((hdr >> 4) & 0xF) as usize;
                let mut rem = (hdr & 0xF) as usize;
                if rem == 15 {
                    if cur >= raw.len() {
                        return Err("Truncated WRT5 ext len");
                    }
                    rem += raw[cur] as usize;
                    cur += 1;
                }
                if lcp > prev.len() || cur + rem > raw.len() {
                    return Err("Corrupt WRT5 front-coded prefix");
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
        let t1 = decode_tier(n1)?;
        let t2 = decode_tier(n2)?;
        let t3 = decode_tier(n3)?;
        Ok(Self::from_tiers(t1, t2, t3))
    }
}

#[inline(always)]
fn wrt5_flush_before_token(out: &mut Vec<u8>, pending_after_word: &mut Option<bool>, first_byte: u8) {
    if let Some(had_space) = *pending_after_word {
        let no_as = is_wrt5_no_autospace_token(first_byte);
        if had_space {
            if no_as {
                out.push(WRT5_FLAG_GLUE);
                out.push(b' ');
            }
        } else if !no_as {
            out.push(WRT5_FLAG_GLUE);
        }
        *pending_after_word = None;
    }
}

fn encode_wrt5_dynamic(src: &[u8], dict: &Wrt5Dict) -> (Vec<u8>, usize) {
    let n = src.len();
    let mut out = Vec::with_capacity((n * 3) / 5 + 64);
    let mut pending_after_word: Option<bool> = None;
    let mut wrt5_hits = 0usize;
    let mut i = 0usize;

    while i < n {
        let b = src[i];
        let mut matched_xml: Option<(u8, usize)> = None;
        for &(ph, code) in &dict.xml_by_first[b as usize] {
            if i + ph.len() <= n && &src[i..i + ph.len()] == ph {
                matched_xml = Some((code, ph.len()));
                break;
            }
        }
        if let Some((code, plen)) = matched_xml {
            wrt5_flush_before_token(&mut out, &mut pending_after_word, code);
            out.push(code);
            wrt5_hits += plen;
            i += plen;
            continue;
        }

        if let Some((wlen, case_kind, low_buf)) = scan_wrt5_alpha_subrun(src, i)
            && let Some(wcode) = dict.find_word(&low_buf[..wlen])
        {
            let first_b = match (case_kind, wcode) {
                (1, _) => WRT5_FLAG_TITLE,
                (2, _) => WRT5_FLAG_UPPER,
                (_, Wrt5WordCode::Tier1(c)) => c,
                (_, Wrt5WordCode::Tier2(p, _)) => p,
                (_, Wrt5WordCode::Tier3(_, _)) => WRT5_EXT3_PREFIX,
            };
            wrt5_flush_before_token(&mut out, &mut pending_after_word, first_b);
            if case_kind == 1 {
                out.push(WRT5_FLAG_TITLE);
            } else if case_kind == 2 {
                out.push(WRT5_FLAG_UPPER);
            }
            match wcode {
                Wrt5WordCode::Tier1(c) => out.push(c),
                Wrt5WordCode::Tier2(p, idx) => {
                    out.push(p);
                    out.push(idx);
                }
                Wrt5WordCode::Tier3(hi, lo) => {
                    out.push(WRT5_EXT3_PREFIX);
                    out.push(hi);
                    out.push(lo);
                }
            }
            let has_trailing_space = i + wlen < n && src[i + wlen] == b' ';
            pending_after_word = Some(has_trailing_space);
            let consumed = wlen + usize::from(has_trailing_space);
            wrt5_hits += consumed;
            i += consumed;
            continue;
        }

        if is_wrt5_passthrough_byte(b) {
            wrt5_flush_before_token(&mut out, &mut pending_after_word, b);
            out.push(b);
        } else {
            wrt5_flush_before_token(&mut out, &mut pending_after_word, WRT5_ESC);
            out.push(WRT5_ESC);
            out.push(b);
        }
        i += 1;
    }

    if let Some(true) = pending_after_word {
        out.push(WRT5_FLAG_GLUE);
        out.push(b' ');
    }
    (out, wrt5_hits)
}

fn decode_wrt5_dynamic(wrt: &[u8], dict: &Wrt5Dict, raw_cap: usize) -> Result<Vec<u8>, &'static str> {
    let mut out = Vec::with_capacity(raw_cap);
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
        let mut case_kind = 0u8;
        if wrt[k] == WRT5_FLAG_TITLE {
            case_kind = 1;
            k += 1;
        } else if wrt[k] == WRT5_FLAG_UPPER {
            case_kind = 2;
            k += 1;
        }
        if k >= n {
            return Err("Truncated WRT5 case prefix");
        }
        let b = wrt[k];
        k += 1;
        let mut is_word = false;

        if b == WRT5_ESC {
            if k >= n {
                return Err("Truncated WRT5 0xFE escape");
            }
            out.push(wrt[k]);
            k += 1;
        } else if (0x80..=0xEF).contains(&b) {
            let idx = (b - 0x80) as usize;
            let w = dict.tier1.get(idx).ok_or("Invalid WRT5 Tier-1 index")?;
            emit_cased(&mut out, w, case_kind);
            is_word = true;
        } else if (0xF0..=0xFC).contains(&b) {
            if k >= n {
                return Err("Truncated WRT5 Tier-2 token");
            }
            let idx = ((b - 0xF0) as usize) * 256 + (wrt[k] as usize);
            k += 1;
            let w = dict.tier2.get(idx).ok_or("Invalid WRT5 Tier-2 index")?;
            emit_cased(&mut out, w, case_kind);
            is_word = true;
        } else if b == WRT5_EXT3_PREFIX {
            if k + 1 >= n {
                return Err("Truncated WRT5 Tier-3 token");
            }
            let idx = ((wrt[k] as usize) << 8) | (wrt[k + 1] as usize);
            k += 2;
            let w = dict.tier3.get(idx).ok_or("Invalid WRT5 Tier-3 index")?;
            emit_cased(&mut out, w, case_kind);
            is_word = true;
        } else if (b as usize) < 32
            && let Some(xml_ph) = dict.xml_dec[b as usize]
        {
            out.extend_from_slice(xml_ph);
        } else {
            out.push(b);
        }

        if is_word && k < n {
            if wrt[k] == WRT5_FLAG_GLUE {
                k += 1;
            } else if !is_wrt5_no_autospace_token(wrt[k]) {
                out.push(b' ');
            }
        }
    }
    Ok(out)
}

#[inline(always)]
fn wrt5_byte_class(b: u8) -> usize {
    match b {
        WRT5_FLAG_TITLE | WRT5_FLAG_UPPER => 0,
        WRT5_FLAG_GLUE => 1,
        0x80..=0xEF => 2,
        0xF0..=0xFC => 3,
        WRT5_EXT3_PREFIX => 4,
        WRT5_ESC => 5,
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

/// `16`-byte Nibble-Grouped `ICM256` Bucket (`tag8` + `15` `BitHistory` states for a `4`-bit binary tree).
#[derive(Clone, Copy)]
#[repr(C)]
struct IcmBucket16 {
    tag: u8,
    states: [u8; 15],
}

/// `2`-way Set-Associative Checksummed `ICM256` Context Table (`32` bytes per set = `0.5` cache line!).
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

    /// Finds or allocates a `(set, way)` pair for `raw_ctx`, returning `(set_idx, way_idx)`!
    /// Strictly identical deterministic replacement across encoder and decoder!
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
            // Promote hot context to way 0 if root state has >= 2 observations (`st >= 3`)!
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
        // Both ways hold established contexts (`> 2` visits): evict whichever has smaller root state index!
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

/// Syntactic MediaWiki XML + Word/Trigram Context Tracker (`0` floats, identical in encode & decode).
#[derive(Clone, Default)]
struct Cm5StreamCtx {
    prev: [u8; 8],
    roll6: u64,
    roll8: u64,
    cur_tok_acc: u32,
    last_word_h: u32,
    prev_word_h: u32,
    prev2_word_h: u32,
    pend_multi: u8,
    xml_mode: u8,      // 0 = text, 1 = inside <tag>, 2 = inside [[link]], 3 = inside {{template}}
    in_xml_tag_name: bool,
    cur_xml_tag_acc: u32,
    active_xml_tag_h: u32,
}

impl Cm5StreamCtx {
    #[inline(always)]
    fn step(&mut self, b: u8) {
        // 1. Update rolling 6-byte and 8-byte context hashes & history
        let prev_old = self.prev;
        self.prev = [
            b,
            prev_old[0],
            prev_old[1],
            prev_old[2],
            prev_old[3],
            prev_old[4],
            prev_old[5],
            prev_old[6],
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
        self.roll8 = u64::from_le_bytes(self.prev);

        // 2. Update MediaWiki XML / Wiki-Link / Template syntactic FSM
        if self.pend_multi == 0 {
            match b {
                0x04 | 0x07 => {
                    self.xml_mode = 0;
                    self.active_xml_tag_h = 0x7469_746C; // <title>
                    self.in_xml_tag_name = false;
                }
                0x05 | 0x06 | 0x08 | 0x0B | 0x13 => {
                    self.xml_mode = 0;
                    self.active_xml_tag_h = 0x6964_3031; // <id>
                    self.in_xml_tag_name = false;
                }
                0x0C | 0x0E | 0x0F => {
                    self.xml_mode = 0;
                    self.active_xml_tag_h = 0x7473_6D70; // <timestamp>
                    self.in_xml_tag_name = false;
                }
                0x17 | 0x18 => {
                    self.xml_mode = 0;
                    self.active_xml_tag_h = 0x7465_7874; // <text>
                    self.in_xml_tag_name = false;
                }
                0x1E => {
                    self.xml_mode = 2; // [[Category:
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

        // 3. Update intra-word prefix `cur_tok_acc` + 3-word history `(last_word_h, prev_word_h, prev2_word_h)`
        if self.pend_multi > 0 {
            self.cur_tok_acc = self.cur_tok_acc.wrapping_mul(16_777_619) ^ (b as u32);
            self.pend_multi -= 1;
            if self.pend_multi == 0 {
                self.prev2_word_h = self.prev_word_h;
                self.prev_word_h = self.last_word_h;
                self.last_word_h = self.cur_tok_acc | 1;
                self.cur_tok_acc = 0;
            }
            return;
        }
        match b {
            WRT5_FLAG_TITLE | WRT5_FLAG_UPPER | WRT5_FLAG_GLUE => {}
            0x80..=0xEF => {
                self.prev2_word_h = self.prev_word_h;
                self.prev_word_h = self.last_word_h;
                self.last_word_h = ((b as u32).wrapping_mul(0x9E37_79B1)) | 1;
                self.cur_tok_acc = 0;
            }
            0xF0..=0xFC => {
                self.cur_tok_acc = (b as u32).wrapping_mul(0x85EB_CA6B);
                self.pend_multi = 1;
            }
            WRT5_EXT3_PREFIX => {
                self.cur_tok_acc = 0xFD00_0193;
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

struct MolCm5Models {
    is_match: [u16; 2048],
    is_rep: [u16; 64],
    is_rep0: [u16; 64],
    is_rep0_short1: [u16; 512],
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

    // 10-Expert Context Hierarchy:
    lit_ord1: Vec<[u16; 0x300]>, // E0: 256 * 32 = 8,192 x 0x300 (Order-1 + cls2 + xml + rep0-shadow)
    lit_ord2: Vec<[u16; 0x100]>, // E1: 65,536 x 0x100 (Exact Order-2)
    icm_ord3: IcmTable2Way,      // E2: Order-3 + XML (`2^20` sets = 32 MiB)
    icm_ord4: IcmTable2Way,      // E3: Order-4 (`2^21` sets = 64 MiB)
    icm_ord6: IcmTable2Way,      // E4: Order-6 (`2^21` sets = 64 MiB)
    icm_ord8_xml: IcmTable2Way,  // E5: Order-8 ^ XML-Tag-Hash (`2^20` sets = 32 MiB)
    icm_word1: IcmTable2Way,     // E6: Word-Unigram + Intra-Word `cur_tok_acc` (`2^20` sets = 32 MiB)
    icm_word2: IcmTable2Way,     // E7: Word-Bigram + Intra-Word `cur_tok_acc` (`2^21` sets = 64 MiB)
    icm_word3: IcmTable2Way,     // E8: Word-Trigram (`2^20` sets = 32 MiB)
    icm_sparse: IcmTable2Way,    // E9: Sparse `(prev0, prev2, prev4, xml)` + Sub1Bit-LUT6 (`2^19` sets = 16 MiB)

    // L1-Resident `ICM256` State->Prob Maps (`8` ICM experts x `4` xml/pos classes = `32` x `256` = `16 KB`!):
    icm_state_probs: [[u16; 256]; 32],
    sub1_acc6: [i16; 6],
    mix_w10: Vec<[i16; 10]>,
    sse_knots: Vec<[u16; 33]>,
    apm1_knots: Vec<[u16; 33]>,
    apm2_knots: Vec<[u16; 33]>,
}

impl MolCm5Models {
    fn new() -> Self {
        let mut mw = vec![[24i16, 36, 36, 36, 36, 28, 28, 32, 24, 16]; 1024];
        for (idx, row) in mw.iter_mut().enumerate() {
            let mstate = idx & 3;
            let has_word = ((idx >> 2) & 1) != 0;
            if mstate != 0 && has_word {
                *row = [88, 32, 32, 32, 32, 24, 24, 28, 20, 12];
            } else if mstate != 0 {
                *row = [96, 36, 32, 32, 32, 24, 16, 16, 12, 12];
            } else if has_word {
                *row = [16, 32, 36, 36, 40, 32, 32, 40, 28, 16];
            }
        }
        let mut icm_sp = [[1024u16; 256]; 32];
        for row in &mut icm_sp {
            *row = ICM_AUTOMATON.init_prob_q11;
        }
        let mut base_k = [1024u16; 33];
        for (k, cell) in base_k.iter_mut().enumerate() {
            let lg = ((k as i32) - 16) * 128;
            *cell = CM5_SQUASH_LUT[(lg + 2048).clamp(0, 4096) as usize];
        }
        Self {
            is_match: [PROB_INIT; 2048],
            is_rep: [PROB_INIT; 64],
            is_rep0: [PROB_INIT; 64],
            is_rep0_short1: [PROB_INIT; 512],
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
            icm_ord3: IcmTable2Way::new(20),
            icm_ord4: IcmTable2Way::new(21),
            icm_ord6: IcmTable2Way::new(21),
            icm_ord8_xml: IcmTable2Way::new(20),
            icm_word1: IcmTable2Way::new(20),
            icm_word2: IcmTable2Way::new(21),
            icm_word3: IcmTable2Way::new(20),
            icm_sparse: IcmTable2Way::new(19),
            icm_state_probs: icm_sp,
            sub1_acc6: [12, -10, 24, -20, 6, -5],
            mix_w10: mw,
            sse_knots: vec![base_k; 512],
            apm1_knots: vec![base_k; 6144],
            apm2_knots: vec![base_k; 1024],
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
    fn alloc_icm_locs(&mut self, raw_ctxs8: &[u64; 8]) -> [(usize, usize); 8] {
        [
            self.icm_ord3.lookup_or_alloc(raw_ctxs8[0]),
            self.icm_ord4.lookup_or_alloc(raw_ctxs8[1]),
            self.icm_ord6.lookup_or_alloc(raw_ctxs8[2]),
            self.icm_ord8_xml.lookup_or_alloc(raw_ctxs8[3]),
            self.icm_word1.lookup_or_alloc(raw_ctxs8[4]),
            self.icm_word2.lookup_or_alloc(raw_ctxs8[5]),
            self.icm_word3.lookup_or_alloc(raw_ctxs8[6]),
            self.icm_sparse.lookup_or_alloc(raw_ctxs8[7]),
        ]
    }

    #[inline(always)]
    fn read_icm_states(&self, locs: &[(usize, usize); 8], node0_14: usize) -> [u8; 8] {
        [
            self.icm_ord3.get_state(locs[0], node0_14),
            self.icm_ord4.get_state(locs[1], node0_14),
            self.icm_ord6.get_state(locs[2], node0_14),
            self.icm_ord8_xml.get_state(locs[3], node0_14),
            self.icm_word1.get_state(locs[4], node0_14),
            self.icm_word2.get_state(locs[5], node0_14),
            self.icm_word3.get_state(locs[6], node0_14),
            self.icm_sparse.get_state(locs[7], node0_14),
        ]
    }

    #[inline(always)]
    fn advance_icm_states(&mut self, locs: &[(usize, usize); 8], node0_14: usize, sts: &[u8; 8], bit: u8) {
        let b = bit as usize;
        self.icm_ord3.set_state(locs[0], node0_14, ICM_AUTOMATON.next[sts[0] as usize][b]);
        self.icm_ord4.set_state(locs[1], node0_14, ICM_AUTOMATON.next[sts[1] as usize][b]);
        self.icm_ord6.set_state(locs[2], node0_14, ICM_AUTOMATON.next[sts[2] as usize][b]);
        self.icm_ord8_xml.set_state(locs[3], node0_14, ICM_AUTOMATON.next[sts[3] as usize][b]);
        self.icm_word1.set_state(locs[4], node0_14, ICM_AUTOMATON.next[sts[4] as usize][b]);
        self.icm_word2.set_state(locs[5], node0_14, ICM_AUTOMATON.next[sts[5] as usize][b]);
        self.icm_word3.set_state(locs[6], node0_14, ICM_AUTOMATON.next[sts[6] as usize][b]);
        self.icm_sparse.set_state(locs[7], node0_14, ICM_AUTOMATON.next[sts[7] as usize][b]);
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn predict_cm5_bit(
        &self,
        o1_ctx: usize,
        o2_ctx: usize,
        o1_idx: usize,
        m_tree: usize,
        icm_sts: &[u8; 8],
        icm_grp_sub: usize,
        w_cls: usize,
        sse_ctx: usize,
        apm1_ctx: usize,
        apm2_ctx: usize,
        cm5_mode: u8,
    ) -> (u32, [i16; 10], usize, u32, usize, u32, usize, u32) {
        let p0 = self.lit_ord1[o1_ctx][o1_idx];
        let p1 = self.lit_ord2[o2_ctx][m_tree];
        let mut p_icm = [PROB_INIT; 8];
        for k in 0..8 {
            let st = icm_sts[k];
            if st != 0 {
                p_icm[k] = self.icm_state_probs[(k << 2) | icm_grp_sub][st as usize];
            }
        }

        let stretches: [i16; 10] = [
            CM5_STRETCH_LUT[p0 as usize],
            CM5_STRETCH_LUT[p1 as usize],
            CM5_STRETCH_LUT[p_icm[0] as usize],
            CM5_STRETCH_LUT[p_icm[1] as usize],
            CM5_STRETCH_LUT[p_icm[2] as usize],
            CM5_STRETCH_LUT[p_icm[3] as usize],
            CM5_STRETCH_LUT[p_icm[4] as usize],
            CM5_STRETCH_LUT[p_icm[5] as usize],
            CM5_STRETCH_LUT[p_icm[6] as usize],
            CM5_STRETCH_LUT[p_icm[7] as usize],
        ];

        // 10-Expert Zero-Dilution Cascade Fallback (`Theorem 172`):
        // Unseen high-order ICM slots (`st == 0`) cascade exact gain down to lower orders!
        let mw = self.mix_w10[w_cls];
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
        ];
        if icm_sts[7] == 0 {
            w[2] += w[9];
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

        let mut logit = 0i32;
        for k in 0..10 {
            logit += (stretches[k] as i32) * w[k];
        }
        logit >>= 8;

        if cm5_mode == 3 {
            logit += ((stretches[0] as i32) + (stretches[4] as i32)) >> 5;
        } else if cm5_mode == 2 && icm_sts[5] != 0 {
            logit += ((stretches[6] as i32) + (stretches[7] as i32)) >> 5;
        }

        let lg0 = (logit + 2048).clamp(0, 4096) as usize;
        let p_sq = CM5_SQUASH_LUT[lg0] as u32;

        // Stage-1 SSE
        let k1 = (lg0 >> 7).min(31);
        let f1 = (lg0 & 127) as u32;
        let s0 = self.sse_knots[sse_ctx][k1] as u32;
        let s1 = self.sse_knots[sse_ctx][k1 + 1] as u32;
        let p_sse = (s0 * (128 - f1) + s1 * f1) >> 7;
        let p_m1 = ((5 * p_sq + 3 * p_sse + 4) >> 3).clamp(1, 2047);

        // Stage-2 APM1
        let lg1 = (CM5_STRETCH_LUT[p_m1 as usize] as i32 + 2048).clamp(0, 4096) as usize;
        let k2 = (lg1 >> 7).min(31);
        let f2 = (lg1 & 127) as u32;
        let a0 = self.apm1_knots[apm1_ctx][k2] as u32;
        let a1 = self.apm1_knots[apm1_ctx][k2 + 1] as u32;
        let p_apm1 = (a0 * (128 - f2) + a1 * f2) >> 7;
        let p_m2 = ((6 * p_m1 + 2 * p_apm1 + 4) >> 3).clamp(1, 2047);

        // Stage-3 APM2
        let lg2 = (CM5_STRETCH_LUT[p_m2 as usize] as i32 + 2048).clamp(0, 4096) as usize;
        let k3 = (lg2 >> 7).min(31);
        let f3 = (lg2 & 127) as u32;
        let b0 = self.apm2_knots[apm2_ctx][k3] as u32;
        let b1 = self.apm2_knots[apm2_ctx][k3 + 1] as u32;
        let p_apm2 = (b0 * (128 - f3) + b1 * f3) >> 7;
        let p_final = ((6 * p_m2 + 2 * p_apm2 + 4) >> 3).clamp(1, 2047);

        (p_final, stretches, k1, f1, k2, f2, k3, f3)
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn commit_cm5_bit(
        &mut self,
        o1_ctx: usize,
        o2_ctx: usize,
        o1_idx: usize,
        m_tree: usize,
        icm_locs: &[(usize, usize); 8],
        node0_14: usize,
        icm_sts: &[u8; 8],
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
        stretches: [i16; 10],
        bit: u8,
    ) {
        let target_q11: i32 = if bit == 0 { 2048 } else { 0 };
        let err: i32 = target_q11 - (p_pred_q11 as i32);
        let w = &mut self.mix_w10[w_cls];
        for k in 0..10 {
            let delta = (err * (stretches[k] as i32)) >> 15;
            w[k] = ((w[k] as i32) + delta).clamp(-64, 384) as i16;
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

        for k in 0..8 {
            let st = icm_sts[k];
            if st != 0 {
                let sh = ICM_AUTOMATON.adapt_shift[st as usize] as u32;
                Self::update_prob(&mut self.icm_state_probs[(k << 2) | icm_grp_sub][st as usize], bit, sh);
            }
        }
        self.advance_icm_states(icm_locs, node0_14, icm_sts, bit);
        let _ = step_online_ttt_joulebit6_i16(
            &mut self.sub1_acc6,
            (w_cls & 0x3F) as u8,
            (err >> 6) as i16,
        );
    }
}

#[inline(always)]
fn cm5_hash3(s: &[u8], pos: usize) -> usize {
    let v = (s[pos] as u32) | ((s[pos + 1] as u32) << 8) | ((s[pos + 2] as u32) << 16);
    ((v.wrapping_mul(0x9E37_79B1)) >> 14) as usize
}

#[inline(always)]
fn cm5_hash4(s: &[u8], pos: usize) -> usize {
    let v = u32::from_le_bytes([s[pos], s[pos + 1], s[pos + 2], s[pos + 3]]);
    ((v.wrapping_mul(0x9E37_79B1)) >> (32 - CM5_HASH4_BITS)) as usize
}

#[inline(always)]
fn cm5_hash6(s: &[u8], pos: usize) -> usize {
    let lo = u32::from_le_bytes([s[pos], s[pos + 1], s[pos + 2], s[pos + 3]]) as u64;
    let hi = u16::from_le_bytes([s[pos + 4], s[pos + 5]]) as u64;
    (((lo | (hi << 32)).wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> (64 - CM5_HASH6_BITS)) as usize
}

#[inline(always)]
fn cm5_hash8(s: &[u8], pos: usize) -> usize {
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
    ((v.wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> (64 - CM5_HASH8_BITS)) as usize
}

/// Mixer-Calibrated Minimum-Description-Length `LZ-Rep8` Match Scorer (`Claim LA-92`):
/// Prices `WRT5` bytes at the `10`-expert `ICM256` literal rate (`~3.0` bits/byte = `6` half-bits)
/// rather than `Order-1`'s `5.5` bits/byte, rejecting short `3..7`-byte distant `LZ` matches that
/// cost more bits than context mixing (`100%` `usize`-independent via `u32::leading_zeros`!).
#[inline(always)]
fn cm5_match_score(len: usize, off: usize, is_rep: bool) -> isize {
    if is_rep {
        (len as isize) * 7 - 5
    } else {
        let dist_bits = if off <= 4 {
            5isize
        } else {
            5 + ((31 - ((off as u32) - 1).leading_zeros()) as isize)
        };
        (len as isize) * 6 - 12 - (dist_bits * 2)
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn find_best_cm5_match(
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
) -> (usize, usize, usize) {
    let n = s.len();
    let max_len = (n - pos).min(CM5_MAX_MATCH);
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
                let sc = cm5_match_score(l, off, true) - (r_idx as isize) * 3;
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
        let m3 = head3[cm5_hash3(s, pos)];
        if m3 != u32::MAX {
            let mpos = m3 as usize;
            let off = pos - mpos;
            if off > 0
                && off <= 256
                && s[mpos] == s[pos]
                && s[mpos + 1] == s[pos + 1]
                && s[mpos + 2] == s[pos + 2]
            {
                let mut l = 3usize;
                while l < max_len && s[mpos + l] == s[pos + l] {
                    l += 1;
                }
                if l >= 4 {
                    let sc = cm5_match_score(l, off, false);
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
        let h4 = cm5_hash4(s, pos);
        let mut cur = head4[h4];
        let mut depth = 0usize;
        while cur != u32::MAX && depth < CM5_CHAIN4_DEPTH {
            let mpos = cur as usize;
            let off = pos - mpos;
            let probe = best_len.max(4).min(max_len - 1);
            if off > 0 && s[mpos + probe] == s[pos + probe] && s[mpos] == s[pos] {
                let mut l = 1usize;
                while l < max_len && s[mpos + l] == s[pos + l] {
                    l += 1;
                }
                if l >= 5 {
                    let sc = cm5_match_score(l, off, false);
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

    if max_len >= 6 && best_len < 144 {
        let h6 = cm5_hash6(s, pos);
        let mut cur = head6[h6];
        let mut depth = 0usize;
        while cur != u32::MAX && depth < CM5_CHAIN6_DEPTH {
            let mpos = cur as usize;
            let off = pos - mpos;
            let probe = best_len.max(5).min(max_len - 1);
            if off > 0 && s[mpos + probe] == s[pos + probe] && s[mpos] == s[pos] {
                let mut l = 1usize;
                while l < max_len && s[mpos + l] == s[pos + l] {
                    l += 1;
                }
                if l >= 6 {
                    let sc = cm5_match_score(l, off, false);
                    if sc > best_sc {
                        best_sc = sc;
                        best_len = l;
                        best_off = off;
                        best_kind = 8;
                        if l >= 176 || l == max_len {
                            return (best_len, best_off, best_kind);
                        }
                    }
                }
            }
            cur = prev6[mpos];
            depth += 1;
        }
    }

    if max_len >= 8 && best_len < 512 {
        let h8 = cm5_hash8(s, pos);
        let mut cur = head8[h8];
        let mut depth = 0usize;
        while cur != u32::MAX && depth < CM5_CHAIN8_DEPTH {
            let mpos = cur as usize;
            let off = pos - mpos;
            let probe = best_len.max(7).min(max_len - 1);
            if off > 0 && s[mpos + probe] == s[pos + probe] && s[mpos] == s[pos] {
                let mut l = 1usize;
                while l < max_len && s[mpos + l] == s[pos + l] {
                    l += 1;
                }
                if l >= 8 {
                    let sc = cm5_match_score(l, off, false);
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

    (best_len, best_off, best_kind)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn insert_cm5_pos(
    s: &[u8],
    pos: usize,
    head3: &mut [u32],
    head4: &mut [u32],
    prev4: &mut [u32],
    head6: &mut [u32],
    prev6: &mut [u32],
    head8: &mut [u32],
    prev8: &mut [u32],
) {
    let n = s.len();
    if pos + 3 <= n {
        head3[cm5_hash3(s, pos)] = pos as u32;
    }
    if pos + 4 <= n {
        let h4 = cm5_hash4(s, pos);
        prev4[pos] = head4[h4];
        head4[h4] = pos as u32;
    }
    if pos + 6 <= n {
        let h6 = cm5_hash6(s, pos);
        prev6[pos] = head6[h6];
        head6[h6] = pos as u32;
    }
    if pos + 8 <= n {
        let h8 = cm5_hash8(s, pos);
        prev8[pos] = head8[h8];
        head8[h8] = pos as u32;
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
fn build_icm_raw_ctxs8(ctx: &Cm5StreamCtx) -> [u64; 8] {
    let p0 = ctx.prev[0] as u64;
    let p1 = ctx.prev[1] as u64;
    let p2 = ctx.prev[2] as u64;
    let p3 = ctx.prev[3] as u64;
    let p4 = ctx.prev[4] as u64;
    let xm = (ctx.xml_mode & 3) as u64;

    let c_ord3 = (p0 | (p1 << 8) | (p2 << 16) | (xm << 24)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let c_ord4 = (p0 | (p1 << 8) | (p2 << 16) | (p3 << 24) | (xm << 32))
        .wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let c_ord6 = ctx.roll6.wrapping_mul(0x94D0_49BB_1331_11EB) ^ (xm << 49);
    let c_ord8_xml = ctx.roll8.wrapping_mul(0xD6E8_FEB8_6659_FD93)
        ^ ((ctx.active_xml_tag_h as u64) << 17)
        ^ (xm << 53);

    let tok_state = ((ctx.cur_tok_acc as u64) << 8) | (ctx.pend_multi as u64) | ((p0 & 0xF0) << 40);
    let c_word1 = ((ctx.last_word_h as u64).wrapping_mul(0xA076_1D64_78BD_642F))
        ^ tok_state.wrapping_mul(0xE703_7ED1_A0B4_28DB);
    let c_word2 = c_word1 ^ ((ctx.prev_word_h as u64).rotate_left(21).wrapping_mul(0x8EBC_6AF0_9C88_C6E3));
    let c_word3 = c_word2 ^ ((ctx.prev2_word_h as u64).rotate_left(37).wrapping_mul(0x5899_65CC_7537_4CC3));
    let c_sparse = (p0 | (p2 << 8) | (p4 << 16) | (xm << 24) | (((ctx.active_xml_tag_h & 0xFF) as u64) << 28))
        .wrapping_mul(0xEB44_ACCA_B455_D165);

    [
        c_ord3,
        c_ord4,
        c_ord6,
        c_ord8_xml,
        c_word1,
        c_word2,
        c_word3,
        c_sparse,
    ]
}

#[inline(always)]
fn derive_lo_nibble_ctxs8(hi_ctxs: &[u64; 8], m_hi: usize) -> [u64; 8] {
    let salt = ((m_hi as u64).wrapping_add(0x9E37)).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
    [
        hi_ctxs[0] ^ salt,
        hi_ctxs[1] ^ salt,
        hi_ctxs[2] ^ salt,
        hi_ctxs[3] ^ salt,
        hi_ctxs[4] ^ salt,
        hi_ctxs[5] ^ salt,
        hi_ctxs[6] ^ salt,
        hi_ctxs[7] ^ salt,
    ]
}

fn encode_cm5_wrt5_block(s: &[u8], mdl: &mut MolCm5Models, sctx: &mut Cm5StreamCtx) -> (Vec<u8>, usize) {
    let n = s.len();
    let mut rc = RangeEncoder::with_capacity((n / 3).max(64));
    let mut head3 = vec![u32::MAX; 262_144];
    let mut head4 = vec![u32::MAX; CM5_HASH4_SIZE];
    let mut prev4 = vec![u32::MAX; n.max(1)];
    let mut head6 = vec![u32::MAX; CM5_HASH6_SIZE];
    let mut prev6 = vec![u32::MAX; n.max(1)];
    let mut head8 = vec![u32::MAX; CM5_HASH8_SIZE];
    let mut prev8 = vec![u32::MAX; n.max(1)];

    let mut reps: [usize; 8] = [1; 8];
    let mut state: usize = 0;
    let mut skip_bytes = 0usize;

    let mut pos = 0usize;
    while pos < n {
        let (mut best_len, best_off, best_kind) = find_best_cm5_match(
            s, pos, &reps, &head3, &head4, &prev4, &head6, &prev6, &head8, &prev8,
        );

        if best_len >= 2 && best_len < 16 && pos + 1 < n {
            let (next_len, next_off, next_kind) = find_best_cm5_match(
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
            );
            if next_len >= 2 {
                let cur_sc = cm5_match_score(best_len, best_off, best_kind < 8);
                let nxt_sc = cm5_match_score(next_len, next_off, next_kind < 8);
                if nxt_sc > cur_sc + 8 {
                    best_len = 0;
                }
            }
        }

        let prev1 = sctx.prev[0];
        let prev2 = sctx.prev[1];
        let cls1 = wrt5_byte_class(prev1) & 15;
        let xm = (sctx.xml_mode & 3) as usize;
        let is_short_rep1 = best_len < 2 && reps[0] <= pos && s[pos - reps[0]] == s[pos];
        let m_ctx = ((state & 15) << 7) | (cls1 << 3) | (xm << 1) | usize::from(sctx.pend_multi > 0);
        let pos_ctx = cls1;

        if best_len >= 2 || is_short_rep1 {
            skip_bytes += best_len.max(1);
            rc.encode_bit(&mut mdl.is_match[m_ctx], 1);
            let r_ctx = ((state & 15) << 2) | (cls1 & 3);
            if is_short_rep1 {
                rc.encode_bit(&mut mdl.is_rep[r_ctx], 1);
                rc.encode_bit(&mut mdl.is_rep0[r_ctx], 0);
                let sr_ctx = ((state & 15) << 5) | (cls1 << 1) | usize::from(sctx.pend_multi > 0);
                rc.encode_bit(&mut mdl.is_rep0_short1[sr_ctx], 0);
                state = if state < 7 { 9 } else { 11 };
                insert_cm5_pos(
                    s, pos, &mut head3, &mut head4, &mut prev4, &mut head6, &mut prev6, &mut head8,
                    &mut prev8,
                );
                sctx.step(s[pos]);
                pos += 1;
            } else if best_kind < 8 {
                rc.encode_bit(&mut mdl.is_rep[r_ctx], 1);
                if best_kind == 0 {
                    rc.encode_bit(&mut mdl.is_rep0[r_ctx], 0);
                    let sr_ctx = ((state & 15) << 5) | (cls1 << 1) | usize::from(sctx.pend_multi > 0);
                    rc.encode_bit(&mut mdl.is_rep0_short1[sr_ctx], 1);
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
                                        rc.encode_bit(&mut mdl.is_rep6[r_ctx], u8::from(best_kind == 7));
                                    }
                                }
                            }
                        }
                    }
                    promote_rep8(&mut reps, best_kind);
                }
                MolCm5Models::encode_len(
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
                        insert_cm5_pos(
                            s, pos, &mut head3, &mut head4, &mut prev4, &mut head6, &mut prev6,
                            &mut head8, &mut prev8,
                        );
                    }
                    sctx.step(s[pos]);
                    pos += 1;
                }
            } else {
                rc.encode_bit(&mut mdl.is_rep[r_ctx], 0);
                MolCm5Models::encode_len(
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
                        insert_cm5_pos(
                            s, pos, &mut head3, &mut head4, &mut prev4, &mut head6, &mut prev6,
                            &mut head8, &mut prev8,
                        );
                    }
                    sctx.step(s[pos]);
                    pos += 1;
                }
            }
        } else {
            rc.encode_bit(&mut mdl.is_match[m_ctx], 0);
            let cls2 = wrt5_byte_class(prev2) & 3;
            let o1_ctx = ((prev1 as usize) << 4) | (cls2 << 2) | xm;
            let o2_ctx = ((prev2 as usize) << 8) | (prev1 as usize);

            let hi_ctxs = build_icm_raw_ctxs8(sctx);
            let mut icm_locs = mdl.alloc_icm_locs(&hi_ctxs);

            let has_word = sctx.last_word_h != 0;
            let has_word2 = sctx.prev_word_h != 0;
            let wrt_hit = u8::from(prev1 >= 0x80 || sctx.pend_multi > 0);
            let rep_shadow = u8::from(state >= 7 && reps[0] <= pos);

            let sym = s[pos];
            let mut m = 1usize;
            let mut m_nib = 1usize;
            let mut matched = state >= 7 && reps[0] <= pos;
            let mut match_byte = if matched { s[pos - reps[0]] } else { 0 };

            for b in (0..8).rev() {
                if b == 3 {
                    let lo_ctxs = derive_lo_nibble_ctxs8(&hi_ctxs, m);
                    icm_locs = mdl.alloc_icm_locs(&lo_ctxs);
                    m_nib = 1;
                }
                let node0_14 = m_nib - 1;
                let icm_sts = mdl.read_icm_states(&icm_locs, node0_14);
                let icm_high_hit = u8::from(icm_sts[1] != 0 || icm_sts[2] != 0 || icm_sts[3] != 0);
                let cm5_addr6 = ((xm as u8) & 3)
                    | (wrt_hit << 2)
                    | (icm_high_hit << 3)
                    | (u8::from(icm_sts[5] != 0) << 4)
                    | (rep_shadow << 5);
                let cm5_mode = eval_cm5_icm_wrt5_mix_gate2_lut6(cm5_addr6);

                let top_nib = usize::from(b < 4);
                let icm_grp_sub = ((xm & 1) << 1) | top_nib;
                let mbit = (match_byte >> 7) & 1;
                let mstate3 = if matched { 1 + (mbit as usize) } else { 0 };
                let w_cls = (cls1 << 6)
                    | ((xm & 1) << 5)
                    | (top_nib << 4)
                    | ((wrt_hit as usize) << 3)
                    | ((has_word as usize) << 2)
                    | mstate3;
                let sse_ctx = (cls1 << 5)
                    | ((xm & 1) << 4)
                    | (mstate3 << 2)
                    | ((has_word as usize) << 1)
                    | top_nib;
                let apm1_ctx = (mstate3 << 11) | ((prev1 as usize) << 3) | ((7 - b) as usize);
                let apm2_ctx = (cls1 << 6)
                    | ((xm & 3) << 4)
                    | (mstate3 << 2)
                    | ((has_word2 as usize) << 1)
                    | top_nib;

                let o1_idx = if matched {
                    ((1 + mbit as usize) << 8) + m
                } else {
                    m
                };
                let bit = (sym >> b) & 1;
                let (p_q11, stretches, k1, f1, k2, f2, k3, f3) = mdl.predict_cm5_bit(
                    o1_ctx,
                    o2_ctx,
                    o1_idx,
                    m,
                    &icm_sts,
                    icm_grp_sub,
                    w_cls,
                    sse_ctx,
                    apm1_ctx,
                    apm2_ctx,
                    cm5_mode,
                );
                rc.encode_bit_prob(p_q11, bit);
                mdl.commit_cm5_bit(
                    o1_ctx,
                    o2_ctx,
                    o1_idx,
                    m,
                    &icm_locs,
                    node0_14,
                    &icm_sts,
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
                    bit,
                );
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

            state = match state {
                0..=3 => 0,
                4..=9 => state - 3,
                _ => state - 6,
            };
            insert_cm5_pos(
                s, pos, &mut head3, &mut head4, &mut prev4, &mut head6, &mut prev6, &mut head8,
                &mut prev8,
            );
            sctx.step(sym);
            pos += 1;
        }
    }
    (rc.finish(), skip_bytes)
}

fn decode_cm5_wrt5_block(
    payload: &[u8],
    wrt_len: usize,
    mdl: &mut MolCm5Models,
    sctx: &mut Cm5StreamCtx,
) -> Result<Vec<u8>, &'static str> {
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
        let cls1 = wrt5_byte_class(prev1) & 15;
        let xm = (sctx.xml_mode & 3) as usize;
        let m_ctx = ((state & 15) << 7) | (cls1 << 3) | (xm << 1) | usize::from(sctx.pend_multi > 0);
        let pos_ctx = cls1;

        if rc.decode_bit(&mut mdl.is_match[m_ctx]) == 1 {
            let r_ctx = ((state & 15) << 2) | (cls1 & 3);
            if rc.decode_bit(&mut mdl.is_rep[r_ctx]) == 1 {
                let mut is_short1 = false;
                if rc.decode_bit(&mut mdl.is_rep0[r_ctx]) == 0 {
                    let sr_ctx = ((state & 15) << 5) | (cls1 << 1) | usize::from(sctx.pend_multi > 0);
                    if rc.decode_bit(&mut mdl.is_rep0_short1[sr_ctx]) == 0 {
                        is_short1 = true;
                    }
                } else {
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
                if is_short1 {
                    let off = reps[0];
                    if off == 0 || off > wrt_out.len() {
                        return Err("Corrupt short-rep offset in MLT5 decode");
                    }
                    let b = wrt_out[wrt_out.len() - off];
                    wrt_out.push(b);
                    state = if state < 7 { 9 } else { 11 };
                    sctx.step(b);
                } else {
                    let len = MolCm5Models::decode_len(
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
                        return Err("Corrupt rep offset in MLT5 decode");
                    }
                    let copy_len = len.min(wrt_len - wrt_out.len());
                    for _ in 0..copy_len {
                        let b = wrt_out[wrt_out.len() - off];
                        wrt_out.push(b);
                        sctx.step(b);
                    }
                }
            } else {
                let len = MolCm5Models::decode_len(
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
                    return Err("Corrupt match offset in MLT5 decode");
                }
                let copy_len = len.min(wrt_len - wrt_out.len());
                for _ in 0..copy_len {
                    let b = wrt_out[wrt_out.len() - off];
                    wrt_out.push(b);
                    sctx.step(b);
                }
            }
        } else {
            let cls2 = wrt5_byte_class(prev2) & 3;
            let o1_ctx = ((prev1 as usize) << 4) | (cls2 << 2) | xm;
            let o2_ctx = ((prev2 as usize) << 8) | (prev1 as usize);

            let hi_ctxs = build_icm_raw_ctxs8(sctx);
            let mut icm_locs = mdl.alloc_icm_locs(&hi_ctxs);

            let has_word = sctx.last_word_h != 0;
            let has_word2 = sctx.prev_word_h != 0;
            let wrt_hit = u8::from(prev1 >= 0x80 || sctx.pend_multi > 0);
            let rep_shadow = u8::from(state >= 7 && reps[0] <= pos);

            let mut m = 1usize;
            let mut m_nib = 1usize;
            let mut matched = state >= 7 && reps[0] <= pos;
            let mut match_byte = if matched { wrt_out[pos - reps[0]] } else { 0 };

            for b in (0..8).rev() {
                if b == 3 {
                    let lo_ctxs = derive_lo_nibble_ctxs8(&hi_ctxs, m);
                    icm_locs = mdl.alloc_icm_locs(&lo_ctxs);
                    m_nib = 1;
                }
                let node0_14 = m_nib - 1;
                let icm_sts = mdl.read_icm_states(&icm_locs, node0_14);
                let icm_high_hit = u8::from(icm_sts[1] != 0 || icm_sts[2] != 0 || icm_sts[3] != 0);
                let cm5_addr6 = ((xm as u8) & 3)
                    | (wrt_hit << 2)
                    | (icm_high_hit << 3)
                    | (u8::from(icm_sts[5] != 0) << 4)
                    | (rep_shadow << 5);
                let cm5_mode = eval_cm5_icm_wrt5_mix_gate2_lut6(cm5_addr6);

                let top_nib = usize::from(b < 4);
                let icm_grp_sub = ((xm & 1) << 1) | top_nib;
                let mbit = (match_byte >> 7) & 1;
                let mstate3 = if matched { 1 + (mbit as usize) } else { 0 };
                let w_cls = (cls1 << 6)
                    | ((xm & 1) << 5)
                    | (top_nib << 4)
                    | ((wrt_hit as usize) << 3)
                    | ((has_word as usize) << 2)
                    | mstate3;
                let sse_ctx = (cls1 << 5)
                    | ((xm & 1) << 4)
                    | (mstate3 << 2)
                    | ((has_word as usize) << 1)
                    | top_nib;
                let apm1_ctx = (mstate3 << 11) | ((prev1 as usize) << 3) | ((7 - b) as usize);
                let apm2_ctx = (cls1 << 6)
                    | ((xm & 3) << 4)
                    | (mstate3 << 2)
                    | ((has_word2 as usize) << 1)
                    | top_nib;

                let o1_idx = if matched {
                    ((1 + mbit as usize) << 8) + m
                } else {
                    m
                };
                let (p_q11, stretches, k1, f1, k2, f2, k3, f3) = mdl.predict_cm5_bit(
                    o1_ctx,
                    o2_ctx,
                    o1_idx,
                    m,
                    &icm_sts,
                    icm_grp_sub,
                    w_cls,
                    sse_ctx,
                    apm1_ctx,
                    apm2_ctx,
                    cm5_mode,
                );
                let bit = rc.decode_bit_prob(p_q11);
                mdl.commit_cm5_bit(
                    o1_ctx,
                    o2_ctx,
                    o1_idx,
                    m,
                    &icm_locs,
                    node0_14,
                    &icm_sts,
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
                    bit,
                );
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
            let sym = (m - 0x100) as u8;
            wrt_out.push(sym);
            state = match state {
                0..=3 => 0,
                4..=9 => state - 3,
                _ => state - 6,
            };
            sctx.step(sym);
        }
    }
    Ok(wrt_out)
}

pub fn compress_mol_ltcb_cm5_slice(raw_src: &[u8]) -> (Vec<u8>, Cm5CompressStats) {
    let t0 = Instant::now();
    let dict = Wrt5Dict::build_from_slice(raw_src);
    let dict_bytes = dict.serialize_front_coded();
    let mut mdl = MolCm5Models::new();
    let mut sctx = Cm5StreamCtx::default();
    let total_raw = raw_src.len();
    let num_blocks = if total_raw == 0 {
        0
    } else {
        total_raw.div_ceil(CM5_RAW_BLOCK_CAP)
    };
    let mut archive = Vec::with_capacity((total_raw / 5) + 64 + dict_bytes.len());
    archive.extend_from_slice(&MAGIC_CM5);
    archive.extend_from_slice(&(total_raw as u64).to_le_bytes());
    archive.extend_from_slice(&(num_blocks as u32).to_le_bytes());
    archive.extend_from_slice(&(dict_bytes.len() as u32).to_le_bytes());
    archive.extend_from_slice(&dict_bytes);

    let mut rung0_skip_bytes = 0usize;
    for chunk in raw_src.chunks(CM5_RAW_BLOCK_CAP) {
        let (wrt_vec, wrt_hits) = encode_wrt5_dynamic(chunk, &dict);
        let (payload, lz_skips) = encode_cm5_wrt5_block(&wrt_vec, &mut mdl, &mut sctx);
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

pub fn compress_mol_ltcb_cm5_file(
    path: &Path,
    max_bytes: Option<usize>,
) -> (Vec<u8>, Cm5CompressStats, String) {
    let t0 = Instant::now();
    let meta_len = fs::metadata(path).expect("Failed to stat --input").len() as usize;
    let target_len = match max_bytes {
        Some(m) if m < meta_len => m,
        _ => meta_len,
    };
    let dict = Wrt5Dict::build_from_file_stratified(path, target_len);
    let dict_bytes = dict.serialize_front_coded();
    let mut mdl = MolCm5Models::new();
    let mut sctx = Cm5StreamCtx::default();
    let num_blocks = if target_len == 0 {
        0
    } else {
        target_len.div_ceil(CM5_RAW_BLOCK_CAP)
    };
    let mut archive = Vec::with_capacity((target_len / 5) + 64 + dict_bytes.len());
    archive.extend_from_slice(&MAGIC_CM5);
    archive.extend_from_slice(&(target_len as u64).to_le_bytes());
    archive.extend_from_slice(&(num_blocks as u32).to_le_bytes());
    archive.extend_from_slice(&(dict_bytes.len() as u32).to_le_bytes());
    archive.extend_from_slice(&dict_bytes);

    let mut f = File::open(path).expect("Failed to open --input");
    let mut raw_hasher = Cm5StreamingSha256::new();
    let mut remaining = target_len;
    let mut chunk_buf = Vec::with_capacity(target_len.min(CM5_RAW_BLOCK_CAP));
    let mut rung0_skip_bytes = 0usize;

    while remaining > 0 {
        let want = remaining.min(CM5_RAW_BLOCK_CAP);
        chunk_buf.resize(want, 0);
        f.read_exact(&mut chunk_buf).expect("Failed to read input chunk");
        raw_hasher.update(&chunk_buf);
        let (wrt_vec, wrt_hits) = encode_wrt5_dynamic(&chunk_buf, &dict);
        let (payload, lz_skips) = encode_cm5_wrt5_block(&wrt_vec, &mut mdl, &mut sctx);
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

pub fn decompress_mol_ltcb_cm5_streaming_sha256(
    archive: &[u8],
    mut collect_out: Option<&mut Vec<u8>>,
) -> Result<(usize, String, f64), &'static str> {
    let t0 = Instant::now();
    if archive.len() < 20 || archive[0..4] != MAGIC_CM5 {
        return Err("Invalid MLT5 archive header");
    }
    let total_raw = u64::from_le_bytes(archive[4..12].try_into().unwrap()) as usize;
    let num_blocks = u32::from_le_bytes(archive[12..16].try_into().unwrap()) as usize;
    let dict_len = u32::from_le_bytes(archive[16..20].try_into().unwrap()) as usize;
    if 20 + dict_len > archive.len() {
        return Err("Truncated MLT5 global WRT5 dictionary");
    }
    let dict = Wrt5Dict::deserialize_front_coded(&archive[20..20 + dict_len])?;
    let mut mdl = MolCm5Models::new();
    let mut sctx = Cm5StreamCtx::default();
    let mut dec_hasher = Cm5StreamingSha256::new();
    let mut cursor = 20 + dict_len;
    let mut decoded_total = 0usize;

    for _ in 0..num_blocks {
        if cursor + 12 > archive.len() {
            return Err("Truncated MLT5 block header");
        }
        let blk_raw_len = u32::from_le_bytes(archive[cursor..cursor + 4].try_into().unwrap()) as usize;
        let blk_wrt_len =
            u32::from_le_bytes(archive[cursor + 4..cursor + 8].try_into().unwrap()) as usize;
        let blk_pay_len =
            u32::from_le_bytes(archive[cursor + 8..cursor + 12].try_into().unwrap()) as usize;
        cursor += 12;
        if cursor + blk_pay_len > archive.len() {
            return Err("Truncated MLT5 block payload");
        }
        let wrt_dec = decode_cm5_wrt5_block(
            &archive[cursor..cursor + blk_pay_len],
            blk_wrt_len,
            &mut mdl,
            &mut sctx,
        )?;
        cursor += blk_pay_len;
        let raw_blk = decode_wrt5_dynamic(&wrt_dec, &dict, blk_raw_len)?;
        if raw_blk.len() != blk_raw_len {
            return Err("MLT5 block raw length mismatch");
        }
        dec_hasher.update(&raw_blk);
        if let Some(ref mut dst) = collect_out {
            dst.extend_from_slice(&raw_blk);
        }
        decoded_total += raw_blk.len();
    }
    if decoded_total != total_raw {
        return Err("MLT5 total raw length mismatch");
    }
    Ok((
        decoded_total,
        dec_hasher.finalize_hex(),
        t0.elapsed().as_secs_f64() * 1000.0,
    ))
}

pub fn decompress_mol_ltcb_cm5_to_vec(archive: &[u8]) -> Result<(Vec<u8>, f64), &'static str> {
    if archive.len() < 20 {
        return Err("Invalid MLT5 archive");
    }
    let total_raw = u64::from_le_bytes(archive[4..12].try_into().unwrap()) as usize;
    let mut out = Vec::with_capacity(total_raw);
    let (_n, _sha, ms) = decompress_mol_ltcb_cm5_streaming_sha256(archive, Some(&mut out))?;
    Ok((out, ms))
}
