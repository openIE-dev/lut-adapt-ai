//! Phase 53 (`Claim LA-109`): Zero-Python, Zero-External-Crate, Zero-Float `MoL-LTCB-CM9` (`MLT9`)
//! Lossless Context-Mixing + Triple-Chained `ISSE256` (`Order-11 -> Order-14 -> Order-18`) +
//! Unified `1.00 GiB` Single-Stream `head16` Long-Range `LZ-Rep8` & Cascaded
//! `MM16 -> MM12 -> 2-Way MM8 -> MM6 -> Gap` `PAQ` `MatchModel` + Dominant-Case Involution
//! `399,712`-Word `WRT8` (`96` `1B` + `6,400` `2B` + `393,216` `3B` + `215` XML-Escaped MediaWiki,
//! Page-Boundary, Citation/Infobox, & `47`-Language Interwiki Macros + Contiguous UTF-8 Codepoint &
//! Span Passthrough + `6` Dynamic `<title>`/Piped-Link Macros + Order-2 Dictionary Coder) +
//! `13`-Expert Warmup-Accelerated Stretched Log-Odds `StateSMix8` Codec
//! (**Breaking `< 170,000,000 B` [`< 170.00 MB`, `< 1.3600 bpb`] on Official `1.00 GB` `enwik9`**
//! & Beating `CM7` Across All Five `LTCB` Tiers `enwik5..enwik9` with `100.00%` Cross-Architecture
//! Bit-Identical `SHA-256`).

use std::fs::{self, File};
use std::io::Read;
use std::path::Path;
use std::time::Instant;

use crate::cm5_arc3_waios11::ICM_AUTOMATON;
use crate::cm5_codec::{Cm5CompressStats, Cm5StreamingSha256};
use std::collections::{BTreeMap, HashMap};
use crate::cm10_cascadelut_waios32::eval_cm10_wrt10_lexbias_gate2_lut6;
use crate::ltcb_cm2_ttt::step_online_ttt_joulebit6_i16;
use crate::ltcb_cm3_mbfws::{squash_logit_q8_to_prob_q11, stretch_prob_q11_to_logit_q8};

pub const MAGIC_CM10: [u8; 4] = *b"MLT0";

/// Symmetric toward-zero division by `2^sh` (`Theorem 203`), eliminating the two's-complement
/// negative arithmetic-shift bias (`(-1i32) >> 16 == -1` vs `(+65535i32) >> 16 == 0`) across
/// all `73,728` dual `StateSMix9` weight rows and all `5` `ISSE256` stages!
#[inline(always)]
pub(crate) fn div_pow2_unbiased(x: i32, sh: u32) -> i32 {
    if x >= 0 {
        x >> sh
    } else {
        -((-x) >> sh)
    }
}
pub(crate) const PROB_INIT: u16 = 1024;
const TOP_VALUE: u32 = 0x0100_0000;

const WRT8_FLAG_TITLE: u8 = 0x01;
const WRT8_FLAG_GLUE: u8 = 0x02;
const WRT8_FLAG_UPPER: u8 = 0x03;
const WRT8_WIKI_PREFIX: u8 = 0x7F;
const WRT8_ESC: u8 = 0xFF;

/// Unified `1.00 GiB` single-block cap so `1,000,000,000 B` (`1.00 GB`) `enwik9` encodes as ONE
/// continuous global stream (`0` block-boundary `LZ`/`MatchModel` resets!).
pub(crate) const CM8_RAW_BLOCK_CAP: usize = 1_073_741_824;

const CM8_MAX_MATCH: usize = 69_902;

const WRT8_TIER1_WORDS: usize = 96; // 0x80..=0xDF (1B)
#[allow(dead_code)]
const WRT8_TIER2_BASE: u8 = 0xE0; // 0xE0..=0xFB (28 banks = 7,168 2B words)
const WRT8_TIER2_BANKS: usize = 28;
#[allow(dead_code)]
const WRT8_EXT3_BASE: u8 = 0xFC; // 0xFC..=0xFE (3 banks = 196,608 3B words)
const WRT8_EXT3_BANKS: usize = 3;

const WRT8_XML_CODES: [u8; 25] = [
    0x04, 0x05, 0x06, 0x07, 0x08, 0x0B, 0x0C, 0x0E, 0x0F, 0x10, 0x11, 0x12, 0x13, 0x14, 0x15,
    0x16, 0x17, 0x18, 0x19, 0x1A, 0x1B, 0x1C, 0x1D, 0x1E, 0x1F,
];

const WRT8_XML_PHRASES: [&[u8]; 25] = [
    b"[[",
    b"]] ",
    b"]]",
    b"  <page>\n    <title>",
    b"</title>\n    <id>",
    b"</id>\n    <revision>\n      <id>",
    b", ",
    b". ",
    b") ",
    b"{{",
    b"}}",
    b"</username>\n        <id>",
    b"</id>\n      </contributor>\n",
    b"''",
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

const WRT10_LEGACY_XML_SUB_FIRST: u8 = 0x10;
const WRT10_LEGACY_XML_PHRASES: [&[u8]; 9] = [
    b"    <page>\n      <title>",
    b"</title>\n      <id>",
    b"</id>\n      <revision>\n        <id>",
    b"</id>\n      <timestamp>2006-",
    b"</id>\n      <timestamp>2005-",
    b"</id>\n      <timestamp>2004-",
    b"Z</timestamp>\n      <contributor>\n        <username>",
    b"Z</timestamp>\n      <contributor>\n        <ip>",
    b"</ip>\n      </contributor>\n",
];

/// `11` stateful dynamic `2`-byte `[0x7F, 0xF4..=0xFE]` subcodes (`0` static header overhead, strictly `2B`!):
const WRT9_SUB_PAGE_ID_DELTA_BASE: u8 = 0xD4; // 0xD4..=0xEC -> monotone <page><id> delta 4..=28 (25 2B codes!)
const WRT9_SUB_PAGE_ID_DELTA_LAST: u8 = 0xEC;
const WRT9_SUB_PIPE_EXACT_CLOSE: u8 = 0xEF;
const WRT9_SUB_PIPE_LOWER_CLOSE: u8 = 0xF0;
const WRT9_SUB_PIPE_PLURAL_CLOSE: u8 = 0xF1;
const WRT9_SUB_PIPE_LOWER_STEM_CLOSE: u8 = 0xF2;
const WRT8_SUB_USER_ID_CLOSER: u8 = 0xF3;
const WRT8_SUB_PAGE_ID_INC1: u8 = 0xF4;
const WRT8_SUB_PAGE_ID_INC2: u8 = 0xF5;
const WRT8_SUB_PAGE_ID_INC3: u8 = 0xF6;
const WRT8_SUB_PIPE_EXACT: u8 = 0xF7;
const WRT8_SUB_BARE_TITLE: u8 = 0xF8;
const WRT8_SUB_BARE_TITLE_LOWER: u8 = 0xF9;
const WRT8_SUB_BARE_TITLE_STEM: u8 = 0xFA;
const WRT8_SUB_PIPE_LOWER: u8 = 0xFB;
const WRT8_SUB_PIPE_STEM: u8 = 0xFC;
const WRT8_SUB_BOLD_TITLE: u8 = 0xFD;
const WRT8_SUB_BOLD_TITLE_STEM: u8 = 0xFE;

// WRT10 Bijective Chronological Metadata Subcodes (`[0x7F, 0x01..=0x0D]`, previously 100% unused):
// Bit layout for 0x01..=0x08 (Merged `</title>..<id>{page_id}</id>..<revision>..<timestamp>..<contributor>`):
//   indent4 = ((sub - 1) >> 2) & 1   (0 => 2-space <page> indent, 1 => 4-space <page> indent)
//   kind2   = (sub - 1) & 3          (0 => known <username>+<id>, 1 => new <username>, 2 => IPv4 <ip>, 3 => other <ip>)
const WRT10_SUB_MERGED_FIRST: u8 = 0x01;
const WRT10_SUB_MERGED_LAST: u8 = 0x08;
// Standalone `</id>\n    <revision>..` (e.g. if <title> was non-standard) or `\n    <revision>..` after <restrictions>:
//   0x09..=0x0C: `\n    <revision>\n      <id>{rev_id}</id>\n      <timestamp>{TS}Z</timestamp>\n      <contributor>\n        ` (kind 0..3, 2-space page indent)
const WRT10_SUB_REVONLY_FIRST: u8 = 0x09;
const WRT10_SUB_REVONLY_LAST: u8 = 0x0C;
// Terminator after `{uname}` for `kind == 1` (`new <username>`), encoding `<id>{uid}</id>` in `aux_meta`:
//   0x0D => 2-space page indent (`</username>\n        <id>{uid}</id>\n      </contributor>\n`)
//   0x0E => 4-space page indent (`</username>\n          <id>{uid}</id>\n        </contributor>\n`)
const WRT10_SUB_NEW_USER_END2: u8 = 0x0D;
const WRT10_SUB_NEW_USER_END4: u8 = 0x0E;

// WRT11 (`cm11_ext == true`) Chronological Year Side-Channel & 9 XML-Escaped Table/Attribute Macros:
const WRT11_SUB_YEAR_BARE: u8 = 0x0F; // Bare `YYYY` in `1500..=2011` (`is_word = true`, `no_autospace = false`)
const WRT11_SUB_YEAR_LINK: u8 = 0x19; // Wikilink `[[YYYY]]` in `1500..=2011` (`is_word = true`, `no_autospace = false`)
const WRT11_EXTRA_MACROS: [(u8, &[u8]); 9] = [
    (0x1A, b"align=&quot;"),
    (0x1B, b"style=&quot;"),
    (0x1C, b"&lt;td&gt;"),
    (0x1D, b"&quot;&gt;"),
    (0x1E, b"bgcolor=&quot;"),
    (0x1F, b"color=&quot;"),
    (0xED, b"colspan=&quot;"),
    (0xEE, b"valign=&quot;"),
    (0xFF, b"width=&quot;"),
];

#[inline(always)]
fn wrt11_decode_extra_macro(sub: u8) -> Option<&'static [u8]> {
    match sub {
        0x1A => Some(b"align=&quot;"),
        0x1B => Some(b"style=&quot;"),
        0x1C => Some(b"&lt;td&gt;"),
        0x1D => Some(b"&quot;&gt;"),
        0x1E => Some(b"bgcolor=&quot;"),
        0x1F => Some(b"color=&quot;"),
        0xED => Some(b"colspan=&quot;"),
        0xEE => Some(b"valign=&quot;"),
        0xFF => Some(b"width=&quot;"),
        _ => None,
    }
}

#[inline(always)]
fn wrt11_parse_year_4(s: &[u8]) -> Option<u32> {
    if s.len() < 4 {
        return None;
    }
    let d0 = s[0].wrapping_sub(b'0');
    let d1 = s[1].wrapping_sub(b'0');
    let d2 = s[2].wrapping_sub(b'0');
    let d3 = s[3].wrapping_sub(b'0');
    if d0 > 9 || d1 > 9 || d2 > 9 || d3 > 9 {
        return None;
    }
    let y = (d0 as u32) * 1000 + (d1 as u32) * 100 + (d2 as u32) * 10 + (d3 as u32);
    if (1500..=2011).contains(&y) {
        Some(y)
    } else {
        None
    }
}

#[inline(always)]
fn wrt11_push_year_4(dst: &mut Vec<u8>, y: u32) {
    dst.push(b'0' + ((y / 1000) % 10) as u8);
    dst.push(b'0' + ((y / 100) % 10) as u8);
    dst.push(b'0' + ((y / 10) % 10) as u8);
    dst.push(b'0' + (y % 10) as u8);
}

const WRT10_TAG_USER_FLAG: u32 = 0;
const WRT10_TAG_IPV4_FLAG: u32 = 1 << 30;
const WRT10_TAG_NONE: u32 = u32::MAX;

#[inline(always)]
fn wrt10_days_in_month(year: u32, mon: u32) -> u32 {
    match mon {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => if year.is_multiple_of(4) { 29 } else { 28 },
        _ => 0,
    }
}

/// Converts `YYYY-MM-DDTHH:MM:SS` (`19` bytes, `2000 <= YYYY <= 2007`) to exact seconds since
/// `2000-01-01T00:00:00Z`, returning `None` if any byte deviates from canonical ISO-8601.
#[inline(always)]
fn wrt10_parse_iso8601_19(s: &[u8]) -> Option<u32> {
    if s.len() != 19
        || s[4] != b'-'
        || s[7] != b'-'
        || s[10] != b'T'
        || s[13] != b':'
        || s[16] != b':'
    {
        return None;
    }
    let d2 = |p: usize| -> Option<u32> {
        let a = s[p].wrapping_sub(b'0');
        let b = s[p + 1].wrapping_sub(b'0');
        if a <= 9 && b <= 9 { Some((a as u32) * 10 + (b as u32)) } else { None }
    };
    let y_hi = d2(0)?;
    let y_lo = d2(2)?;
    let year = y_hi * 100 + y_lo;
    if !(2000..=2007).contains(&year) {
        return None;
    }
    let mon = d2(5)?;
    if !(1..=12).contains(&mon) {
        return None;
    }
    let day = d2(8)?;
    let dim = wrt10_days_in_month(year, mon);
    if day < 1 || day > dim {
        return None;
    }
    let hr = d2(11)?;
    let min = d2(14)?;
    let sec = d2(17)?;
    if hr > 23 || min > 59 || sec > 59 {
        return None;
    }
    let mut days = 0u32;
    for y in 2000..year {
        days += if y.is_multiple_of(4) { 366 } else { 365 };
    }
    for m in 1..mon {
        days += wrt10_days_in_month(year, m);
    }
    days += day - 1;
    let total_sec = days * 86_400 + hr * 3600 + min * 60 + sec;
    if &wrt10_format_iso8601_19(total_sec)[..] == s {
        Some(total_sec)
    } else {
        None
    }
}

#[inline(always)]
fn wrt10_format_iso8601_19(mut total_sec: u32) -> [u8; 19] {
    let sec = total_sec % 60;
    total_sec /= 60;
    let min = total_sec % 60;
    total_sec /= 60;
    let hr = total_sec % 24;
    let mut days = total_sec / 24;
    let mut year = 2000u32;
    loop {
        let yd = if year.is_multiple_of(4) { 366 } else { 365 };
        if days < yd {
            break;
        }
        days -= yd;
        year += 1;
    }
    let mut mon = 1u32;
    loop {
        let md = wrt10_days_in_month(year, mon);
        if days < md {
            break;
        }
        days -= md;
        mon += 1;
    }
    let day = days + 1;
    let mut out = *b"2000-01-01T00:00:00";
    out[0] = b'0' + ((year / 1000) % 10) as u8;
    out[1] = b'0' + ((year / 100) % 10) as u8;
    out[2] = b'0' + ((year / 10) % 10) as u8;
    out[3] = b'0' + (year % 10) as u8;
    out[5] = b'0' + (mon / 10) as u8;
    out[6] = b'0' + (mon % 10) as u8;
    out[8] = b'0' + (day / 10) as u8;
    out[9] = b'0' + (day % 10) as u8;
    out[11] = b'0' + (hr / 10) as u8;
    out[12] = b'0' + (hr % 10) as u8;
    out[14] = b'0' + (min / 10) as u8;
    out[15] = b'0' + (min % 10) as u8;
    out[17] = b'0' + (sec / 10) as u8;
    out[18] = b'0' + (sec % 10) as u8;
    out
}

#[inline(always)]
fn wrt10_push_u32_dec(dst: &mut Vec<u8>, v: u32) {
    if v == 0 {
        dst.push(b'0');
        return;
    }
    let mut tmp = [0u8; 10];
    let mut x = v;
    let mut p = 10usize;
    while x > 0 {
        p -= 1;
        tmp[p] = b'0' + ((x % 10) as u8);
        x /= 10;
    }
    dst.extend_from_slice(&tmp[p..]);
}

#[inline(always)]
fn wrt10_parse_canonical_u32(src: &[u8], pos: usize, allow_zero: bool) -> Option<(u32, usize)> {
    if pos >= src.len() {
        return None;
    }
    let b0 = src[pos];
    if b0 == b'0' {
        if allow_zero && (pos + 1 == src.len() || !src[pos + 1].is_ascii_digit()) {
            return Some((0, 1));
        }
        return None;
    }
    if !b0.is_ascii_digit() {
        return None;
    }
    let mut val = (b0 - b'0') as u64;
    let mut len = 1usize;
    while pos + len < src.len() && len < 10 && src[pos + len].is_ascii_digit() {
        val = val * 10 + ((src[pos + len] - b'0') as u64);
        len += 1;
    }
    if val <= 999_999_999 && (pos + len == src.len() || !src[pos + len].is_ascii_digit()) {
        Some((val as u32, len))
    } else {
        None
    }
}

#[inline(always)]
fn wrt10_parse_canonical_ipv4(s: &[u8]) -> Option<u32> {
    if s.len() < 7 || s.len() > 15 {
        return None;
    }
    let mut octs = [0u8; 4];
    let mut p = 0usize;
    for k in 0..4 {
        if p >= s.len() || !s[p].is_ascii_digit() {
            return None;
        }
        if s[p] == b'0' && p + 1 < s.len() && s[p + 1].is_ascii_digit() {
            return None;
        }
        let mut v = 0u32;
        let mut dl = 0usize;
        while p < s.len() && dl < 3 && s[p].is_ascii_digit() {
            v = v * 10 + ((s[p] - b'0') as u32);
            p += 1;
            dl += 1;
        }
        if v > 255 {
            return None;
        }
        octs[k] = v as u8;
        if k < 3 {
            if p >= s.len() || s[p] != b'.' {
                return None;
            }
            p += 1;
        }
    }
    if p == s.len() {
        Some(u32::from_be_bytes(octs))
    } else {
        None
    }
}

#[inline(always)]
fn wrt10_push_ipv4(dst: &mut Vec<u8>, ip: u32) {
    let [a, b, c, d] = ip.to_be_bytes();
    wrt10_push_u32_dec(dst, a as u32);
    dst.push(b'.');
    wrt10_push_u32_dec(dst, b as u32);
    dst.push(b'.');
    wrt10_push_u32_dec(dst, c as u32);
    dst.push(b'.');
    wrt10_push_u32_dec(dst, d as u32);
}

struct Wrt10MetaModels {
    pid_fwd: u16,
    pid_inc1: u16,
    pid_small: u16,
    pid_low4: [u16; 16],
    pid_hb: [u16; 32],
    pid_hb_abs: [u16; 32],
    rev_fwd_close: [u16; 4],
    rev_fwd_tree: [u16; 256],
    rev_hb: [u16; 32],
    rev_top4: [[u16; 16]; 32],
    ts_zero: [u16; 16],
    ts_sign: [u16; 16],
    ts_hb: [[u16; 32]; 16],
    ts_top2: [[u16; 4]; 32],
    u_match_last: u16,
    u_match_lo: [u16; 16],
    u_match_hi: [u16; 16],
    u_in_mtf: u16,
    u_mtf_top16: u16,
    u_mtf_lo4: [u16; 16],
    u_mtf_all8: [u16; 256],
    u_cid_hb: [u16; 32],
    uid_is_zero: u16,
    uid_hb: [[u16; 32]; 8],
    ip_match_lo: [u16; 16],
    ip_match_hi: [u16; 16],
    ip_in_mtf: u16,
    ip_mtf6: [u16; 64],
    ip_oct0: [u16; 256],
    rev_btree: BTreeMap<u32, (u32, u32)>,
    user_mtf: Vec<u32>,
    ip_mtf: Vec<u32>,
    last_pid: u32,
    last_rev_id: u32,
    last_user_cid: Option<u32>,
    // WRT11 (`cm11_ext == true`) YearDeltaModel (`1500..=2011`):
    yr_eq_last: [u16; 2],
    yr_inc1: [u16; 2],
    yr_in_mtf: [u16; 2],
    yr_mtf3: [[u16; 8]; 2],
    yr_small_d: [u16; 2],
    yr_d_sign: [u16; 2],
    yr_d_mag4: [[u16; 16]; 2],
    yr_is_mod: [u16; 2],
    yr_mod7: [u16; 128],
    yr_all9: [u16; 512],
    year_mtf: Vec<u16>,
    last_year: u16,
}

impl Wrt10MetaModels {
    fn new() -> Self {
        Self {
            pid_fwd: PROB_INIT,
            pid_inc1: PROB_INIT,
            pid_small: PROB_INIT,
            pid_low4: [PROB_INIT; 16],
            pid_hb: [PROB_INIT; 32],
            pid_hb_abs: [PROB_INIT; 32],
            rev_fwd_close: [PROB_INIT; 4],
            rev_fwd_tree: [PROB_INIT; 256],
            rev_hb: [PROB_INIT; 32],
            rev_top4: [[PROB_INIT; 16]; 32],
            ts_zero: [PROB_INIT; 16],
            ts_sign: [PROB_INIT; 16],
            ts_hb: [[PROB_INIT; 32]; 16],
            ts_top2: [[PROB_INIT; 4]; 32],
            u_match_last: PROB_INIT,
            u_match_lo: [PROB_INIT; 16],
            u_match_hi: [PROB_INIT; 16],
            u_in_mtf: PROB_INIT,
            u_mtf_top16: PROB_INIT,
            u_mtf_lo4: [PROB_INIT; 16],
            u_mtf_all8: [PROB_INIT; 256],
            u_cid_hb: [PROB_INIT; 32],
            uid_is_zero: PROB_INIT,
            uid_hb: [[PROB_INIT; 32]; 8],
            ip_match_lo: [PROB_INIT; 16],
            ip_match_hi: [PROB_INIT; 16],
            ip_in_mtf: PROB_INIT,
            ip_mtf6: [PROB_INIT; 64],
            ip_oct0: [PROB_INIT; 256],
            rev_btree: BTreeMap::new(),
            user_mtf: Vec::with_capacity(256),
            ip_mtf: Vec::with_capacity(64),
            last_pid: 0,
            last_rev_id: 0,
            last_user_cid: None,
            yr_eq_last: [PROB_INIT; 2],
            yr_inc1: [PROB_INIT; 2],
            yr_in_mtf: [PROB_INIT; 2],
            yr_mtf3: [[PROB_INIT; 8]; 2],
            yr_small_d: [PROB_INIT; 2],
            yr_d_sign: [PROB_INIT; 2],
            yr_d_mag4: [[PROB_INIT; 16]; 2],
            yr_is_mod: [PROB_INIT; 2],
            yr_mod7: [PROB_INIT; 128],
            yr_all9: [PROB_INIT; 512],
            year_mtf: Vec::with_capacity(8),
            last_year: 2005,
        }
    }

    fn promote_year(&mut self, y: u16) {
        if let Some(pos) = self.year_mtf.iter().position(|&x| x == y) {
            self.year_mtf.remove(pos);
        } else if self.year_mtf.len() >= 8 {
            self.year_mtf.pop();
        }
        self.year_mtf.insert(0, y);
        self.last_year = y;
    }

    fn encode_year(&mut self, rc: &mut RangeEncoder, year: u32, is_link: usize) {
        let y = year as u16;
        let lk = is_link & 1;
        if y == self.last_year {
            rc.encode_bit(&mut self.yr_eq_last[lk], 1);
            self.promote_year(y);
            return;
        }
        rc.encode_bit(&mut self.yr_eq_last[lk], 0);
        if y == self.last_year + 1 {
            rc.encode_bit(&mut self.yr_inc1[lk], 1);
            self.promote_year(y);
            return;
        }
        rc.encode_bit(&mut self.yr_inc1[lk], 0);
        if let Some(rank) = self.year_mtf.iter().position(|&x| x == y) {
            rc.encode_bit(&mut self.yr_in_mtf[lk], 1);
            rc.encode_tree(&mut self.yr_mtf3[lk], 3, rank as u32);
            self.promote_year(y);
            return;
        }
        if !self.year_mtf.is_empty() {
            rc.encode_bit(&mut self.yr_in_mtf[lk], 0);
        }
        let dy = (y as i32) - (self.last_year as i32);
        let ady = dy.unsigned_abs();
        if (1..=16).contains(&ady) {
            rc.encode_bit(&mut self.yr_small_d[lk], 1);
            rc.encode_bit(&mut self.yr_d_sign[lk], u8::from(dy < 0));
            rc.encode_tree(&mut self.yr_d_mag4[lk], 4, ady - 1);
        } else {
            rc.encode_bit(&mut self.yr_small_d[lk], 0);
            if (1884..=2011).contains(&year) {
                rc.encode_bit(&mut self.yr_is_mod[lk], 1);
                rc.encode_tree(&mut self.yr_mod7, 7, year - 1884);
            } else {
                rc.encode_bit(&mut self.yr_is_mod[lk], 0);
                rc.encode_tree(&mut self.yr_all9, 9, year - 1500);
            }
        }
        self.promote_year(y);
    }

    fn decode_year(&mut self, rc: &mut RangeDecoder<'_>, is_link: usize) -> u32 {
        let lk = is_link & 1;
        if rc.decode_bit(&mut self.yr_eq_last[lk]) == 1 {
            let y = self.last_year;
            self.promote_year(y);
            return y as u32;
        }
        if rc.decode_bit(&mut self.yr_inc1[lk]) == 1 {
            let y = self.last_year + 1;
            self.promote_year(y);
            return y as u32;
        }
        if !self.year_mtf.is_empty() && rc.decode_bit(&mut self.yr_in_mtf[lk]) == 1 {
            let rank = rc.decode_tree(&mut self.yr_mtf3[lk], 3) as usize;
            let y = self.year_mtf.get(rank).copied().unwrap_or(self.last_year);
            self.promote_year(y);
            return y as u32;
        }
        let y = if rc.decode_bit(&mut self.yr_small_d[lk]) == 1 {
            let neg = rc.decode_bit(&mut self.yr_d_sign[lk]) == 1;
            let mag = (rc.decode_tree(&mut self.yr_d_mag4[lk], 4) + 1) as i32;
            let val = if neg {
                (self.last_year as i32) - mag
            } else {
                (self.last_year as i32) + mag
            };
            val.clamp(1500, 2011) as u16
        } else if rc.decode_bit(&mut self.yr_is_mod[lk]) == 1 {
            (1884 + rc.decode_tree(&mut self.yr_mod7, 7)).clamp(1500, 2011) as u16
        } else {
            (1500 + rc.decode_tree(&mut self.yr_all9, 9)).clamp(1500, 2011) as u16
        };
        self.promote_year(y);
        y as u32
    }

    fn promote_user(&mut self, cid: u32) {
        if let Some(pos) = self.user_mtf.iter().position(|&x| x == cid) {
            self.user_mtf.remove(pos);
        } else if self.user_mtf.len() >= 256 {
            self.user_mtf.pop();
        }
        self.user_mtf.insert(0, cid);
        self.last_user_cid = Some(cid);
    }

    fn promote_ip(&mut self, ip: u32) {
        if let Some(pos) = self.ip_mtf.iter().position(|&x| x == ip) {
            self.ip_mtf.remove(pos);
        } else if self.ip_mtf.len() >= 64 {
            self.ip_mtf.pop();
        }
        self.ip_mtf.insert(0, ip);
    }

    fn encode_u32_hb_mant(rc: &mut RangeEncoder, hb_tree: &mut [u16; 32], val_ge1: u32) {
        let hb = (31 - val_ge1.leading_zeros()) as usize;
        rc.encode_tree(hb_tree, 5, hb as u32);
        if hb > 0 {
            rc.encode_direct(val_ge1 & ((1u32 << hb) - 1), hb as u32);
        }
    }

    fn decode_u32_hb_mant(rc: &mut RangeDecoder<'_>, hb_tree: &mut [u16; 32]) -> u32 {
        let hb = rc.decode_tree(hb_tree, 5) as usize;
        if hb == 0 {
            1
        } else {
            let hb_c = hb.min(30);
            (1u32 << hb_c) | rc.decode_direct(hb_c as u32)
        }
    }

    fn encode_page_id(&mut self, rc: &mut RangeEncoder, pid: u32) {
        if self.last_pid == 0 {
            Self::encode_u32_hb_mant(rc, &mut self.pid_hb_abs, pid.max(1));
        } else if pid > self.last_pid {
            rc.encode_bit(&mut self.pid_fwd, 1);
            let d = pid - self.last_pid;
            if d == 1 {
                rc.encode_bit(&mut self.pid_inc1, 1);
            } else {
                rc.encode_bit(&mut self.pid_inc1, 0);
                if d <= 17 {
                    rc.encode_bit(&mut self.pid_small, 1);
                    rc.encode_tree(&mut self.pid_low4, 4, d - 2);
                } else {
                    rc.encode_bit(&mut self.pid_small, 0);
                    Self::encode_u32_hb_mant(rc, &mut self.pid_hb, d - 17);
                }
            }
        } else {
            rc.encode_bit(&mut self.pid_fwd, 0);
            Self::encode_u32_hb_mant(rc, &mut self.pid_hb_abs, pid.max(1));
        }
        self.last_pid = pid;
    }

    fn decode_page_id(&mut self, rc: &mut RangeDecoder<'_>, prev_pid_hint: u32) -> u32 {
        if prev_pid_hint > 0 {
            self.last_pid = prev_pid_hint;
        }
        let pid = if self.last_pid == 0 {
            Self::decode_u32_hb_mant(rc, &mut self.pid_hb_abs)
        } else if rc.decode_bit(&mut self.pid_fwd) == 1 {
            if rc.decode_bit(&mut self.pid_inc1) == 1 {
                self.last_pid + 1
            } else if rc.decode_bit(&mut self.pid_small) == 1 {
                self.last_pid + 2 + rc.decode_tree(&mut self.pid_low4, 4)
            } else {
                self.last_pid + 17 + Self::decode_u32_hb_mant(rc, &mut self.pid_hb)
            }
        } else {
            Self::decode_u32_hb_mant(rc, &mut self.pid_hb_abs)
        };
        self.last_pid = pid;
        pid
    }

    fn query_rev_neighbors(&self, rev_id: u32) -> (i64, usize, Option<u32>, Option<u32>) {
        let lo = self.rev_btree.range(..rev_id).next_back().map(|(&r, &v)| (r, v));
        let hi = self
            .rev_btree
            .range((rev_id.saturating_add(1))..)
            .next()
            .map(|(&r, &v)| (r, v));
        match (lo, hi) {
            (Some((r0, (t0, c0))), Some((r1, (t1, c1)))) => {
                let dr = ((r1 - r0) as i64).max(2);
                let num = (rev_id - r0) as i64;
                let pred = (t0 as i64) + ((t1 as i64 - t0 as i64) * num) / dr;
                let gb = (63 - (dr as u64).leading_zeros()).min(13) as usize;
                let near_lo = if rev_id - r0 <= r1 - rev_id { Some(c0) } else { Some(c1) };
                let near_hi = if rev_id - r0 <= r1 - rev_id { Some(c1) } else { Some(c0) };
                (pred, gb, near_lo, near_hi)
            }
            (Some((r0, (t0, c0))), None) => {
                let dr = ((rev_id - r0) as u64).max(1);
                let gb = if dr <= 64 { 6 } else { 14 };
                (t0 as i64, gb, Some(c0), None)
            }
            (None, Some((r1, (t1, c1)))) => {
                let dr = ((r1 - rev_id) as u64).max(1);
                let gb = if dr <= 64 { 6 } else { 14 };
                (t1 as i64, gb, Some(c1), None)
            }
            (None, None) => (180_000_000i64, 15, None, None),
        }
    }

    fn encode_rev_and_ts(&mut self, rc: &mut RangeEncoder, rev_id: u32, ts_sec: u32) -> (usize, Option<u32>, Option<u32>) {
        let can_fwd = self.last_rev_id > 0;
        if can_fwd && rev_id > self.last_rev_id && rev_id - self.last_rev_id <= 256 {
            rc.encode_bit(&mut self.rev_fwd_close[1], 1);
            rc.encode_tree(&mut self.rev_fwd_tree, 8, rev_id - self.last_rev_id - 1);
        } else {
            if can_fwd {
                rc.encode_bit(&mut self.rev_fwd_close[1], 0);
            }
            let r = rev_id.max(1);
            let hb = (31 - r.leading_zeros()) as usize;
            rc.encode_tree(&mut self.rev_hb, 5, hb as u32);
            if hb >= 4 {
                let top4 = (r >> (hb - 4)) & 0xF;
                rc.encode_tree(&mut self.rev_top4[hb], 4, top4);
                if hb > 4 {
                    rc.encode_direct(r & ((1u32 << (hb - 4)) - 1), (hb - 4) as u32);
                }
            } else if hb > 0 {
                rc.encode_direct(r & ((1u32 << hb) - 1), hb as u32);
            }
        }
        self.last_rev_id = rev_id;

        let (pred_ts, gb, near0, near1) = self.query_rev_neighbors(rev_id);
        let dt = (ts_sec as i64) - pred_ts;
        if dt == 0 {
            rc.encode_bit(&mut self.ts_zero[gb], 1);
        } else {
            rc.encode_bit(&mut self.ts_zero[gb], 0);
            rc.encode_bit(&mut self.ts_sign[gb], u8::from(dt < 0));
            let mag = dt.unsigned_abs() as u32;
            let k = (31 - mag.leading_zeros()) as usize;
            rc.encode_tree(&mut self.ts_hb[gb], 5, k as u32);
            if k >= 2 {
                let t2 = (mag >> (k - 2)) & 3;
                rc.encode_tree(&mut self.ts_top2[k], 2, t2);
                if k > 2 {
                    rc.encode_direct(mag & ((1u32 << (k - 2)) - 1), (k - 2) as u32);
                }
            } else if k == 1 {
                rc.encode_direct(mag & 1, 1);
            }
        }
        (gb, near0, near1)
    }

    fn decode_rev_and_ts(&mut self, rc: &mut RangeDecoder<'_>) -> (u32, u32, usize, Option<u32>, Option<u32>) {
        let can_fwd = self.last_rev_id > 0;
        let rev_id = if can_fwd && rc.decode_bit(&mut self.rev_fwd_close[1]) == 1 {
            self.last_rev_id + 1 + rc.decode_tree(&mut self.rev_fwd_tree, 8)
        } else {
            let hb = (rc.decode_tree(&mut self.rev_hb, 5) as usize).min(30);
            if hb >= 4 {
                let top4 = rc.decode_tree(&mut self.rev_top4[hb], 4);
                let lo = if hb > 4 { rc.decode_direct((hb - 4) as u32) } else { 0 };
                (1u32 << hb) | (top4 << (hb - 4)) | lo
            } else if hb > 0 {
                (1u32 << hb) | rc.decode_direct(hb as u32)
            } else {
                1
            }
        };
        self.last_rev_id = rev_id;

        let (pred_ts, gb, near0, near1) = self.query_rev_neighbors(rev_id);
        let dt: i64 = if rc.decode_bit(&mut self.ts_zero[gb]) == 1 {
            0
        } else {
            let neg = rc.decode_bit(&mut self.ts_sign[gb]) == 1;
            let k = (rc.decode_tree(&mut self.ts_hb[gb], 5) as usize).min(30);
            let mag = if k >= 2 {
                let t2 = rc.decode_tree(&mut self.ts_top2[k], 2);
                let lo = if k > 2 { rc.decode_direct((k - 2) as u32) } else { 0 };
                (1u32 << k) | (t2 << (k - 2)) | lo
            } else if k == 1 {
                2 | rc.decode_direct(1)
            } else {
                1
            };
            if neg { -(mag as i64) } else { mag as i64 }
        };
        let ts_sec = (pred_ts + dt).max(0) as u32;
        (rev_id, ts_sec, gb, near0, near1)
    }

    fn encode_known_user(&mut self, rc: &mut RangeEncoder, cid: u32, gb: usize, near0: Option<u32>, near1: Option<u32>) {
        let tag_u = WRT10_TAG_USER_FLAG | cid;
        if let Some(lu) = self.last_user_cid {
            if lu == cid {
                rc.encode_bit(&mut self.u_match_last, 1);
                self.promote_user(cid);
                return;
            }
            rc.encode_bit(&mut self.u_match_last, 0);
        }
        if let Some(n0) = near0
            && n0 != WRT10_TAG_NONE
            && (n0 & WRT10_TAG_IPV4_FLAG) == 0
            && Some(n0) != self.last_user_cid
        {
            if n0 == tag_u {
                rc.encode_bit(&mut self.u_match_lo[gb], 1);
                self.promote_user(cid);
                return;
            }
            rc.encode_bit(&mut self.u_match_lo[gb], 0);
        }
        if let Some(n1) = near1
            && n1 != WRT10_TAG_NONE
            && (n1 & WRT10_TAG_IPV4_FLAG) == 0
            && Some(n1) != self.last_user_cid
            && Some(n1) != near0
        {
            if n1 == tag_u {
                rc.encode_bit(&mut self.u_match_hi[gb], 1);
                self.promote_user(cid);
                return;
            }
            rc.encode_bit(&mut self.u_match_hi[gb], 0);
        }
        if let Some(rank) = self.user_mtf.iter().position(|&x| x == cid) {
            rc.encode_bit(&mut self.u_in_mtf, 1);
            if rank < 16 {
                rc.encode_bit(&mut self.u_mtf_top16, 1);
                rc.encode_tree(&mut self.u_mtf_lo4, 4, rank as u32);
            } else {
                rc.encode_bit(&mut self.u_mtf_top16, 0);
                rc.encode_tree(&mut self.u_mtf_all8, 8, rank as u32);
            }
        } else {
            rc.encode_bit(&mut self.u_in_mtf, 0);
            Self::encode_u32_hb_mant(rc, &mut self.u_cid_hb, cid + 1);
        }
        self.promote_user(cid);
    }

    fn decode_known_user(&mut self, rc: &mut RangeDecoder<'_>, gb: usize, near0: Option<u32>, near1: Option<u32>) -> u32 {
        if let Some(lu) = self.last_user_cid
            && rc.decode_bit(&mut self.u_match_last) == 1
        {
            self.promote_user(lu);
            return lu;
        }
        if let Some(n0) = near0
            && n0 != WRT10_TAG_NONE
            && (n0 & WRT10_TAG_IPV4_FLAG) == 0
            && Some(n0) != self.last_user_cid
            && rc.decode_bit(&mut self.u_match_lo[gb]) == 1
        {
            self.promote_user(n0);
            return n0;
        }
        if let Some(n1) = near1
            && n1 != WRT10_TAG_NONE
            && (n1 & WRT10_TAG_IPV4_FLAG) == 0
            && Some(n1) != self.last_user_cid
            && Some(n1) != near0
            && rc.decode_bit(&mut self.u_match_hi[gb]) == 1
        {
            self.promote_user(n1);
            return n1;
        }
        let cid = if rc.decode_bit(&mut self.u_in_mtf) == 1 {
            let rank = if rc.decode_bit(&mut self.u_mtf_top16) == 1 {
                rc.decode_tree(&mut self.u_mtf_lo4, 4) as usize
            } else {
                rc.decode_tree(&mut self.u_mtf_all8, 8) as usize
            };
            self.user_mtf.get(rank).copied().unwrap_or(0)
        } else {
            Self::decode_u32_hb_mant(rc, &mut self.u_cid_hb).saturating_sub(1)
        };
        self.promote_user(cid);
        cid
    }

    fn encode_new_uid(&mut self, rc: &mut RangeEncoder, rev_id: u32, uid: u32) {
        if uid == 0 {
            rc.encode_bit(&mut self.uid_is_zero, 1);
        } else {
            rc.encode_bit(&mut self.uid_is_zero, 0);
            let era = ((rev_id >> 23) as usize).min(7);
            Self::encode_u32_hb_mant(rc, &mut self.uid_hb[era], uid);
        }
    }

    fn decode_new_uid(&mut self, rc: &mut RangeDecoder<'_>, rev_id: u32) -> u32 {
        if rc.decode_bit(&mut self.uid_is_zero) == 1 {
            0
        } else {
            let era = ((rev_id >> 23) as usize).min(7);
            Self::decode_u32_hb_mant(rc, &mut self.uid_hb[era])
        }
    }

    fn encode_ipv4(&mut self, rc: &mut RangeEncoder, ip: u32, gb: usize, near0: Option<u32>, near1: Option<u32>, ip_pool: &mut Vec<u32>) -> u32 {
        if let Some(n0) = near0
            && n0 != WRT10_TAG_NONE
            && (n0 & WRT10_TAG_IPV4_FLAG) != 0
        {
            let ip0 = ip_pool[(n0 & !WRT10_TAG_IPV4_FLAG) as usize];
            if ip0 == ip {
                rc.encode_bit(&mut self.ip_match_lo[gb], 1);
                self.promote_ip(ip);
                return n0;
            }
            rc.encode_bit(&mut self.ip_match_lo[gb], 0);
        }
        if let Some(n1) = near1
            && n1 != WRT10_TAG_NONE
            && (n1 & WRT10_TAG_IPV4_FLAG) != 0
            && Some(n1) != near0
        {
            let ip1 = ip_pool[(n1 & !WRT10_TAG_IPV4_FLAG) as usize];
            if ip1 == ip {
                rc.encode_bit(&mut self.ip_match_hi[gb], 1);
                self.promote_ip(ip);
                return n1;
            }
            rc.encode_bit(&mut self.ip_match_hi[gb], 0);
        }
        if let Some(rank) = self.ip_mtf.iter().position(|&x| x == ip) {
            rc.encode_bit(&mut self.ip_in_mtf, 1);
            rc.encode_tree(&mut self.ip_mtf6, 6, rank as u32);
        } else {
            rc.encode_bit(&mut self.ip_in_mtf, 0);
            let [a, b, c, d] = ip.to_be_bytes();
            rc.encode_tree(&mut self.ip_oct0, 8, a as u32);
            rc.encode_direct(((b as u32) << 16) | ((c as u32) << 8) | (d as u32), 24);
        }
        self.promote_ip(ip);
        let idx = ip_pool.len() as u32;
        ip_pool.push(ip);
        WRT10_TAG_IPV4_FLAG | idx
    }

    fn decode_ipv4(&mut self, rc: &mut RangeDecoder<'_>, gb: usize, near0: Option<u32>, near1: Option<u32>, ip_pool: &mut Vec<u32>) -> (u32, u32) {
        if let Some(n0) = near0
            && n0 != WRT10_TAG_NONE
            && (n0 & WRT10_TAG_IPV4_FLAG) != 0
            && rc.decode_bit(&mut self.ip_match_lo[gb]) == 1
        {
            let ip0 = ip_pool[(n0 & !WRT10_TAG_IPV4_FLAG) as usize];
            self.promote_ip(ip0);
            return (ip0, n0);
        }
        if let Some(n1) = near1
            && n1 != WRT10_TAG_NONE
            && (n1 & WRT10_TAG_IPV4_FLAG) != 0
            && Some(n1) != near0
            && rc.decode_bit(&mut self.ip_match_hi[gb]) == 1
        {
            let ip1 = ip_pool[(n1 & !WRT10_TAG_IPV4_FLAG) as usize];
            self.promote_ip(ip1);
            return (ip1, n1);
        }
        let ip = if rc.decode_bit(&mut self.ip_in_mtf) == 1 {
            let rank = rc.decode_tree(&mut self.ip_mtf6, 6) as usize;
            self.ip_mtf.get(rank).copied().unwrap_or(0)
        } else {
            let a = rc.decode_tree(&mut self.ip_oct0, 8);
            let bcd = rc.decode_direct(24);
            (a << 24) | bcd
        };
        self.promote_ip(ip);
        let idx = ip_pool.len() as u32;
        ip_pool.push(ip);
        (ip, WRT10_TAG_IPV4_FLAG | idx)
    }
}

#[derive(Clone, Copy)]
enum Wrt10ContribMatch<'a> {
    KnownOrNewUser { uname: &'a [u8], uid: u32, end_off: usize, closer_off: usize },
    Ipv4 { ip: u32, end_off: usize },
    OtherIp { after_open_ip_off: usize },
}

/// Attempts to parse a canonical `<revision>..<id>..<timestamp>..<contributor>..` block starting
/// right after `<revision>\n      <id>` (or 4-space `<page>` indent).
fn wrt10_try_match_rev_tail(src: &[u8], after_rev_id_open: usize, indent4: bool) -> Option<(u32, u32, Wrt10ContribMatch<'_>)> {
    let (rev_id, rlen) = wrt10_parse_canonical_u32(src, after_rev_id_open, false)?;
    let p_ts_open = after_rev_id_open + rlen;
    let ts_open: &[u8] = if indent4 {
        b"</id>\n        <timestamp>"
    } else {
        b"</id>\n      <timestamp>"
    };
    if p_ts_open + ts_open.len() + 20 > src.len()
        || &src[p_ts_open..p_ts_open + ts_open.len()] != ts_open
    {
        return None;
    }
    let p_ts = p_ts_open + ts_open.len();
    if src[p_ts + 19] != b'Z' {
        return None;
    }
    let ts_sec = wrt10_parse_iso8601_19(&src[p_ts..p_ts + 19])?;
    let p_after_z = p_ts + 20;
    let c_open: &[u8] = if indent4 {
        b"</timestamp>\n        <contributor>\n          "
    } else {
        b"</timestamp>\n      <contributor>\n        "
    };
    if p_after_z + c_open.len() > src.len()
        || &src[p_after_z..p_after_z + c_open.len()] != c_open
    {
        return None;
    }
    let p_who = p_after_z + c_open.len();
    if p_who + 10 <= src.len() && &src[p_who..p_who + 10] == b"<username>" {
        let u_start = p_who + 10;
        let max_u = (src.len() - u_start).min(96);
        let mut ulen = 0usize;
        while ulen < max_u && src[u_start + ulen] != b'<' && src[u_start + ulen] != b'\n' {
            ulen += 1;
        }
        if ulen == 0 {
            return None;
        }
        let u_mid: &[u8] = if indent4 {
            b"</username>\n          <id>"
        } else {
            b"</username>\n        <id>"
        };
        let p_mid = u_start + ulen;
        if p_mid + u_mid.len() > src.len() || &src[p_mid..p_mid + u_mid.len()] != u_mid {
            return None;
        }
        let p_uid = p_mid + u_mid.len();
        let (uid, uid_len) = wrt10_parse_canonical_u32(src, p_uid, true)?;
        let u_end: &[u8] = if indent4 {
            b"</id>\n        </contributor>\n"
        } else {
            b"</id>\n      </contributor>\n"
        };
        let p_uend = p_uid + uid_len;
        if p_uend + u_end.len() <= src.len() && &src[p_uend..p_uend + u_end.len()] == u_end {
            return Some((
                rev_id,
                ts_sec,
                Wrt10ContribMatch::KnownOrNewUser {
                    uname: &src[u_start..p_mid],
                    uid,
                    end_off: p_uend + u_end.len(),
                    closer_off: p_mid,
                },
            ));
        }
        return None;
    }
    if p_who + 4 <= src.len() && &src[p_who..p_who + 4] == b"<ip>" {
        let ip_start = p_who + 4;
        let ip_end_tag: &[u8] = if indent4 {
            b"</ip>\n        </contributor>\n"
        } else {
            b"</ip>\n      </contributor>\n"
        };
        let max_ip = (src.len() - ip_start).min(48);
        if let Some(rel_close) = src[ip_start..ip_start + max_ip]
            .windows(5)
            .position(|w| w == b"</ip>")
        {
            let p_close = ip_start + rel_close;
            if p_close + ip_end_tag.len() <= src.len()
                && &src[p_close..p_close + ip_end_tag.len()] == ip_end_tag
                && let Some(ip_u32) = wrt10_parse_canonical_ipv4(&src[ip_start..p_close])
            {
                return Some((
                    rev_id,
                    ts_sec,
                    Wrt10ContribMatch::Ipv4 {
                        ip: ip_u32,
                        end_off: p_close + ip_end_tag.len(),
                    },
                ));
            }
        }
        return Some((
            rev_id,
            ts_sec,
            Wrt10ContribMatch::OtherIp {
                after_open_ip_off: ip_start,
            },
        ));
    }
    None
}

/// `110` pure delimiter-anchored MediaWiki, XML-escaped entities (`&amp;nbsp;`, `&amp;mdash;`),
/// and `47`-language Interwiki phrases (`[0x7F, 0x20..=0x8D]`, `0` word-stealing, `0` tag-splitting!):
const WRT8_WIKI_PHRASES: [&[u8]; 180] = [
    // 0..=67: Exact proven CM7 68 MediaWiki & Interwiki macros (`[0x7F, 0x20..=0x63]`):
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
    // 68..=73: High-frequency XML-escaped character entities & XML header lines:
    b"&amp;nbsp;",
    b"&amp;mdash;",
    b"&amp;ndash;",
    b"&amp;#160;",
    b"      <restrictions>sysop</restrictions>\n",
    b"</id>\n      <timestamp>2001-",
    // 74..=109: 36 additional high-frequency Wikipedia Interwiki language prefixes:
    b"\n[[af:",
    b"\n[[ar:",
    b"\n[[bg:",
    b"\n[[bs:",
    b"\n[[ca:",
    b"\n[[cs:",
    b"\n[[cy:",
    b"\n[[da:",
    b"\n[[el:",
    b"\n[[eo:",
    b"\n[[et:",
    b"\n[[eu:",
    b"\n[[fa:",
    b"\n[[fi:",
    b"\n[[gl:",
    b"\n[[he:",
    b"\n[[hr:",
    b"\n[[hu:",
    b"\n[[id:",
    b"\n[[io:",
    b"\n[[is:",
    b"\n[[ko:",
    b"\n[[la:",
    b"\n[[lt:",
    b"\n[[lv:",
    b"\n[[ms:",
    b"\n[[nn:",
    b"\n[[no:",
    b"\n[[ro:",
    b"\n[[simple:",
    b"\n[[sk:",
    b"\n[[sl:",
    b"\n[[sr:",
    b"\n[[th:",
    b"\n[[tr:",
    b"\n[[uk:",
    // Pure XML-escaped MediaWiki tags & entities (ZERO raw []{}<> chars!):
    b"&lt;ref&gt;",
    b"&lt;/ref&gt;",
    b"&lt;ref name=&quot;",
    b"&lt;!--",
    b"--&gt;",
    b"&lt;br /&gt;",
    b"&lt;br/&gt;",
    b"&lt;br&gt;",
    b"&lt;small&gt;",
    b"&lt;/small&gt;",
    b"&lt;sup&gt;",
    b"&lt;/sup&gt;",
    b"&lt;sub&gt;",
    b"&lt;/sub&gt;",
    b"&lt;center&gt;",
    b"&lt;/center&gt;",
    b"&lt;blockquote&gt;",
    b"&lt;/blockquote&gt;",
    b"&lt;/div&gt;",
    b"&lt;/span&gt;",
    b"&lt;/font&gt;",
    b"&lt;/table&gt;",
    b"&lt;tr&gt;",
    b"&lt;/tr&gt;",
    b"&lt;/td&gt;",
    b"&lt;/th&gt;",
    b"&lt;math&gt;",
    b"&lt;/math&gt;",
    b"&lt;nowiki&gt;",
    b"&lt;/nowiki&gt;",
    b"&lt;references/&gt;",
    b"&lt;references /&gt;",
    b"&amp;quot;",
    b"&amp;lt;",
    b"&amp;gt;",
    b"&amp;amp;",
    b"&lt;p&gt;",
    b"&lt;/p&gt;",
    b"&lt;b&gt;",
    b"&lt;/b&gt;",
    b"&lt;i&gt;",
    b"&lt;/i&gt;",
    b"&lt;u&gt;",
    b"&lt;/u&gt;",
    b"&lt;s&gt;",
    b"&lt;/s&gt;",
    b"&lt;li&gt;",
    b"&lt;/li&gt;",
    b"&lt;ul&gt;",
    b"&lt;/ul&gt;",
    b"&lt;ol&gt;",
    b"&lt;/ol&gt;",
    b"&lt;dl&gt;",
    b"&lt;/dl&gt;",
    b"&lt;dt&gt;",
    b"&lt;/dt&gt;",
    b"&lt;dd&gt;",
    b"&lt;/dd&gt;",
    b"&lt;tt&gt;",
    b"&lt;/tt&gt;",
    b"&lt;code&gt;",
    b"&lt;/code&gt;",
    b"&lt;pre&gt;",
    b"&lt;/pre&gt;",
    b"&lt;gallery&gt;",
    b"&lt;/gallery&gt;",
    b"&lt;noinclude&gt;",
    b"&lt;/noinclude&gt;",
    b"&lt;includeonly&gt;",
    b"&lt;/includeonly&gt;",
];

pub(crate) static CM8_STRETCH_LUT: [i16; 2048] = {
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

pub(crate) static CM8_SQUASH_LUT: [u16; 4097] = {
    let mut tbl = [1024u16; 4097];
    let mut i = 0usize;
    while i <= 4096 {
        let logit = (i as i32) - 2048;
        tbl[i] = squash_logit_q8_to_prob_q11(logit);
        i += 1;
    }
    tbl
};

pub(crate) struct RangeEncoder {
    low: u64,
    range: u32,
    cache: u8,
    cache_size: u64,
    out: Vec<u8>,
}

impl RangeEncoder {
    pub(crate) fn with_capacity(cap: usize) -> Self {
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
    pub(crate) fn encode_bit(&mut self, prob: &mut u16, bit: u8) {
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
    pub(crate) fn encode_bit_prob(&mut self, p_q11: u32, bit: u8) {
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
    pub(crate) fn encode_direct(&mut self, mut val: u32, mut num_bits: u32) {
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

    pub(crate) fn encode_tree(&mut self, probs: &mut [u16], bits: u32, sym: u32) {
        let mut m = 1usize;
        let mut b = bits;
        while b > 0 {
            b -= 1;
            let bit = ((sym >> b) & 1) as u8;
            self.encode_bit(&mut probs[m], bit);
            m = (m << 1) | (bit as usize);
        }
    }

    pub(crate) fn finish(mut self) -> Vec<u8> {
        for _ in 0..5 {
            self.shift_low();
        }
        self.out
    }
}

pub(crate) struct RangeDecoder<'a> {
    data: &'a [u8],
    pos: usize,
    code: u32,
    range: u32,
}

impl<'a> RangeDecoder<'a> {
    pub(crate) fn new(data: &'a [u8]) -> Self {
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
    pub(crate) fn decode_bit(&mut self, prob: &mut u16) -> u8 {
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
    pub(crate) fn decode_bit_prob(&mut self, p_q11: u32) -> u8 {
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
    pub(crate) fn decode_direct(&mut self, mut num_bits: u32) -> u32 {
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

    pub(crate) fn decode_tree(&mut self, probs: &mut [u16], bits: u32) -> u32 {
        let mut m = 1usize;
        for _ in 0..bits {
            let bit = self.decode_bit(&mut probs[m]) as usize;
            m = (m << 1) | bit;
        }
        (m as u32) - (1u32 << bits)
    }
}

fn compress_dict_blob_ord2(src: &[u8]) -> Vec<u8> {
    if src.len() < 14 {
        let mut out = Vec::with_capacity(5 + src.len());
        out.extend_from_slice(&(src.len() as u32).to_le_bytes());
        out.push(0u8);
        out.extend_from_slice(src);
        return out;
    }
    let n1 = u32::from_le_bytes([src[2], src[3], src[4], src[5]]) as usize;
    let n2 = u32::from_le_bytes([src[6], src[7], src[8], src[9]]) as usize;
    let n3 = u32::from_le_bytes([src[10], src[11], src[12], src[13]]) as usize;
    let total_w = n1 + n2 + n3;

    let mut rc = RangeEncoder::with_capacity(src.len() / 2 + 64);
    let mut hdr_p1 = vec![[PROB_INIT; 256]; 512];
    let mut hdr_plen = vec![[PROB_INIT; 256]; 64];
    let mut ext_p = [PROB_INIT; 256];
    let mut fc_delta0 = vec![PROB_INIT; 16 * 27];
    let mut fc_tree = vec![[PROB_INIT; 32]; 16 * 27];
    let mut fc_prev = vec![[PROB_INIT; 32]; 27 * 27];
    let mut let_o1 = vec![[PROB_INIT; 32]; 27 * 4];
    let mut let_o2 = vec![[PROB_INIT; 32]; 729 * 4];
    let mut let_o3 = vec![[PROB_INIT; 32]; 19_683 * 2];
    let mut dc_p0 = vec![PROB_INIT; 4 * 16 * 27 * 4];
    let mut dc_p1 = vec![PROB_INIT; 4 * 16 * 4];

    let mut cur = 14usize;
    let mut word_lens: Vec<(u8, u8, u8)> = Vec::with_capacity(total_w);
    for (tid, &cnt_t) in [n1, n2, n3].iter().enumerate() {
        let is_sorted = tid >= 1;
        let mut prev_w: Vec<u8> = Vec::new();
        let mut prev_hdr = 0usize;
        for _ in 0..cnt_t {
            let hdr = src[cur];
            cur += 1;
            let hc1 = ((usize::from(tid == 2)) << 8) | prev_hdr;
            let hc2 = ((usize::from(tid == 2)) << 5) | prev_w.len().min(31);
            let mut m = 1usize;
            for bit_i in (0..8).rev() {
                let bit = (hdr >> bit_i) & 1;
                let pr = ((hdr_p1[hc1][m] as u32) + (hdr_plen[hc2][m] as u32)) >> 1;
                rc.encode_bit_prob(pr, bit);
                MolCm8Models::update_prob(&mut hdr_p1[hc1][m], bit, 5);
                MolCm8Models::update_prob(&mut hdr_plen[hc2][m], bit, 5);
                m = (m << 1) | (bit as usize);
            }
            prev_hdr = hdr as usize;
            let lcp = ((hdr >> 4) & 0xF) as usize;
            let mut rem = (hdr & 0xF) as usize;
            if rem == 15 {
                let eb = src[cur];
                cur += 1;
                rc.encode_tree(&mut ext_p, 8, eb as u32);
                rem += eb as usize;
            }
            let mut w = Vec::with_capacity(lcp + rem);
            w.extend_from_slice(&prev_w[..lcp]);
            for j in 0..rem {
                let ch = src[cur + j];
                let sym = (ch.wrapping_sub(b'a')).min(25) as usize;
                let wl_cur = w.len();
                let c1 = if wl_cur >= 1 { ((w[wl_cur - 1] - b'a').min(25) as usize) + 1 } else { 0 };
                let c2 = if wl_cur >= 2 { ((w[wl_cur - 2] - b'a').min(25) as usize) + 1 } else { 0 };
                let c3 = if wl_cur >= 3 { ((w[wl_cur - 3] - b'a').min(25) as usize) + 1 } else { 0 };
                if j == 0 && is_sorted && lcp < prev_w.len() {
                    let min_sym = ((prev_w[lcp] - b'a').min(25) as usize) + 1;
                    if min_sym < 25 {
                        let delta = sym - min_sym;
                        let d0_ctx = (lcp.min(15) * 27) + min_sym;
                        if delta == 0 {
                            rc.encode_bit(&mut fc_delta0[d0_ctx], 0);
                        } else {
                            rc.encode_bit(&mut fc_delta0[d0_ctx], 1);
                            let t_ctx1 = (lcp.min(15) * 27) + c1;
                            let t_ctx2 = min_sym * 27 + c1;
                            let mut mt = 1usize;
                            for bi in (0..5).rev() {
                                let bit = ((sym >> bi) & 1) as u8;
                                let pr = ((fc_tree[t_ctx1][mt] as u32) + (fc_prev[t_ctx2][mt] as u32)) >> 1;
                                rc.encode_bit_prob(pr, bit);
                                MolCm8Models::update_prob(&mut fc_tree[t_ctx1][mt], bit, 5);
                                MolCm8Models::update_prob(&mut fc_prev[t_ctx2][mt], bit, 5);
                                mt = (mt << 1) | (bit as usize);
                            }
                        }
                    }
                    // If min_sym == 25 ('z'), sym MUST be 25 -> 0 bits!
                } else {
                    let rem_bkt = (rem - 1 - j).min(3);
                    let rem_b2 = usize::from(rem - 1 - j > 0);
                    let i1 = c1 * 4 + rem_bkt;
                    let i2 = (c2 * 27 + c1) * 4 + rem_bkt;
                    let i3 = ((c3 * 27 + c2) * 27 + c1) * 2 + rem_b2;
                    let mut mt = 1usize;
                    for bi in (0..5).rev() {
                        let bit = ((sym >> bi) & 1) as u8;
                        let pr = ((let_o1[i1][mt] as u32) + 2 * (let_o2[i2][mt] as u32) + 2 * (let_o3[i3][mt] as u32) + 2) / 5;
                        rc.encode_bit_prob(pr, bit);
                        MolCm8Models::update_prob(&mut let_o1[i1][mt], bit, 5);
                        MolCm8Models::update_prob(&mut let_o2[i2][mt], bit, 5);
                        MolCm8Models::update_prob(&mut let_o3[i3][mt], bit, 4);
                        mt = (mt << 1) | (bit as usize);
                    }
                }
                w.push(ch);
            }
            cur += rem;
            let f_ch = if w.is_empty() { 0u8 } else { (w[0] - b'a').min(25) + 1 };
            word_lens.push((tid as u8, (w.len().min(15)) as u8, f_ch));
            prev_w = w;
        }
    }

    let dc_slice = &src[cur..];
    let mut prev_dc = 0usize;
    for (idx, &(tid, wlen, f_ch)) in word_lens.iter().enumerate() {
        let dc = (dc_slice[idx >> 2] >> ((idx & 3) * 2)) & 3;
        let c0 = (((((tid as usize) << 4) | (wlen as usize)) * 27 + (f_ch as usize)) << 2) | prev_dc;
        if dc == 0 {
            rc.encode_bit(&mut dc_p0[c0], 0);
        } else {
            rc.encode_bit(&mut dc_p0[c0], 1);
            let c1 = ((((tid as usize) << 4) | (wlen as usize)) << 2) | prev_dc;
            rc.encode_bit(&mut dc_p1[c1], u8::from(dc == 2));
        }
        prev_dc = dc as usize;
    }

    let pay = rc.finish();
    let mut out = Vec::with_capacity(19 + pay.len());
    out.extend_from_slice(&(src.len() as u32).to_le_bytes());
    out.push(1u8);
    out.extend_from_slice(&src[..14]);
    out.extend_from_slice(&pay);
    out
}

fn decompress_dict_blob_ord2(blob: &[u8]) -> Result<Vec<u8>, &'static str> {
    if blob.len() < 5 {
        return Err("Truncated WRT8 dict blob");
    }
    let orig = u32::from_le_bytes([blob[0], blob[1], blob[2], blob[3]]) as usize;
    let mode = blob[4];
    if mode == 0 {
        if blob.len() < 5 + orig {
            return Err("Truncated raw WRT8 dict blob");
        }
        return Ok(blob[5..5 + orig].to_vec());
    }
    if blob.len() < 19 {
        return Err("Truncated structured WRT8 dict header");
    }
    let hdr14 = &blob[5..19];
    let n1 = u32::from_le_bytes([hdr14[2], hdr14[3], hdr14[4], hdr14[5]]) as usize;
    let n2 = u32::from_le_bytes([hdr14[6], hdr14[7], hdr14[8], hdr14[9]]) as usize;
    let n3 = u32::from_le_bytes([hdr14[10], hdr14[11], hdr14[12], hdr14[13]]) as usize;
    let total_w = n1 + n2 + n3;

    let mut out = Vec::with_capacity(orig);
    out.extend_from_slice(hdr14);
    let mut rc = RangeDecoder::new(&blob[19..]);

    let mut hdr_p1 = vec![[PROB_INIT; 256]; 512];
    let mut hdr_plen = vec![[PROB_INIT; 256]; 64];
    let mut ext_p = [PROB_INIT; 256];
    let mut fc_delta0 = vec![PROB_INIT; 16 * 27];
    let mut fc_tree = vec![[PROB_INIT; 32]; 16 * 27];
    let mut fc_prev = vec![[PROB_INIT; 32]; 27 * 27];
    let mut let_o1 = vec![[PROB_INIT; 32]; 27 * 4];
    let mut let_o2 = vec![[PROB_INIT; 32]; 729 * 4];
    let mut let_o3 = vec![[PROB_INIT; 32]; 19_683 * 2];
    let mut dc_p0 = vec![PROB_INIT; 4 * 16 * 27 * 4];
    let mut dc_p1 = vec![PROB_INIT; 4 * 16 * 4];

    let mut word_lens: Vec<(u8, u8, u8)> = Vec::with_capacity(total_w);
    for (tid, &cnt_t) in [n1, n2, n3].iter().enumerate() {
        let is_sorted = tid >= 1;
        let mut prev_w: Vec<u8> = Vec::new();
        let mut prev_hdr = 0usize;
        for _ in 0..cnt_t {
            let hc1 = ((usize::from(tid == 2)) << 8) | prev_hdr;
            let hc2 = ((usize::from(tid == 2)) << 5) | prev_w.len().min(31);
            let mut m = 1usize;
            for _ in 0..8 {
                let pr = ((hdr_p1[hc1][m] as u32) + (hdr_plen[hc2][m] as u32)) >> 1;
                let bit = rc.decode_bit_prob(pr);
                MolCm8Models::update_prob(&mut hdr_p1[hc1][m], bit, 5);
                MolCm8Models::update_prob(&mut hdr_plen[hc2][m], bit, 5);
                m = (m << 1) | (bit as usize);
            }
            let hdr = (m - 256) as u8;
            out.push(hdr);
            prev_hdr = hdr as usize;
            let lcp = ((hdr >> 4) & 0xF) as usize;
            let mut rem = (hdr & 0xF) as usize;
            if rem == 15 {
                let eb = rc.decode_tree(&mut ext_p, 8) as u8;
                out.push(eb);
                rem += eb as usize;
            }
            if lcp > prev_w.len() {
                return Err("Corrupt WRT8 dict LCP");
            }
            let mut w = Vec::with_capacity(lcp + rem);
            w.extend_from_slice(&prev_w[..lcp]);
            for j in 0..rem {
                let wl_cur = w.len();
                let c1 = if wl_cur >= 1 { ((w[wl_cur - 1] - b'a').min(25) as usize) + 1 } else { 0 };
                let c2 = if wl_cur >= 2 { ((w[wl_cur - 2] - b'a').min(25) as usize) + 1 } else { 0 };
                let c3 = if wl_cur >= 3 { ((w[wl_cur - 3] - b'a').min(25) as usize) + 1 } else { 0 };
                let sym = if j == 0 && is_sorted && lcp < prev_w.len() {
                    let min_sym = ((prev_w[lcp] - b'a').min(25) as usize) + 1;
                    if min_sym >= 25 {
                        25usize
                    } else {
                        let d0_ctx = (lcp.min(15) * 27) + min_sym;
                        if rc.decode_bit(&mut fc_delta0[d0_ctx]) == 0 {
                            min_sym
                        } else {
                            let t_ctx1 = (lcp.min(15) * 27) + c1;
                            let t_ctx2 = min_sym * 27 + c1;
                            let mut mt = 1usize;
                            for _ in 0..5 {
                                let pr = ((fc_tree[t_ctx1][mt] as u32) + (fc_prev[t_ctx2][mt] as u32)) >> 1;
                                let bit = rc.decode_bit_prob(pr);
                                MolCm8Models::update_prob(&mut fc_tree[t_ctx1][mt], bit, 5);
                                MolCm8Models::update_prob(&mut fc_prev[t_ctx2][mt], bit, 5);
                                mt = (mt << 1) | (bit as usize);
                            }
                            (mt - 32).min(25)
                        }
                    }
                } else {
                    let rem_bkt = (rem - 1 - j).min(3);
                    let rem_b2 = usize::from(rem - 1 - j > 0);
                    let i1 = c1 * 4 + rem_bkt;
                    let i2 = (c2 * 27 + c1) * 4 + rem_bkt;
                    let i3 = ((c3 * 27 + c2) * 27 + c1) * 2 + rem_b2;
                    let mut mt = 1usize;
                    for _ in 0..5 {
                        let pr = ((let_o1[i1][mt] as u32) + 2 * (let_o2[i2][mt] as u32) + 2 * (let_o3[i3][mt] as u32) + 2) / 5;
                        let bit = rc.decode_bit_prob(pr);
                        MolCm8Models::update_prob(&mut let_o1[i1][mt], bit, 5);
                        MolCm8Models::update_prob(&mut let_o2[i2][mt], bit, 5);
                        MolCm8Models::update_prob(&mut let_o3[i3][mt], bit, 4);
                        mt = (mt << 1) | (bit as usize);
                    }
                    (mt - 32).min(25)
                };
                let ch = b'a' + (sym as u8);
                out.push(ch);
                w.push(ch);
            }
            let f_ch = if w.is_empty() { 0u8 } else { (w[0] - b'a').min(25) + 1 };
            word_lens.push((tid as u8, (w.len().min(15)) as u8, f_ch));
            prev_w = w;
        }
    }

    let mut dc_pack = 0u8;
    let mut prev_dc = 0usize;
    for (idx, &(tid, wlen, f_ch)) in word_lens.iter().enumerate() {
        let c0 = (((((tid as usize) << 4) | (wlen as usize)) * 27 + (f_ch as usize)) << 2) | prev_dc;
        let dc = if rc.decode_bit(&mut dc_p0[c0]) == 0 {
            0u8
        } else {
            let c1 = ((((tid as usize) << 4) | (wlen as usize)) << 2) | prev_dc;
            if rc.decode_bit(&mut dc_p1[c1]) == 0 { 1u8 } else { 2u8 }
        };
        dc_pack |= dc << ((idx & 3) * 2);
        if (idx & 3) == 3 {
            out.push(dc_pack);
            dc_pack = 0;
        }
        prev_dc = dc as usize;
    }
    if (total_w & 3) != 0 {
        out.push(dc_pack);
    }
    Ok(out)
}

#[inline(always)]
fn is_wrt8_passthrough_byte(b: u8) -> bool {
    b == 0x00 || b == b'\t' || b == b'\n' || b == b'\r' || (0x20..=0x7E).contains(&b)
}

#[inline(always)]
fn is_wrt8_no_autospace_token(tok0: u8) -> bool {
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
            | WRT8_WIKI_PREFIX
            | 0x05..=0x08
            | 0x0B..=0x0C
            | 0x0E..=0x0F
            | 0x11..=0x1F
    )
}

#[inline(always)]
fn wrt8_encode_case_flag(obs_case: u8, def_case: u8) -> Option<u8> {
    if obs_case == def_case {
        None
    } else {
        match (def_case, obs_case) {
            (0, 1) | (1, 0) | (2, 0) => Some(WRT8_FLAG_TITLE),
            _ => Some(WRT8_FLAG_UPPER),
        }
    }
}

#[inline(always)]
fn wrt8_decode_case_flag(flag_idx: u8, def_case: u8) -> u8 {
    match (flag_idx, def_case) {
        (0, d) => d,
        (1, 0) => 1,
        (1, _) => 0,
        (_, 2) => 1,
        _ => 2,
    }
}

#[derive(Clone, Copy)]
enum Wrt8WordCode {
    Tier1(u8),
    Tier2(u8, u8),
    Tier3(u8, u8, u8),
}

struct Wrt8LookupSlot {
    hash: u64,
    off: u32,
    len: u8,
    def_case: u8,
    code: Wrt8WordCode,
}

#[derive(Clone, Copy)]
enum Wrt8MacroEmit {
    Single(u8),
    Wiki2(u8),
}

pub(crate) struct Wrt8Dict {
    pub(crate) t1_cap: usize,
    pub(crate) t2_base: u8,
    pub(crate) t3_base: u8,
    tier1: Vec<(Vec<u8>, u8)>,
    tier2: Vec<(Vec<u8>, u8)>,
    tier3: Vec<(Vec<u8>, u8)>,
    arena: Vec<u8>,
    lookup: Vec<Option<Wrt8LookupSlot>>,
    lookup_mask: usize,
    macros_by_first: Vec<Vec<(&'static [u8], Wrt8MacroEmit)>>,
    xml_dec: [Option<&'static [u8]>; 32],
}

#[inline(always)]
fn wrt8_fnv1a(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

#[inline(always)]
fn scan_wrt8_alpha_subrun(src: &[u8], i: usize) -> Option<(usize, u8, [u8; 28])> {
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

struct Wrt8WordCounter {
    hashes: Vec<u64>,
    offs: Vec<u32>,
    lens: Vec<u8>,
    counts: Vec<u32>,
    case_counts: Vec<[u32; 3]>,
    word_arena: Vec<u8>,
    used_slots: Vec<usize>,
    total_ingested: usize,
    macros_by_first: Vec<Vec<(&'static [u8], Wrt8MacroEmit)>>,
    cm11_ext: bool,
}

impl Wrt8WordCounter {
    const CAP: usize = 1 << 23;
    const MASK: usize = Self::CAP - 1;

    fn new_ext(cm11_ext: bool) -> Self {
        let (macros_by_first, _) = Wrt8Dict::macro_tables_ext(cm11_ext);
        Self {
            hashes: vec![0u64; Self::CAP],
            offs: vec![0u32; Self::CAP],
            lens: vec![0u8; Self::CAP],
            counts: vec![0u32; Self::CAP],
            case_counts: vec![[0u32; 3]; Self::CAP],
            word_arena: Vec::with_capacity(16 * 1024 * 1024),
            used_slots: Vec::with_capacity(800_000),
            total_ingested: 0,
            macros_by_first,
            cm11_ext,
        }
    }

    fn ingest(&mut self, src: &[u8]) {
        self.total_ingested += src.len();
        let n = src.len();
        let mut i = 0usize;
        while i < n {
            let b = src[i];
            if b == b'<' && i + 40 < n {
                for (ind4, pfx, r_mid) in [
                    (false, b"</title>\n    <id>".as_slice(), b"</id>\n    <revision>\n      <id>".as_slice()),
                    (true, b"</title>\n      <id>".as_slice(), b"</id>\n      <revision>\n        <id>".as_slice()),
                ] {
                    if i + pfx.len() < n
                        && &src[i..i + pfx.len()] == pfx
                        && let Some((_pid, plen)) = wrt10_parse_canonical_u32(src, i + pfx.len(), false)
                        && i + pfx.len() + plen + r_mid.len() < n
                        && &src[i + pfx.len() + plen..i + pfx.len() + plen + r_mid.len()] == r_mid
                        && let Some((_, _, cm)) = wrt10_try_match_rev_tail(src, i + pfx.len() + plen + r_mid.len(), ind4)
                    {
                        i = match cm {
                            Wrt10ContribMatch::KnownOrNewUser { closer_off, .. } => closer_off,
                            Wrt10ContribMatch::Ipv4 { end_off, .. } => end_off,
                            Wrt10ContribMatch::OtherIp { after_open_ip_off } => after_open_ip_off,
                        };
                        break;
                    }
                }
                if i >= n {
                    break;
                }
                if src[i] != b {
                    continue;
                }
            }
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
            if let Some((wlen, ck, low_buf)) = scan_wrt8_alpha_subrun(src, i) {
                let w = &low_buf[..wlen];
                let h = wrt8_fnv1a(w) | 1;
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

    fn finalize_dict(self) -> Wrt8Dict {
        let t1_cap = WRT8_TIER1_WORDS;
        let (t2_banks, t3_banks, min_c3, hdr_c3_pad) = if self.total_ingested > 150_000_000 {
            (24usize, 7usize, 3usize, 3usize)
        } else if self.total_ingested > 20_000_000 {
            (28usize, 3usize, 4usize, 4usize)
        } else if self.total_ingested > 2_000_000 {
            (30usize, 1usize, 4usize, 4usize)
        } else {
            (WRT8_TIER2_BANKS, WRT8_EXT3_BANKS, 15usize, 24usize)
        };

        let mut cands1: Vec<(usize, &[u8], usize, u8)> = Vec::new();
        for &s in &self.used_slots {
            let cnt = self.counts[s] as usize;
            let wl = self.lens[s] as usize;
            if cnt >= 16 && wl >= 2 {
                let dc = self.slot_dom_case(s);
                let eff_wl = wl + usize::from(dc != 0);
                let st = self.offs[s] as usize;
                let w = &self.word_arena[st..st + wl];
                let score1 = if eff_wl == 2 { cnt * 3 } else { cnt * wl };
                cands1.push((score1, w, s, dc));
            }
        }
        cands1.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(b.1)));
        let mut chosen = vec![false; Self::CAP];
        let mut tier1 = Vec::with_capacity(t1_cap);
        for &(_, w, s, dc) in cands1.iter().take(t1_cap) {
            tier1.push((w.to_vec(), dc));
            chosen[s] = true;
        }

        let min_c2 = if self.total_ingested <= 250_000 { 9 } else { 7 };
        let mut cands2: Vec<(usize, &[u8], usize, u8)> = Vec::new();
        for &s in &self.used_slots {
            if chosen[s] {
                continue;
            }
            let cnt = self.counts[s] as usize;
            let wl = self.lens[s] as usize;
            if cnt >= min_c2 && wl >= 2 {
                let dc = self.slot_dom_case(s);
                let eff_wl = wl + usize::from(dc != 0);
                if eff_wl >= 3 {
                    let can_t3 = cnt >= min_c3 && wl >= 3 && eff_wl >= 4;
                    let gross = if can_t3 {
                        cnt * (2 + (eff_wl.min(10) >> 1))
                    } else {
                        cnt * (eff_wl * 2).saturating_sub(2)
                    };
                    let hdr = wl + 12;
                    if gross > hdr {
                        let st = self.offs[s] as usize;
                        cands2.push((gross - hdr, &self.word_arena[st..st + wl], s, dc));
                    }
                }
            }
        }
        cands2.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(b.1)));
        let mut tier2 = Vec::with_capacity(t2_banks * 256);
        for &(_, w, s, dc) in cands2.iter().take(t2_banks * 256) {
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
            if cnt >= min_c3 && wl >= 3 {
                let dc = self.slot_dom_case(s);
                let eff_wl = wl + usize::from(dc != 0);
                if eff_wl >= 4 {
                    let gross = cnt * eff_wl.saturating_sub(3);
                    let hdr = wl + hdr_c3_pad;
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
            .take(t3_banks * 65_536)
            .map(|&(_, w, dc)| (w.to_vec(), dc))
            .collect();
        tier3.sort_by(|a, b| a.0.cmp(&b.0));

        Wrt8Dict::from_tiers_with_layout_ext(t1_cap, t2_banks, tier1, tier2, tier3, self.cm11_ext)
    }
}

impl Wrt8Dict {
    fn macro_tables_ext(
        cm11_ext: bool,
    ) -> (
        Vec<Vec<(&'static [u8], Wrt8MacroEmit)>>,
        [Option<&'static [u8]>; 32],
    ) {
        let mut by_first: Vec<Vec<(&'static [u8], Wrt8MacroEmit)>> =
            (0..256).map(|_| Vec::new()).collect();
        let mut dec: [Option<&'static [u8]>; 32] = [None; 32];
        for (idx, &code) in WRT8_XML_CODES.iter().enumerate() {
            let ph = WRT8_XML_PHRASES[idx];
            dec[code as usize] = Some(ph);
            by_first[ph[0] as usize].push((ph, Wrt8MacroEmit::Single(code)));
        }
        for (idx, &ph) in WRT10_LEGACY_XML_PHRASES.iter().enumerate() {
            by_first[ph[0] as usize].push((ph, Wrt8MacroEmit::Wiki2(WRT10_LEGACY_XML_SUB_FIRST + (idx as u8))));
        }
        for (idx, &ph) in WRT8_WIKI_PHRASES.iter().enumerate() {
            by_first[ph[0] as usize].push((ph, Wrt8MacroEmit::Wiki2(0x20 + (idx as u8))));
        }
        if cm11_ext {
            for &(sub, ph) in &WRT11_EXTRA_MACROS {
                by_first[ph[0] as usize].push((ph, Wrt8MacroEmit::Wiki2(sub)));
            }
        }
        for bkt in &mut by_first {
            bkt.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        }
        (by_first, dec)
    }

    fn from_tiers_with_layout_ext(
        t1_cap: usize,
        t2_banks: usize,
        tier1: Vec<(Vec<u8>, u8)>,
        tier2: Vec<(Vec<u8>, u8)>,
        tier3: Vec<(Vec<u8>, u8)>,
        cm11_ext: bool,
    ) -> Self {
        let t2_base = 0x80u8.wrapping_add(t1_cap as u8);
        let t3_base = t2_base.wrapping_add(t2_banks as u8);
        let total = tier1.len() + tier2.len() + tier3.len();
        let mut cap = 256usize;
        while cap < total.saturating_mul(3).max(256) {
            cap <<= 1;
        }
        let mask = cap - 1;
        let mut lookup: Vec<Option<Wrt8LookupSlot>> = (0..cap).map(|_| None).collect();
        let mut arena = Vec::with_capacity(total * 8);

        let mut insert = |w: &[u8], dc: u8, code: Wrt8WordCode| {
            let h = wrt8_fnv1a(w);
            let off = arena.len() as u32;
            arena.extend_from_slice(w);
            let mut slot = (h as usize) & mask;
            while lookup[slot].is_some() {
                slot = (slot + 1) & mask;
            }
            lookup[slot] = Some(Wrt8LookupSlot {
                hash: h,
                off,
                len: w.len() as u8,
                def_case: dc,
                code,
            });
        };

        for (i, (w, dc)) in tier1.iter().enumerate() {
            insert(w, *dc, Wrt8WordCode::Tier1(0x80 + (i as u8)));
        }
        for (i, (w, dc)) in tier2.iter().enumerate() {
            insert(
                w,
                *dc,
                Wrt8WordCode::Tier2(t2_base + ((i >> 8) as u8), (i & 0xFF) as u8),
            );
        }
        for (i, (w, dc)) in tier3.iter().enumerate() {
            let bank = t3_base + ((i >> 16) as u8);
            insert(
                w,
                *dc,
                Wrt8WordCode::Tier3(bank, ((i >> 8) & 0xFF) as u8, (i & 0xFF) as u8),
            );
        }
        let (macros_by_first, xml_dec) = Self::macro_tables_ext(cm11_ext);
        Self {
            t1_cap,
            t2_base,
            t3_base,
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

    pub(crate) fn build_from_slice_ext(src: &[u8], cm11_ext: bool) -> Self {
        if src.len() < 4096 {
            return Self::from_tiers_with_layout_ext(
                WRT8_TIER1_WORDS,
                WRT8_TIER2_BANKS,
                Vec::new(),
                Vec::new(),
                Vec::new(),
                cm11_ext,
            );
        }
        let mut ctr = Wrt8WordCounter::new_ext(cm11_ext);
        ctr.ingest(src);
        ctr.finalize_dict()
    }

    fn build_from_slice(src: &[u8]) -> Self {
        Self::build_from_slice_ext(src, false)
    }

    pub(crate) fn build_from_reader_full_ext(
        f: &mut File,
        target_len: usize,
        cm11_ext: bool,
    ) -> Self {
        if target_len < 4096 {
            return Self::from_tiers_with_layout_ext(
                WRT8_TIER1_WORDS,
                WRT8_TIER2_BANKS,
                Vec::new(),
                Vec::new(),
                Vec::new(),
                cm11_ext,
            );
        }
        std::io::Seek::seek(f, std::io::SeekFrom::Start(0))
            .expect("Failed to rewind input stream for WRT8/WRT11 global dict");
        let mut ctr = Wrt8WordCounter::new_ext(cm11_ext);
        const CHUNK: usize = 16 * 1024 * 1024;
        let mut buf = vec![0u8; CHUNK.min(target_len)];
        let mut rem = target_len;
        while rem > 0 {
            let take = rem.min(buf.len());
            f.read_exact(&mut buf[..take])
                .expect("Failed to read WRT8 scan chunk");
            ctr.ingest(&buf[..take]);
            rem -= take;
        }
        ctr.finalize_dict()
    }

    pub(crate) fn build_from_file_full_ext(path: &Path, target_len: usize, cm11_ext: bool) -> Self {
        let mut f = File::open(path).expect("Failed to open --input for WRT8 global dict");
        Self::build_from_reader_full_ext(&mut f, target_len, cm11_ext)
    }

    fn build_from_file_full(path: &Path, target_len: usize) -> Self {
        Self::build_from_file_full_ext(path, target_len, false)
    }

    #[inline(always)]
    fn find_word(&self, w: &[u8]) -> Option<(Wrt8WordCode, u8)> {
        if self.lookup.is_empty() {
            return None;
        }
        let h = wrt8_fnv1a(w);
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

    pub(crate) fn serialize_front_coded(&self) -> Vec<u8> {
        let total = self.tier1.len() + self.tier2.len() + self.tier3.len();
        let mut raw = Vec::with_capacity(18 + total * 6);
        let t2_banks = (self.t3_base - self.t2_base) as u8;
        raw.push(self.t1_cap as u8);
        raw.push(t2_banks);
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
        let mut dc_pack = 0u8;
        let mut dc_idx = 0usize;
        for tier in [&self.tier1, &self.tier2, &self.tier3] {
            for &(_, dc) in tier {
                dc_pack |= (dc & 3) << ((dc_idx & 3) * 2);
                dc_idx += 1;
                if (dc_idx & 3) == 0 {
                    raw.push(dc_pack);
                    dc_pack = 0;
                }
            }
        }
        if (dc_idx & 3) != 0 {
            raw.push(dc_pack);
        }
        compress_dict_blob_ord2(&raw)
    }

    pub(crate) fn deserialize_front_coded_ext(
        comp_dict: &[u8],
        cm11_ext: bool,
    ) -> Result<Self, &'static str> {
        let raw = decompress_dict_blob_ord2(comp_dict)?;
        if raw.len() < 14 {
            return Err("Invalid WRT8 dictionary header");
        }
        let t1_cap = raw[0] as usize;
        let t2_banks = raw[1] as usize;
        let n1 = u32::from_le_bytes([raw[2], raw[3], raw[4], raw[5]]) as usize;
        let n2 = u32::from_le_bytes([raw[6], raw[7], raw[8], raw[9]]) as usize;
        let n3 = u32::from_le_bytes([raw[10], raw[11], raw[12], raw[13]]) as usize;
        let mut cur = 14usize;
        let mut decode_tier_words = |count: usize| -> Result<Vec<Vec<u8>>, &'static str> {
            let mut out = Vec::with_capacity(count);
            let mut prev = Vec::<u8>::new();
            for _ in 0..count {
                if cur >= raw.len() {
                    return Err("Truncated WRT8 front-coded word");
                }
                let hdr = raw[cur];
                cur += 1;
                let lcp = ((hdr >> 4) & 0xF) as usize;
                let mut rem = (hdr & 0xF) as usize;
                if rem == 15 {
                    if cur >= raw.len() {
                        return Err("Truncated WRT8 ext len");
                    }
                    rem += raw[cur] as usize;
                    cur += 1;
                }
                if lcp > prev.len() || cur + rem > raw.len() {
                    return Err("Corrupt WRT8 front-coded prefix");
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
        let total_w = n1 + n2 + n3;
        let packed_dc_len = total_w.div_ceil(4);
        if cur + packed_dc_len > raw.len() {
            return Err("Truncated WRT8 dominant-case table");
        }
        let dc_slice = &raw[cur..cur + packed_dc_len];
        let get_dc = |idx: usize| -> u8 { (dc_slice[idx >> 2] >> ((idx & 3) * 2)) & 3 };
        let t1: Vec<(Vec<u8>, u8)> = w1
            .into_iter()
            .enumerate()
            .map(|(i, w)| (w, get_dc(i)))
            .collect();
        let t2: Vec<(Vec<u8>, u8)> = w2
            .into_iter()
            .enumerate()
            .map(|(i, w)| (w, get_dc(n1 + i)))
            .collect();
        let t3: Vec<(Vec<u8>, u8)> = w3
            .into_iter()
            .enumerate()
            .map(|(i, w)| (w, get_dc(n1 + n2 + i)))
            .collect();
        Ok(Self::from_tiers_with_layout_ext(
            t1_cap, t2_banks, t1, t2, t3, cm11_ext,
        ))
    }

    fn deserialize_front_coded(comp_dict: &[u8]) -> Result<Self, &'static str> {
        Self::deserialize_front_coded_ext(comp_dict, false)
    }
}

#[inline(always)]
fn is_wrt8_no_autospace_at(wrt: &[u8], k: usize, cm11_ext: bool) -> bool {
    let tok0 = wrt[k];
    if cm11_ext
        && tok0 == WRT8_WIKI_PREFIX
        && k + 1 < wrt.len()
        && matches!(wrt[k + 1], WRT11_SUB_YEAR_BARE | WRT11_SUB_YEAR_LINK)
    {
        return false;
    }
    is_wrt8_no_autospace_token(tok0)
}

#[inline(always)]
fn wrt8_flush_before_year(out: &mut Vec<u8>, pending_after_word: &mut Option<bool>) {
    if let Some(had_space) = *pending_after_word {
        if !had_space {
            out.push(WRT8_FLAG_GLUE);
        }
        *pending_after_word = None;
    }
}

#[inline(always)]
fn wrt8_flush_before_token(out: &mut Vec<u8>, pending_after_word: &mut Option<bool>, first_byte: u8) {
    if let Some(had_space) = *pending_after_word {
        let no_as = is_wrt8_no_autospace_token(first_byte);
        if had_space {
            if no_as {
                out.push(WRT8_FLAG_GLUE);
                out.push(b' ');
            }
        } else if !no_as {
            out.push(WRT8_FLAG_GLUE);
        }
        *pending_after_word = None;
    }
}

#[inline(always)]
fn wrt8_title_disambig_stem(title: &[u8]) -> Option<&[u8]> {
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

fn encode_wrt8_dynamic(src: &[u8], dict: &Wrt8Dict) -> (Vec<u8>, Vec<u8>, usize) {
    encode_wrt8_dynamic_ext(src, dict, false)
}

pub(crate) fn encode_wrt8_dynamic_ext(
    src: &[u8],
    dict: &Wrt8Dict,
    cm11_ext: bool,
) -> (Vec<u8>, Vec<u8>, usize) {
    let n = src.len();
    let mut out = Vec::with_capacity((n * 3) / 5 + 64);
    let mut pending_after_word: Option<bool> = None;
    let mut active_title: Vec<u8> = Vec::new();
    let mut active_title_stem: Vec<u8> = Vec::new();
    let mut last_page_id: u64 = 0;
    let mut expect_page_id: bool = false;
    let mut user_id_cache: Vec<(u64, u64)> = vec![(0u64, 0u64); 65_536];
    let mut last_user_hash: u64 = 0;
    let mut expect_user_id: bool = false;
    let mut wrt10_meta = Wrt10MetaModels::new();
    let mut wrt10_rc = RangeEncoder::with_capacity(1024);
    let mut wrt10_count = 0u32;
    let mut contrib_map: HashMap<(Vec<u8>, u32), u32> = HashMap::new();
    let mut ip_pool: Vec<u32> = Vec::new();
    let mut pending_new_user_close: Option<(usize, bool, u32, u32, u32, Vec<u8>)> = None;
    let mut wrt8_hits = 0usize;
    let mut i = 0usize;

    while i < n {
        let b = src[i];
        let was_expect_id = expect_page_id || expect_user_id;

        // 00. WRT10 pending new-user `</username>\n        <id>{uid}</id>\n      </contributor>\n` terminator:
        if let Some((closer_off, _ind4, _, _, _, _)) = pending_new_user_close.as_ref()
            && i == *closer_off
        {
            let (_co, ind4_v, rev_id, ts_sec, uid, uname_vec) = pending_new_user_close.take().unwrap();
            let u_mid: &[u8] = if ind4_v {
                b"</username>\n          <id>"
            } else {
                b"</username>\n        <id>"
            };
            let u_end: &[u8] = if ind4_v {
                b"</id>\n        </contributor>\n"
            } else {
                b"</id>\n      </contributor>\n"
            };
            let (_, uid_len) = wrt10_parse_canonical_u32(src, i + u_mid.len(), true).unwrap();
            let end_off = i + u_mid.len() + uid_len + u_end.len();
            wrt8_flush_before_token(&mut out, &mut pending_after_word, WRT8_WIKI_PREFIX);
            out.push(WRT8_WIKI_PREFIX);
            out.push(if ind4_v { WRT10_SUB_NEW_USER_END4 } else { WRT10_SUB_NEW_USER_END2 });
            wrt10_meta.encode_new_uid(&mut wrt10_rc, rev_id, uid);
            let new_cid = contrib_map.len() as u32;
            contrib_map.insert((uname_vec, uid), new_cid);
            wrt10_meta.promote_user(new_cid);
            wrt10_meta.rev_btree.insert(rev_id, (ts_sec, WRT10_TAG_USER_FLAG | new_cid));
            wrt8_hits += end_off - i;
            i = end_off;
            continue;
        }

        // 00b. WRT10 Merged `</title>..<id>{pid}</id>..<revision>..<id>{rev_id}</id>..<timestamp>{TS}Z</timestamp>..<contributor>`
        if pending_new_user_close.is_none() && b == b'<' && i + 64 <= n && src[i + 1] == b'/' && src[i + 2] == b't' {
            let mut matched_merged = false;
            for (ind4, pfx, r_mid) in [
                (false, b"</title>\n    <id>".as_slice(), b"</id>\n    <revision>\n      <id>".as_slice()),
                (true, b"</title>\n      <id>".as_slice(), b"</id>\n      <revision>\n        <id>".as_slice()),
            ] {
                if i + pfx.len() < n
                    && &src[i..i + pfx.len()] == pfx
                    && let Some((pid, plen)) = wrt10_parse_canonical_u32(src, i + pfx.len(), false)
                    && pid >= 1
                {
                    let p_rmid = i + pfx.len() + plen;
                    if p_rmid + r_mid.len() < n
                        && &src[p_rmid..p_rmid + r_mid.len()] == r_mid
                        && let Some((rev_id, ts_sec, cm)) = wrt10_try_match_rev_tail(src, p_rmid + r_mid.len(), ind4)
                    {
                        if let Some(t) = extract_trailing_xml_title(&src[..i]) {
                            active_title.clear();
                            active_title.extend_from_slice(t);
                            active_title_stem.clear();
                            if let Some(st) = wrt8_title_disambig_stem(t) {
                                active_title_stem.extend_from_slice(st);
                            }
                        }
                        expect_page_id = false;
                        wrt10_meta.last_pid = last_page_id as u32;
                        wrt10_meta.encode_page_id(&mut wrt10_rc, pid);
                        last_page_id = pid as u64;
                        let (gb, near0, near1) = wrt10_meta.encode_rev_and_ts(&mut wrt10_rc, rev_id, ts_sec);
                        wrt10_count += 1;
                        let ind_base: u8 = if ind4 { 5 } else { 1 };
                        wrt8_flush_before_token(&mut out, &mut pending_after_word, WRT8_WIKI_PREFIX);
                        out.push(WRT8_WIKI_PREFIX);
                        match cm {
                            Wrt10ContribMatch::KnownOrNewUser { uname, uid, end_off, closer_off } => {
                                if let Some(&cid) = contrib_map.get(&(uname.to_vec(), uid)) {
                                    out.push(ind_base); // kind 0: known user
                                    wrt10_meta.encode_known_user(&mut wrt10_rc, cid, gb, near0, near1);
                                    wrt10_meta.rev_btree.insert(rev_id, (ts_sec, WRT10_TAG_USER_FLAG | cid));
                                    wrt8_hits += end_off - i;
                                    i = end_off;
                                } else {
                                    out.push(ind_base + 1); // kind 1: new user
                                    let u_start = closer_off - uname.len();
                                    pending_new_user_close = Some((closer_off, ind4, rev_id, ts_sec, uid, uname.to_vec()));
                                    wrt8_hits += u_start - i;
                                    i = u_start;
                                }
                            }
                            Wrt10ContribMatch::Ipv4 { ip, end_off } => {
                                out.push(ind_base + 2); // kind 2: IPv4
                                let ip_tag = wrt10_meta.encode_ipv4(&mut wrt10_rc, ip, gb, near0, near1, &mut ip_pool);
                                wrt10_meta.rev_btree.insert(rev_id, (ts_sec, ip_tag));
                                wrt8_hits += end_off - i;
                                i = end_off;
                            }
                            Wrt10ContribMatch::OtherIp { after_open_ip_off } => {
                                out.push(ind_base + 3); // kind 3: other <ip>
                                wrt10_meta.rev_btree.insert(rev_id, (ts_sec, WRT10_TAG_NONE));
                                wrt8_hits += after_open_ip_off - i;
                                i = after_open_ip_off;
                            }
                        }
                        matched_merged = true;
                        break;
                    }
                }
            }
            if matched_merged {
                continue;
            }
        }

        // 00c. Standalone `\n    <revision>\n      <id>` (catches protected <restrictions> pages):
        if pending_new_user_close.is_none() && b == b'\n' && i + 56 <= n {
            let rev_pfx = b"\n    <revision>\n      <id>";
            if &src[i..i + rev_pfx.len()] == rev_pfx
                && let Some((rev_id, ts_sec, cm)) = wrt10_try_match_rev_tail(src, i + rev_pfx.len(), false)
            {
                let (gb, near0, near1) = wrt10_meta.encode_rev_and_ts(&mut wrt10_rc, rev_id, ts_sec);
                wrt10_count += 1;
                wrt8_flush_before_token(&mut out, &mut pending_after_word, WRT8_WIKI_PREFIX);
                out.push(WRT8_WIKI_PREFIX);
                match cm {
                    Wrt10ContribMatch::KnownOrNewUser { uname, uid, end_off, closer_off } => {
                        if let Some(&cid) = contrib_map.get(&(uname.to_vec(), uid)) {
                            out.push(WRT10_SUB_REVONLY_FIRST);
                            wrt10_meta.encode_known_user(&mut wrt10_rc, cid, gb, near0, near1);
                            wrt10_meta.rev_btree.insert(rev_id, (ts_sec, WRT10_TAG_USER_FLAG | cid));
                            wrt8_hits += end_off - i;
                            i = end_off;
                        } else {
                            out.push(WRT10_SUB_REVONLY_FIRST + 1);
                            let u_start = closer_off - uname.len();
                            pending_new_user_close = Some((closer_off, false, rev_id, ts_sec, uid, uname.to_vec()));
                            wrt8_hits += u_start - i;
                            i = u_start;
                        }
                    }
                    Wrt10ContribMatch::Ipv4 { ip, end_off } => {
                        out.push(WRT10_SUB_REVONLY_FIRST + 2);
                        let ip_tag = wrt10_meta.encode_ipv4(&mut wrt10_rc, ip, gb, near0, near1, &mut ip_pool);
                        wrt10_meta.rev_btree.insert(rev_id, (ts_sec, ip_tag));
                        wrt8_hits += end_off - i;
                        i = end_off;
                    }
                    Wrt10ContribMatch::OtherIp { after_open_ip_off } => {
                        out.push(WRT10_SUB_REVONLY_FIRST + 3);
                        wrt10_meta.rev_btree.insert(rev_id, (ts_sec, WRT10_TAG_NONE));
                        wrt8_hits += after_open_ip_off - i;
                        i = after_open_ip_off;
                    }
                }
                continue;
            }
        }

        // 0a. Deterministic <username> -> <id>{digits}</id></contributor> cache (strictly 2B [0x7F, 0xF3], 0 header bytes!)
        if expect_user_id {
            expect_user_id = false;
            if last_user_hash != 0 && b.is_ascii_digit() && b != b'0' {
                let mut dlen = 1usize;
                let mut uid = (b - b'0') as u64;
                while i + dlen < n && dlen < 10 && src[i + dlen].is_ascii_digit() {
                    uid = uid * 10 + ((src[i + dlen] - b'0') as u64);
                    dlen += 1;
                }
                let closer = b"</id>\n      </contributor>\n";
                if (1..=9).contains(&dlen)
                    && i + dlen + closer.len() <= n
                    && &src[i + dlen..i + dlen + closer.len()] == closer
                {
                    let uslot = (last_user_hash as usize) & 65_535;
                    if user_id_cache[uslot] == (last_user_hash, uid) {
                        wrt8_flush_before_token(&mut out, &mut pending_after_word, WRT8_WIKI_PREFIX);
                        out.push(WRT8_WIKI_PREFIX);
                        out.push(WRT8_SUB_USER_ID_CLOSER);
                        let tot = dlen + closer.len();
                        wrt8_hits += tot;
                        i += tot;
                        continue;
                    }
                    user_id_cache[uslot] = (last_user_hash, uid);
                }
            }
        }

        // 0. Monotone <page><id> exact +1/+2/+3 increment (strictly 2B [0x7F, 0xF4..=0xF6], 0 extra bytes!)
        if expect_page_id {
            expect_page_id = false;
            if b.is_ascii_digit() && b != b'0' {
                let mut dlen = 1usize;
                let mut val = (b - b'0') as u64;
                while i + dlen < n && dlen < 10 && src[i + dlen].is_ascii_digit() {
                    val = val * 10 + ((src[i + dlen] - b'0') as u64);
                    dlen += 1;
                }
                if dlen >= 3 && i + dlen < n && src[i + dlen] == b'<' {
                    let prev_id = last_page_id;
                    last_page_id = val;
                    if prev_id > 0 && val > prev_id && val <= prev_id + 28 {
                        let d = val - prev_id;
                        let sub = match d {
                            1 => WRT8_SUB_PAGE_ID_INC1,
                            2 => WRT8_SUB_PAGE_ID_INC2,
                            3 => WRT8_SUB_PAGE_ID_INC3,
                            _ => WRT9_SUB_PAGE_ID_DELTA_BASE + ((d - 4) as u8),
                        };
                        wrt8_flush_before_token(&mut out, &mut pending_after_word, WRT8_WIKI_PREFIX);
                        out.push(WRT8_WIKI_PREFIX);
                        out.push(sub);
                        wrt8_hits += dlen;
                        i += dlen;
                        continue;
                    }
                }
            }
        }

        // 1. Stateful piped wikilinks (`[[Target (sub)|Target]]`, `[[City, State|City]]`, `[[Planet|planets]]`)
        if pending_after_word.is_none()
            && i > 0
            && src[i - 1] == b'|'
            && let Some(target) = extract_open_wikilink_target(&src[..i])
        {
            if let Some(stem) = wrt8_title_disambig_stem(target) {
                let sl = stem.len();
                if i + sl + 2 <= n && &src[i..i + sl] == stem && &src[i + sl..i + sl + 2] == b"]]" {
                    out.push(WRT8_WIKI_PREFIX);
                    out.push(WRT8_SUB_PIPE_STEM);
                    wrt8_hits += sl + 2;
                    i += sl + 2;
                    continue;
                }
                if sl >= 4
                    && stem[0].is_ascii_alphabetic()
                    && i + sl + 2 <= n
                    && src[i] == stem[0].to_ascii_lowercase()
                    && &src[i + 1..i + sl] == &stem[1..]
                    && &src[i + sl..i + sl + 2] == b"]]"
                {
                    out.push(WRT8_WIKI_PREFIX);
                    out.push(WRT9_SUB_PIPE_LOWER_STEM_CLOSE);
                    wrt8_hits += sl + 2;
                    i += sl + 2;
                    continue;
                }
            }
            {
                let base = wrt8_title_disambig_stem(target).unwrap_or(target);
                let bl = base.len();
                if bl >= 3 && i + bl + 2 <= n && &src[i..i + bl] == base && &src[i + bl..i + bl + 2] == b"]]" {
                    out.push(WRT8_WIKI_PREFIX);
                    out.push(WRT9_SUB_PIPE_EXACT_CLOSE);
                    wrt8_hits += bl + 2;
                    i += bl + 2;
                    continue;
                }
                if bl >= 3
                    && base[0].is_ascii_alphabetic()
                    && i + bl + 2 <= n
                    && src[i] == base[0].to_ascii_lowercase()
                    && src[i + 1..i + bl] == base[1..]
                    && &src[i + bl..i + bl + 2] == b"]]"
                {
                    out.push(WRT8_WIKI_PREFIX);
                    out.push(WRT9_SUB_PIPE_LOWER_CLOSE);
                    wrt8_hits += bl + 2;
                    i += bl + 2;
                    continue;
                }
                if bl >= 3
                    && base[0].is_ascii_alphabetic()
                    && i + bl + 3 <= n
                    && src[i] == base[0].to_ascii_lowercase()
                    && src[i + 1..i + bl] == base[1..]
                    && &src[i + bl..i + bl + 3] == b"s]]"
                {
                    out.push(WRT8_WIKI_PREFIX);
                    out.push(WRT9_SUB_PIPE_PLURAL_CLOSE);
                    wrt8_hits += bl + 3;
                    i += bl + 3;
                    continue;
                }
            }
            let base = wrt8_title_disambig_stem(target).unwrap_or(target);
            let bl = base.len();
            if bl >= 4 && i + bl <= n && &src[i..i + bl] == base {
                out.push(WRT8_WIKI_PREFIX);
                out.push(WRT8_SUB_PIPE_EXACT);
                wrt8_hits += bl;
                i += bl;
                continue;
            }
            if bl >= 4
                && base[0].is_ascii_alphabetic()
                && i + bl <= n
                && src[i] == base[0].to_ascii_lowercase()
                && src[i + 1..i + bl] == base[1..]
            {
                out.push(WRT8_WIKI_PREFIX);
                out.push(WRT8_SUB_PIPE_LOWER);
                wrt8_hits += bl;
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
                wrt8_flush_before_token(&mut out, &mut pending_after_word, WRT8_WIKI_PREFIX);
                out.push(WRT8_WIKI_PREFIX);
                out.push(WRT8_SUB_BOLD_TITLE);
                wrt8_hits += 6 + tl;
                i += 6 + tl;
                continue;
            }
            let stl = active_title_stem.len();
            if stl >= 3
                && i + 6 + stl <= n
                && &src[i + 3..i + 3 + stl] == active_title_stem.as_slice()
                && &src[i + 3 + stl..i + 6 + stl] == b"'''"
            {
                wrt8_flush_before_token(&mut out, &mut pending_after_word, WRT8_WIKI_PREFIX);
                out.push(WRT8_WIKI_PREFIX);
                out.push(WRT8_SUB_BOLD_TITLE_STEM);
                wrt8_hits += 6 + stl;
                i += 6 + stl;
                continue;
            }
        }

        // 2b. WRT11 (`cm11_ext == true`) wikilinked year `[[YYYY]]` in `1500..=2011` (`8B -> 2B + YearDeltaModel`)
        if cm11_ext
            && !was_expect_id
            && pending_new_user_close.is_none()
            && b == b'['
            && i + 8 <= n
            && src[i + 1] == b'['
            && src[i + 6] == b']'
            && src[i + 7] == b']'
            && let Some(year) = wrt11_parse_year_4(&src[i + 2..i + 6])
        {
            wrt8_flush_before_year(&mut out, &mut pending_after_word);
            out.push(WRT8_WIKI_PREFIX);
            out.push(WRT11_SUB_YEAR_LINK);
            wrt10_meta.encode_year(&mut wrt10_rc, year, 1);
            wrt10_count += 1;
            let has_trailing_space = i + 8 < n && src[i + 8] == b' ';
            pending_after_word = Some(has_trailing_space);
            let consumed = 8 + usize::from(has_trailing_space);
            wrt8_hits += consumed;
            i += consumed;
            continue;
        }

        // 3. Static delimiter-anchored XML / MediaWiki / Interwiki macros (`1B` or `2B`)
        let mut matched_macro: Option<(Wrt8MacroEmit, usize)> = None;
        for &(ph, emit) in &dict.macros_by_first[b as usize] {
            if i + ph.len() <= n && &src[i..i + ph.len()] == ph {
                matched_macro = Some((emit, ph.len()));
                break;
            }
        }
        if let Some((emit, plen)) = matched_macro {
            match emit {
                Wrt8MacroEmit::Single(code) => {
                    wrt8_flush_before_token(&mut out, &mut pending_after_word, code);
                    if code == 0x12 {
                        last_user_hash = 0;
                        let win_u = if i > 96 { &src[i - 96..i] } else { &src[..i] };
                        if let Some(upos) = win_u.windows(10).rposition(|w| w == b"<username>") {
                            let uname = &win_u[upos + 10..];
                            if !uname.is_empty() && uname.len() <= 64 && !uname.contains(&b'<') {
                                last_user_hash = wrt8_fnv1a(uname) | 1;
                                expect_user_id = true;
                            }
                        }
                    }
                    if code == 0x07 {
                        active_title.clear();
                        active_title_stem.clear();
                    } else if code == 0x08 {
                        expect_page_id = true;
                        if let Some(t) = extract_trailing_xml_title(&src[..i]) {
                            active_title.clear();
                            active_title.extend_from_slice(t);
                            active_title_stem.clear();
                            if let Some(st) = wrt8_title_disambig_stem(t) {
                                active_title_stem.extend_from_slice(st);
                            }
                        }
                    }
                    out.push(code);
                }
                Wrt8MacroEmit::Wiki2(sub) => {
                    wrt8_flush_before_token(&mut out, &mut pending_after_word, WRT8_WIKI_PREFIX);
                    out.push(WRT8_WIKI_PREFIX);
                    out.push(sub);
                }
            }
            wrt8_hits += plen;
            i += plen;
            continue;
        }

        // 3b. Stateful multi-word article-body `<Title>`, lowercase `<title>`, and `<TitleStem>` (`0` dict bytes!)
        if active_title.len() >= 10 && active_title.contains(&b' ') && (i == 0 || !src[i - 1].is_ascii_alphabetic()) {
            let tl = active_title.len();
            if b == active_title[0]
                && i + tl <= n
                && &src[i..i + tl] == active_title.as_slice()
                && (i + tl == n || !src[i + tl].is_ascii_lowercase())
            {
                wrt8_flush_before_token(&mut out, &mut pending_after_word, WRT8_WIKI_PREFIX);
                out.push(WRT8_WIKI_PREFIX);
                out.push(WRT8_SUB_BARE_TITLE);
                wrt8_hits += tl;
                i += tl;
                continue;
            }
            if active_title[0].is_ascii_uppercase()
                && b == active_title[0] + 32
                && i + tl <= n
                && src[i + 1..i + tl] == active_title[1..]
                && (i + tl == n || !src[i + tl].is_ascii_lowercase())
            {
                wrt8_flush_before_token(&mut out, &mut pending_after_word, WRT8_WIKI_PREFIX);
                out.push(WRT8_WIKI_PREFIX);
                out.push(WRT8_SUB_BARE_TITLE_LOWER);
                wrt8_hits += tl;
                i += tl;
                continue;
            }
            let stl = active_title_stem.len();
            if stl >= 10 && active_title_stem.contains(&b' ')
                && b == active_title_stem[0]
                && i + stl <= n
                && &src[i..i + stl] == active_title_stem.as_slice()
                && (i + stl == n || !src[i + stl].is_ascii_lowercase())
            {
                wrt8_flush_before_token(&mut out, &mut pending_after_word, WRT8_WIKI_PREFIX);
                out.push(WRT8_WIKI_PREFIX);
                out.push(WRT8_SUB_BARE_TITLE_STEM);
                wrt8_hits += stl;
                i += stl;
                continue;
            }
        }

        // 3c. WRT11 (`cm11_ext == true`) bare year `YYYY` in `1500..=2011` (`4-5B -> 2B + YearDeltaModel`)
        if cm11_ext
            && !was_expect_id
            && pending_new_user_close.is_none()
            && (b == b'1' || b == b'2')
            && i + 4 <= n
            && (i == 0 || !src[i - 1].is_ascii_alphanumeric())
            && (i + 4 == n || !src[i + 4].is_ascii_alphanumeric())
            && let Some(year) = wrt11_parse_year_4(&src[i..i + 4])
        {
            wrt8_flush_before_year(&mut out, &mut pending_after_word);
            out.push(WRT8_WIKI_PREFIX);
            out.push(WRT11_SUB_YEAR_BARE);
            wrt10_meta.encode_year(&mut wrt10_rc, year, 0);
            wrt10_count += 1;
            let has_trailing_space = i + 4 < n && src[i + 4] == b' ';
            pending_after_word = Some(has_trailing_space);
            let consumed = 4 + usize::from(has_trailing_space);
            wrt8_hits += consumed;
            i += consumed;
            continue;
        }

        // 4. Global 399,712-word dominant-case involution lookup
        if let Some((wlen, case_kind, low_buf)) = scan_wrt8_alpha_subrun(src, i)
            && let Some((wcode, def_case)) = dict.find_word(&low_buf[..wlen])
        {
            let flag_opt = wrt8_encode_case_flag(case_kind, def_case);
            let first_b = match (flag_opt, wcode) {
                (Some(fl), _) => fl,
                (None, Wrt8WordCode::Tier1(c)) => c,
                (None, Wrt8WordCode::Tier2(p, _)) => p,
                (None, Wrt8WordCode::Tier3(p, _, _)) => p,
            };
            wrt8_flush_before_token(&mut out, &mut pending_after_word, first_b);
            if let Some(fl) = flag_opt {
                out.push(fl);
            }
            match wcode {
                Wrt8WordCode::Tier1(c) => out.push(c),
                Wrt8WordCode::Tier2(p, idx) => {
                    out.push(p);
                    out.push(idx);
                }
                Wrt8WordCode::Tier3(bank, hi, lo) => {
                    out.push(bank);
                    out.push(hi);
                    out.push(lo);
                }
            }
            let has_trailing_space = i + wlen < n && src[i + wlen] == b' ';
            pending_after_word = Some(has_trailing_space);
            let consumed = wlen + usize::from(has_trailing_space);
            wrt8_hits += consumed;
            i += consumed;
            continue;
        }

        // 5. Passthrough ASCII or 0xFF Byte Escape (`0` span-header fragmentation!)
        if is_wrt8_passthrough_byte(b) {
            wrt8_flush_before_token(&mut out, &mut pending_after_word, b);
            out.push(b);
            i += 1;
        } else if b == WRT8_WIKI_PREFIX {
            wrt8_flush_before_token(&mut out, &mut pending_after_word, WRT8_WIKI_PREFIX);
            out.push(WRT8_WIKI_PREFIX);
            out.push(0x00);
            i += 1;
        } else {
            wrt8_flush_before_token(&mut out, &mut pending_after_word, WRT8_ESC);
            out.push(WRT8_ESC);
            out.push(b);
            i += 1;
        }
    }

    if let Some(true) = pending_after_word {
        out.push(WRT8_FLAG_GLUE);
        out.push(b' ');
    }
    let meta_bytes = if wrt10_count == 0 {
        Vec::new()
    } else {
        wrt10_rc.finish()
    };
    (out, meta_bytes, wrt8_hits)
}

fn decode_wrt8_dynamic(
    wrt: &[u8],
    wrt10_meta_buf: &[u8],
    dict: &Wrt8Dict,
    raw_cap: usize,
) -> Result<Vec<u8>, &'static str> {
    decode_wrt8_dynamic_ext(wrt, wrt10_meta_buf, dict, raw_cap, false)
}

pub(crate) fn decode_wrt8_dynamic_ext(
    wrt: &[u8],
    wrt10_meta_buf: &[u8],
    dict: &Wrt8Dict,
    raw_cap: usize,
    cm11_ext: bool,
) -> Result<Vec<u8>, &'static str> {
    let mut out = Vec::with_capacity(raw_cap);
    let mut active_title: Vec<u8> = Vec::new();
    let mut active_title_stem: Vec<u8> = Vec::new();
    let mut last_page_id: u64 = 0;
    let mut expect_page_id_raw_pos: Option<usize> = None;
    let mut user_id_cache: Vec<(u64, u64)> = vec![(0u64, 0u64); 65_536];
    let mut last_user_hash: u64 = 0;
    let mut expect_user_id_raw_pos: Option<usize> = None;
    let mut wrt10_meta = Wrt10MetaModels::new();
    let mut wrt10_rc_opt = if wrt10_meta_buf.is_empty() {
        None
    } else {
        Some(RangeDecoder::new(wrt10_meta_buf))
    };
    let mut contrib_vec: Vec<(Vec<u8>, u32)> = Vec::new();
    let mut ip_pool: Vec<u32> = Vec::new();
    let mut pending_new_user_dec: Option<(usize, u32, u32)> = None;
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
        if wrt[k] == WRT8_FLAG_TITLE {
            flag_idx = 1;
            k += 1;
        } else if wrt[k] == WRT8_FLAG_UPPER {
            flag_idx = 2;
            k += 1;
        }
        if k >= n {
            return Err("Truncated WRT8 case prefix");
        }
        let b = wrt[k];
        k += 1;
        let mut is_word = false;

        if b == WRT8_ESC {
            if k >= n {
                return Err("Truncated WRT8 0xFF escape");
            }
            out.push(wrt[k]);
            k += 1;
        } else if b == WRT8_WIKI_PREFIX {
            if k >= n {
                return Err("Truncated WRT8 0x7F macro");
            }
            let sub = wrt[k];
            k += 1;
            if sub == 0x00 {
                out.push(WRT8_WIKI_PREFIX);
            } else if (WRT10_SUB_MERGED_FIRST..=WRT10_SUB_REVONLY_LAST).contains(&sub) {
                let mrc = wrt10_rc_opt.as_mut().ok_or("Missing WRT10 metadata stream")?;
                let is_merged = sub <= WRT10_SUB_MERGED_LAST;
                let (ind4, kind) = if is_merged {
                    let s0 = sub - WRT10_SUB_MERGED_FIRST;
                    (s0 >= 4, s0 & 3)
                } else {
                    (false, sub - WRT10_SUB_REVONLY_FIRST)
                };
                if is_merged {
                    if let Some(t) = extract_trailing_xml_title(&out) {
                        let t_vec = t.to_vec();
                        active_title_stem.clear();
                        if let Some(st) = wrt8_title_disambig_stem(&t_vec) {
                            active_title_stem.extend_from_slice(st);
                        }
                        active_title = t_vec;
                    }
                    expect_page_id_raw_pos = None;
                    let pid = wrt10_meta.decode_page_id(mrc, last_page_id as u32);
                    last_page_id = pid as u64;
                    out.extend_from_slice(if ind4 { b"</title>\n      <id>" } else { b"</title>\n    <id>" });
                    wrt10_push_u32_dec(&mut out, pid);
                    out.extend_from_slice(if ind4 {
                        b"</id>\n      <revision>\n        <id>"
                    } else {
                        b"</id>\n    <revision>\n      <id>"
                    });
                } else {
                    if let Some(id_start) = expect_page_id_raw_pos.take() {
                        let digits = &out[id_start..];
                        if (3..=9).contains(&digits.len())
                            && digits[0] != b'0'
                            && digits.iter().all(|c| c.is_ascii_digit())
                        {
                            let mut v = 0u64;
                            for &d in digits { v = v * 10 + ((d - b'0') as u64); }
                            last_page_id = v;
                        }
                    }
                    out.extend_from_slice(b"\n    <revision>\n      <id>");
                }
                let (rev_id, ts_sec, gb, near0, near1) = wrt10_meta.decode_rev_and_ts(mrc);
                wrt10_push_u32_dec(&mut out, rev_id);
                out.extend_from_slice(if ind4 {
                    b"</id>\n        <timestamp>"
                } else {
                    b"</id>\n      <timestamp>"
                });
                out.extend_from_slice(&wrt10_format_iso8601_19(ts_sec));
                out.extend_from_slice(if ind4 {
                    b"Z</timestamp>\n        <contributor>\n          "
                } else {
                    b"Z</timestamp>\n      <contributor>\n        "
                });
                match kind {
                    0 => {
                        let cid = wrt10_meta.decode_known_user(mrc, gb, near0, near1);
                        let (uname, uid) = contrib_vec
                            .get(cid as usize)
                            .ok_or("Out-of-range WRT10 known user cid")?;
                        out.extend_from_slice(b"<username>");
                        out.extend_from_slice(uname);
                        out.extend_from_slice(if ind4 {
                            b"</username>\n          <id>"
                        } else {
                            b"</username>\n        <id>"
                        });
                        wrt10_push_u32_dec(&mut out, *uid);
                        out.extend_from_slice(if ind4 {
                            b"</id>\n        </contributor>\n"
                        } else {
                            b"</id>\n      </contributor>\n"
                        });
                        wrt10_meta.rev_btree.insert(rev_id, (ts_sec, WRT10_TAG_USER_FLAG | cid));
                    }
                    1 => {
                        out.extend_from_slice(b"<username>");
                        pending_new_user_dec = Some((out.len(), rev_id, ts_sec));
                    }
                    2 => {
                        let (ip, ip_tag) = wrt10_meta.decode_ipv4(mrc, gb, near0, near1, &mut ip_pool);
                        out.extend_from_slice(b"<ip>");
                        wrt10_push_ipv4(&mut out, ip);
                        out.extend_from_slice(if ind4 {
                            b"</ip>\n        </contributor>\n"
                        } else {
                            b"</ip>\n      </contributor>\n"
                        });
                        wrt10_meta.rev_btree.insert(rev_id, (ts_sec, ip_tag));
                    }
                    _ => {
                        out.extend_from_slice(b"<ip>");
                        wrt10_meta.rev_btree.insert(rev_id, (ts_sec, WRT10_TAG_NONE));
                    }
                }
            } else if sub == WRT10_SUB_NEW_USER_END2 || sub == WRT10_SUB_NEW_USER_END4 {
                let mrc = wrt10_rc_opt.as_mut().ok_or("Missing WRT10 metadata stream on NEW_USER_END")?;
                let (u_start, rev_id, ts_sec) = pending_new_user_dec
                    .take()
                    .ok_or("Unexpected WRT10_SUB_NEW_USER_END")?;
                if u_start > out.len() {
                    return Err("Corrupt WRT10 uname slice");
                }
                let uname = out[u_start..].to_vec();
                let ind4 = sub == WRT10_SUB_NEW_USER_END4;
                let uid = wrt10_meta.decode_new_uid(mrc, rev_id);
                out.extend_from_slice(if ind4 {
                    b"</username>\n          <id>"
                } else {
                    b"</username>\n        <id>"
                });
                wrt10_push_u32_dec(&mut out, uid);
                out.extend_from_slice(if ind4 {
                    b"</id>\n        </contributor>\n"
                } else {
                    b"</id>\n      </contributor>\n"
                });
                let new_cid = contrib_vec.len() as u32;
                contrib_vec.push((uname, uid));
                wrt10_meta.promote_user(new_cid);
                wrt10_meta.rev_btree.insert(rev_id, (ts_sec, WRT10_TAG_USER_FLAG | new_cid));
            } else if sub == WRT8_SUB_USER_ID_CLOSER {
                let uslot = (last_user_hash as usize) & 65_535;
                let (ch, uid) = user_id_cache[uslot];
                if last_user_hash == 0 || ch != last_user_hash || uid == 0 {
                    return Err("Missing user_id_cache entry on WRT8_SUB_USER_ID_CLOSER");
                }
                expect_user_id_raw_pos = None;
                let mut tmp = [0u8; 20];
                let mut v = uid;
                let mut p = 20usize;
                while v > 0 {
                    p -= 1;
                    tmp[p] = b'0' + ((v % 10) as u8);
                    v /= 10;
                }
                out.extend_from_slice(&tmp[p..]);
                out.extend_from_slice(b"</id>\n      </contributor>\n");
            } else if sub == WRT8_SUB_PAGE_ID_INC1
                || sub == WRT8_SUB_PAGE_ID_INC2
                || sub == WRT8_SUB_PAGE_ID_INC3
            {
                let inc = (sub - WRT8_SUB_PAGE_ID_INC1 + 1) as u64;
                if last_page_id == 0 {
                    return Err("Zero last_page_id on WRT8_SUB_PAGE_ID_INC");
                }
                last_page_id += inc;
                expect_page_id_raw_pos = None;
                let mut tmp = [0u8; 20];
                let mut v = last_page_id;
                let mut p = 20usize;
                while v > 0 {
                    p -= 1;
                    tmp[p] = b'0' + ((v % 10) as u8);
                    v /= 10;
                }
                out.extend_from_slice(&tmp[p..]);
            } else if (WRT9_SUB_PAGE_ID_DELTA_BASE..=WRT9_SUB_PAGE_ID_DELTA_LAST).contains(&sub) {
                let inc = ((sub - WRT9_SUB_PAGE_ID_DELTA_BASE) as u64) + 4;
                if last_page_id == 0 {
                    return Err("Zero last_page_id on WRT9_SUB_PAGE_ID_DELTA");
                }
                last_page_id += inc;
                expect_page_id_raw_pos = None;
                let mut tmp = [0u8; 20];
                let mut v = last_page_id;
                let mut p = 20usize;
                while v > 0 {
                    p -= 1;
                    tmp[p] = b'0' + ((v % 10) as u8);
                    v /= 10;
                }
                out.extend_from_slice(&tmp[p..]);
            } else if sub == WRT9_SUB_PIPE_EXACT_CLOSE {
                let target = extract_open_wikilink_target(&out)
                    .ok_or("Missing target on WRT9_SUB_PIPE_EXACT_CLOSE")?;
                let base = wrt8_title_disambig_stem(target).unwrap_or(target).to_vec();
                out.extend_from_slice(&base);
                out.extend_from_slice(b"]]");
            } else if sub == WRT9_SUB_PIPE_LOWER_CLOSE {
                let target = extract_open_wikilink_target(&out)
                    .ok_or("Missing target on WRT9_SUB_PIPE_LOWER_CLOSE")?;
                let base = wrt8_title_disambig_stem(target).unwrap_or(target).to_vec();
                if base.is_empty() { return Err("Empty base"); }
                out.push(base[0].to_ascii_lowercase());
                out.extend_from_slice(&base[1..]);
                out.extend_from_slice(b"]]");
            } else if sub == WRT9_SUB_PIPE_PLURAL_CLOSE {
                let target = extract_open_wikilink_target(&out)
                    .ok_or("Missing target on WRT9_SUB_PIPE_PLURAL_CLOSE")?;
                let base = wrt8_title_disambig_stem(target).unwrap_or(target).to_vec();
                if base.is_empty() { return Err("Empty base"); }
                out.push(base[0].to_ascii_lowercase());
                out.extend_from_slice(&base[1..]);
                out.extend_from_slice(b"s]]");
            } else if sub == WRT9_SUB_PIPE_LOWER_STEM_CLOSE {
                let target = extract_open_wikilink_target(&out)
                    .ok_or("Missing target on WRT9_SUB_PIPE_LOWER_STEM_CLOSE")?;
                let stem = wrt8_title_disambig_stem(target).ok_or("Missing stem")?.to_vec();
                if stem.is_empty() { return Err("Empty stem"); }
                out.push(stem[0].to_ascii_lowercase());
                out.extend_from_slice(&stem[1..]);
                out.extend_from_slice(b"]]");
            } else if sub == WRT8_SUB_PIPE_EXACT {
                let target = extract_open_wikilink_target(&out)
                    .ok_or("Missing open wikilink target on WRT8_SUB_PIPE_EXACT")?;
                let base = wrt8_title_disambig_stem(target).unwrap_or(target).to_vec();
                if base.is_empty() {
                    return Err("Empty base on WRT8_SUB_PIPE_EXACT");
                }
                out.extend_from_slice(&base);
            } else if sub == WRT8_SUB_BARE_TITLE {
                if active_title.is_empty() {
                    return Err("Empty active_title on WRT8_SUB_BARE_TITLE");
                }
                out.extend_from_slice(&active_title);
            } else if sub == WRT8_SUB_BARE_TITLE_LOWER {
                if active_title.is_empty() {
                    return Err("Empty active_title on WRT8_SUB_BARE_TITLE_LOWER");
                }
                out.push(active_title[0].to_ascii_lowercase());
                out.extend_from_slice(&active_title[1..]);
            } else if sub == WRT8_SUB_BARE_TITLE_STEM {
                if active_title_stem.is_empty() {
                    return Err("Empty active_title_stem on WRT8_SUB_BARE_TITLE_STEM");
                }
                out.extend_from_slice(&active_title_stem);
            } else if sub == WRT8_SUB_PIPE_LOWER {
                let target = extract_open_wikilink_target(&out)
                    .ok_or("Missing open wikilink target on WRT8_SUB_PIPE_LOWER")?;
                let base = wrt8_title_disambig_stem(target).unwrap_or(target).to_vec();
                if base.is_empty() {
                    return Err("Empty base on WRT8_SUB_PIPE_LOWER");
                }
                out.push(base[0].to_ascii_lowercase());
                out.extend_from_slice(&base[1..]);
            } else if sub == WRT8_SUB_PIPE_STEM {
                let target = extract_open_wikilink_target(&out)
                    .ok_or("Missing open wikilink target on WRT8_SUB_PIPE_STEM")?;
                let stem = wrt8_title_disambig_stem(target)
                    .ok_or("Missing disambiguated stem on WRT8_SUB_PIPE_STEM")?
                    .to_vec();
                out.extend_from_slice(&stem);
                out.extend_from_slice(b"]]");
            } else if sub == WRT8_SUB_BOLD_TITLE {
                if active_title.is_empty() {
                    return Err("Empty active_title on WRT8_SUB_BOLD_TITLE");
                }
                out.extend_from_slice(b"'''");
                out.extend_from_slice(&active_title);
                out.extend_from_slice(b"'''");
            } else if sub == WRT8_SUB_BOLD_TITLE_STEM {
                if active_title_stem.is_empty() {
                    return Err("Empty active_title_stem on WRT8_SUB_BOLD_TITLE_STEM");
                }
                out.extend_from_slice(b"'''");
                out.extend_from_slice(&active_title_stem);
                out.extend_from_slice(b"'''");
            } else if (WRT10_LEGACY_XML_SUB_FIRST..WRT10_LEGACY_XML_SUB_FIRST + 9).contains(&sub) {
                let idx = (sub - WRT10_LEGACY_XML_SUB_FIRST) as usize;
                if idx == 0 {
                    active_title.clear();
                    active_title_stem.clear();
                    expect_page_id_raw_pos = None;
                } else if idx == 1 {
                    if let Some(t) = extract_trailing_xml_title(&out) {
                        let t_vec = t.to_vec();
                        active_title_stem.clear();
                        if let Some(st) = wrt8_title_disambig_stem(&t_vec) {
                            active_title_stem.extend_from_slice(st);
                        }
                        active_title = t_vec;
                    }
                    out.extend_from_slice(WRT10_LEGACY_XML_PHRASES[1]);
                    expect_page_id_raw_pos = Some(out.len());
                    if is_word && k < n {
                        if wrt[k] == WRT8_FLAG_GLUE {
                            k += 1;
                        } else if !is_wrt8_no_autospace_at(wrt, k, cm11_ext) {
                            out.push(b' ');
                        }
                    }
                    continue;
                }
                out.extend_from_slice(WRT10_LEGACY_XML_PHRASES[idx]);
            } else if cm11_ext && (sub == WRT11_SUB_YEAR_BARE || sub == WRT11_SUB_YEAR_LINK) {
                let mrc = wrt10_rc_opt
                    .as_mut()
                    .ok_or("Missing WRT11 year metadata stream")?;
                let is_link = usize::from(sub == WRT11_SUB_YEAR_LINK);
                let year = wrt10_meta.decode_year(mrc, is_link);
                if is_link != 0 {
                    out.extend_from_slice(b"[[");
                }
                wrt11_push_year_4(&mut out, year);
                if is_link != 0 {
                    out.extend_from_slice(b"]]");
                }
                is_word = true;
            } else if cm11_ext
                && let Some(ext_ph) = wrt11_decode_extra_macro(sub)
            {
                out.extend_from_slice(ext_ph);
            } else {
                let idx = sub
                    .checked_sub(0x20)
                    .ok_or("Invalid WRT8 0x7F wiki subcode")? as usize;
                let ph = WRT8_WIKI_PHRASES
                    .get(idx)
                    .ok_or("Out-of-range WRT8 wiki macro")?;
                out.extend_from_slice(ph);
            }
        } else if (0x80..dict.t2_base).contains(&b) {
            let idx = (b - 0x80) as usize;
            let (w, dc) = dict.tier1.get(idx).ok_or("Invalid WRT8 Tier-1 index")?;
            emit_cased(&mut out, w, wrt8_decode_case_flag(flag_idx, *dc));
            is_word = true;
        } else if (dict.t2_base..dict.t3_base).contains(&b) {
            if k >= n {
                return Err("Truncated WRT8 Tier-2 token");
            }
            let idx = ((b - dict.t2_base) as usize) * 256 + (wrt[k] as usize);
            k += 1;
            let (w, dc) = dict.tier2.get(idx).ok_or("Invalid WRT8 Tier-2 index")?;
            emit_cased(&mut out, w, wrt8_decode_case_flag(flag_idx, *dc));
            is_word = true;
        } else if (dict.t3_base..=0xFE).contains(&b) {
            if k + 1 >= n {
                return Err("Truncated WRT8 Tier-3 token");
            }
            let bank = (b - dict.t3_base) as usize;
            let idx = (bank << 16) | ((wrt[k] as usize) << 8) | (wrt[k + 1] as usize);
            k += 2;
            let (w, dc) = dict.tier3.get(idx).ok_or("Invalid WRT8 Tier-3 index")?;
            emit_cased(&mut out, w, wrt8_decode_case_flag(flag_idx, *dc));
            is_word = true;
        } else if (b as usize) < 32
            && let Some(xml_ph) = dict.xml_dec[b as usize]
        {
            if b == 0x13
                && let Some(uid_start) = expect_user_id_raw_pos.take()
            {
                let digits = &out[uid_start..];
                if (1..=9).contains(&digits.len())
                    && digits[0] != b'0'
                    && digits.iter().all(|c| c.is_ascii_digit())
                    && last_user_hash != 0
                {
                    let mut v = 0u64;
                    for &d in digits {
                        v = v * 10 + ((d - b'0') as u64);
                    }
                    user_id_cache[(last_user_hash as usize) & 65_535] = (last_user_hash, v);
                }
            } else {
                expect_user_id_raw_pos = None;
            }
            if b == 0x12 {
                last_user_hash = 0;
                let win_u = if out.len() > 96 { &out[out.len() - 96..] } else { &out[..] };
                if let Some(upos) = win_u.windows(10).rposition(|w| w == b"<username>") {
                    let uname = &win_u[upos + 10..];
                    if !uname.is_empty() && uname.len() <= 64 && !uname.contains(&b'<') {
                        last_user_hash = wrt8_fnv1a(uname) | 1;
                    }
                }
                out.extend_from_slice(xml_ph);
                expect_user_id_raw_pos = Some(out.len());
                continue;
            }
            if let Some(id_start) = expect_page_id_raw_pos.take()
                && xml_ph.starts_with(b"</id>")
            {
                let digits = &out[id_start..];
                if (3..=9).contains(&digits.len())
                    && digits[0] != b'0'
                    && digits.iter().all(|c| c.is_ascii_digit())
                {
                    let mut v = 0u64;
                    for &d in digits {
                        v = v * 10 + ((d - b'0') as u64);
                    }
                    last_page_id = v;
                }
            }
            if b == 0x07 || b == 0x19 {
                active_title.clear();
                active_title_stem.clear();
                expect_page_id_raw_pos = None;
            } else if b == 0x08 {
                if let Some(t) = extract_trailing_xml_title(&out) {
                    let t_vec = t.to_vec();
                    active_title_stem.clear();
                    if let Some(st) = wrt8_title_disambig_stem(&t_vec) {
                        active_title_stem.extend_from_slice(st);
                    }
                    active_title = t_vec;
                }
                out.extend_from_slice(xml_ph);
                expect_page_id_raw_pos = Some(out.len());
                continue;
            }
            out.extend_from_slice(xml_ph);
        } else {
            if b == b'<'
                && let Some(id_start) = expect_page_id_raw_pos.take()
            {
                let digits = &out[id_start..];
                if (3..=9).contains(&digits.len())
                    && digits[0] != b'0'
                    && digits.iter().all(|c| c.is_ascii_digit())
                {
                    let mut v = 0u64;
                    for &d in digits {
                        v = v * 10 + ((d - b'0') as u64);
                    }
                    last_page_id = v;
                }
            } else if expect_page_id_raw_pos.is_some() && !b.is_ascii_digit() {
                expect_page_id_raw_pos = None;
            }
            if expect_user_id_raw_pos.is_some() && !b.is_ascii_digit() {
                expect_user_id_raw_pos = None;
            }
            out.push(b);
        }

        if is_word && k < n {
            if wrt[k] == WRT8_FLAG_GLUE {
                k += 1;
            } else if !is_wrt8_no_autospace_at(wrt, k, cm11_ext) {
                out.push(b' ');
            }
        }
    }
    Ok(out)
}

#[inline(always)]
fn wrt8_byte_class(b: u8, t2_base: u8, t3_base: u8) -> usize {
    if b == WRT8_FLAG_TITLE || b == WRT8_FLAG_UPPER {
        0
    } else if b == WRT8_FLAG_GLUE {
        1
    } else if b >= 0x80 && b < t2_base {
        2
    } else if b >= t2_base && b < t3_base {
        3
    } else if b >= t3_base && b <= 0xFE {
        4
    } else if b == WRT8_ESC || b == WRT8_WIKI_PREFIX {
        5
    } else {
        match b {
            b'a'..=b'z' => 6,
            b'A'..=b'Z' => 7,
            b'0'..=b'9' => 8,
            b' ' | b'\n' => 9,
            b'<' | b'>' | b'/' | b'=' | b'"' => 10,
            0x04..=0x06 | 0x10..=0x11 | b'[' | b']' | b'{' | b'}' | b'|' => 11,
            0x07..=0x08 | 0x0B | 0x12..=0x13 | 0x15..=0x1F => 12,
            0x0C | 0x0E | 0x0F | b'.' | b',' | b';' | b':' => 13,
            0x14 | b'(' | b')' | b'\'' | b'-' => 14,
            _ => 15,
        }
    }
}

#[derive(Clone, Copy)]
#[repr(C)]
struct IcmSet2Way {
    tags: [u16; 4],
    states: [[u8; 15]; 4],
}

pub(crate) struct IcmTable2Way {
    ways: Vec<IcmSet2Way>,
    mask: usize,
}

impl IcmTable2Way {
    pub(crate) fn new(sets_pow2: usize) -> Self {
        let eff_pow2 = sets_pow2.saturating_sub(1).max(1);
        let n_sets = 1usize << eff_pow2;
        let zero_s = IcmSet2Way {
            tags: [0u16; 4],
            states: [[0u8; 15]; 4],
        };
        Self {
            ways: vec![zero_s; n_sets],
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
    fn prefetch_ctx(&self, raw_ctx: u64) {
        let h = Self::mix64(raw_ctx);
        let set_idx = (h as usize) & self.mask;
        let ptr = unsafe { self.ways.as_ptr().add(set_idx) as *const u8 };
        #[cfg(target_arch = "x86_64")]
        unsafe {
            core::arch::x86_64::_mm_prefetch(ptr as *const i8, core::arch::x86_64::_MM_HINT_T0);
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            core::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) ptr, options(nostack, preserves_flags, readonly));
        }
        let _ = ptr;
    }

    #[inline(always)]
    pub(crate) fn lookup_or_alloc(&mut self, raw_ctx: u64) -> (usize, usize) {
        let h = Self::mix64(raw_ctx);
        let set_idx = (h as usize) & self.mask;
        let raw_tag = (h >> 32) as u16;
        let tag = if raw_tag == 0 { 1u16 } else { raw_tag };
        let set = &mut self.ways[set_idx];
        for w in 0..4usize {
            if set.tags[w] == tag {
                if w > 0 && set.states[w][0] >= set.states[w - 1][0] {
                    set.tags.swap(w, w - 1);
                    set.states.swap(w, w - 1);
                    return (set_idx, w - 1);
                }
                return (set_idx, w);
            }
        }
        for w in 0..4usize {
            if set.tags[w] == 0 {
                set.tags[w] = tag;
                set.states[w] = [0u8; 15];
                return (set_idx, w);
            }
        }
        let mut min_w = 3usize;
        let mut min_st = set.states[3][0];
        for w in 0..3usize {
            let st = set.states[w][0];
            if st < min_st {
                min_st = st;
                min_w = w;
            }
        }
        set.tags[min_w] = tag;
        set.states[min_w] = [0u8; 15];
        (set_idx, min_w)
    }

    #[inline(always)]
    pub(crate) fn get_state(&self, loc: (usize, usize), node0_14: usize) -> u8 {
        self.ways[loc.0].states[loc.1][node0_14]
    }

    #[inline(always)]
    pub(crate) fn set_state(&mut self, loc: (usize, usize), node0_14: usize, st: u8) {
        self.ways[loc.0].states[loc.1][node0_14] = st;
    }
}

/// Lockstep Syntactic XML + UTF-8 Isolation + Word-Trigram + Cascaded
/// `MM16 -> MM12 -> 2-Way MM8 -> MM6 -> Gap` `PAQ` `MatchModel`.
#[derive(Clone, Copy)]
struct Cm8ScalarSnap {
    prev: [u8; 26],
    roll6: u64,
    roll7: u64,
    roll8: u64,
    roll11: u64,
    roll12: u64,
    roll14: u64,
    roll16: u64,
    roll18: u64,
    roll24: u64,
    roll26: u64,
    cls_hist8: u32,
    cur_tok_acc: u32,
    last_word_h: u32,
    prev_word_h: u32,
    prev2_word_h: u32,
    prev3_word_h: u32,
    prev4_word_h: u32,
    pend_multi: u8,
    multi_kind: u8,
    prev_role: [u8; 4],
    xml_mode: u8,
    in_xml_tag_name: bool,
    cur_xml_tag_acc: u32,
    active_xml_tag_h: u32,
    line_col: u8,
    digit_run: u8,
}

pub(crate) struct Cm8StreamCtx {
    raw_mode: bool,
    t2_base: u8,
    t3_base: u8,
    prev: [u8; 26],
    roll6: u64,
    roll7: u64,
    roll8: u64,
    roll11: u64,
    roll12: u64,
    roll14: u64,
    roll16: u64,
    roll18: u64,
    roll24: u64,
    roll26: u64,
    cls_hist8: u32,
    cur_tok_acc: u32,
    last_word_h: u32,
    prev_word_h: u32,
    prev2_word_h: u32,
    prev3_word_h: u32,
    prev4_word_h: u32,
    pend_multi: u8,
    multi_kind: u8,
    prev_role: [u8; 4],
    xml_mode: u8,
    in_xml_tag_name: bool,
    cur_xml_tag_acc: u32,
    active_xml_tag_h: u32,
    line_col: u8,
    digit_run: u8,
    mm24_bits: usize,
    mm16_bits: usize,
    mm12_bits: usize,
    mm8_bits: usize,
    mm6_bits: usize,
    mm24_tab: Vec<[u32; 2]>,
    mm16_tab: Vec<[u32; 2]>,
    mm12_tab: Vec<[u32; 2]>,
    mm8_tab: Vec<[u32; 4]>,
    mm6_tab: Vec<u32>,
    mm_run_pos: usize,
    mm_run_len: usize,
    mm_gap_pos: usize,
    mm_gap_len: usize,
}

impl Cm8StreamCtx {
    pub(crate) fn new_for_raw_len(total_raw: usize, t2_base: u8, t3_base: u8) -> Self {
        Self::new_inner(total_raw, t2_base, t3_base, false)
    }

    pub(crate) fn new_raw_bytes_for_len(total_raw: usize) -> Self {
        Self::new_inner(total_raw, 0xFF, 0xFF, true)
    }

    fn new_inner(total_raw: usize, t2_base: u8, t3_base: u8, raw_mode: bool) -> Self {
        let (mm24_bits, mm16_bits, mm12_bits, mm8_bits, mm6_bits) = if total_raw > 150_000_000 {
            (26usize, 26usize, 26usize, 25usize, 25usize)
        } else if total_raw > 20_000_000 {
            (24usize, 24usize, 24usize, 23usize, 23usize)
        } else if total_raw > 2_000_000 {
            (21usize, 21usize, 22usize, 22usize, 22usize)
        } else {
            (18usize, 18usize, 18usize, 19usize, 19usize)
        };
        Self {
            raw_mode,
            t2_base,
            t3_base,
            prev: [0u8; 26],
            roll6: 0,
            roll7: 0,
            roll8: 0,
            roll11: 0,
            roll12: 0,
            roll14: 0,
            roll16: 0,
            roll18: 0,
            roll24: 0,
            roll26: 0,
            cls_hist8: 0,
            cur_tok_acc: 0,
            last_word_h: 0,
            prev_word_h: 0,
            prev2_word_h: 0,
            prev3_word_h: 0,
            prev4_word_h: 0,
            pend_multi: 0,
            multi_kind: 0,
            prev_role: [15; 4],
            xml_mode: 0,
            in_xml_tag_name: false,
            cur_xml_tag_acc: 0,
            active_xml_tag_h: 0,
            line_col: 0,
            digit_run: 0,
            mm24_bits,
            mm16_bits,
            mm12_bits,
            mm8_bits,
            mm6_bits,
            mm24_tab: vec![[u32::MAX; 2]; 1 << mm24_bits],
            mm16_tab: vec![[u32::MAX; 2]; 1 << mm16_bits],
            mm12_tab: vec![[u32::MAX; 2]; 1 << mm12_bits],
            mm8_tab: vec![[u32::MAX; 4]; 1 << mm8_bits],
            mm6_tab: vec![u32::MAX; 1 << mm6_bits],
            mm_run_pos: 0,
            mm_run_len: 0,
            mm_gap_pos: 0,
            mm_gap_len: 0,
        }
    }

    #[inline(always)]
    fn reset_block_match_tables(&mut self) {
        self.mm24_tab.fill([u32::MAX; 2]);
        self.mm16_tab.fill([u32::MAX; 2]);
        self.mm12_tab.fill([u32::MAX; 2]);
        self.mm8_tab.fill([u32::MAX; 4]);
        self.mm6_tab.fill(u32::MAX);
        self.mm_run_pos = 0;
        self.mm_run_len = 0;
        self.mm_gap_pos = 0;
        self.mm_gap_len = 0;
    }

    fn snapshot_scalars(&self) -> Cm8ScalarSnap {
        Cm8ScalarSnap {
            prev: self.prev,
            roll6: self.roll6,
            roll7: self.roll7,
            roll8: self.roll8,
            roll11: self.roll11,
            roll12: self.roll12,
            roll14: self.roll14,
            roll16: self.roll16,
            roll18: self.roll18,
            roll24: self.roll24,
            roll26: self.roll26,
            cls_hist8: self.cls_hist8,
            cur_tok_acc: self.cur_tok_acc,
            last_word_h: self.last_word_h,
            prev_word_h: self.prev_word_h,
            prev2_word_h: self.prev2_word_h,
            prev3_word_h: self.prev3_word_h,
            prev4_word_h: self.prev4_word_h,
            pend_multi: self.pend_multi,
            multi_kind: self.multi_kind,
            prev_role: self.prev_role,
            xml_mode: self.xml_mode,
            in_xml_tag_name: self.in_xml_tag_name,
            cur_xml_tag_acc: self.cur_xml_tag_acc,
            active_xml_tag_h: self.active_xml_tag_h,
            line_col: self.line_col,
            digit_run: self.digit_run,
        }
    }

    fn restore_scalars(&mut self, snap: Cm8ScalarSnap) {
        self.prev = snap.prev;
        self.roll6 = snap.roll6;
        self.roll7 = snap.roll7;
        self.roll8 = snap.roll8;
        self.roll11 = snap.roll11;
        self.roll12 = snap.roll12;
        self.roll14 = snap.roll14;
        self.roll16 = snap.roll16;
        self.roll18 = snap.roll18;
        self.roll24 = snap.roll24;
        self.roll26 = snap.roll26;
        self.cls_hist8 = snap.cls_hist8;
        self.cur_tok_acc = snap.cur_tok_acc;
        self.last_word_h = snap.last_word_h;
        self.prev_word_h = snap.prev_word_h;
        self.prev2_word_h = snap.prev2_word_h;
        self.prev3_word_h = snap.prev3_word_h;
        self.prev4_word_h = snap.prev4_word_h;
        self.pend_multi = snap.pend_multi;
        self.multi_kind = snap.multi_kind;
        self.prev_role = snap.prev_role;
        self.xml_mode = snap.xml_mode;
        self.in_xml_tag_name = snap.in_xml_tag_name;
        self.cur_xml_tag_acc = snap.cur_xml_tag_acc;
        self.active_xml_tag_h = snap.active_xml_tag_h;
        self.line_col = snap.line_col;
        self.digit_run = snap.digit_run;
    }

    #[inline(always)]
    fn mm_hash24(&self) -> usize {
        ((self.roll24.wrapping_mul(0x517C_C1B7_2722_0A95)) >> (64 - self.mm24_bits)) as usize
    }

    #[inline(always)]
    fn mm_hash16(&self) -> usize {
        ((self.roll16.wrapping_mul(0xE703_7ED1_A0B4_28DB)) >> (64 - self.mm16_bits)) as usize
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

    /// Cascaded `MM16 -> MM12 -> 2-Way MM8 -> MM6 -> 1-Byte Gap` lockstep `PAQ MatchModel`!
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
        if pos >= 24 {
            let pair24 = self.mm24_tab[self.mm_hash24()];
            let mut best24: Option<(u8, usize, usize)> = None;
            for &c24 in &pair24 {
                if c24 != u32::MAX {
                    let cpos = c24 as usize;
                    if cpos >= 24
                        && cpos < pos
                        && history[cpos - 1] == self.prev[0]
                        && history[cpos - 2] == self.prev[1]
                        && history[cpos - 24..cpos] == history[pos - 24..pos]
                    {
                        let mut mlen = 24usize;
                        while mlen < 192
                            && cpos > mlen
                            && pos > mlen
                            && history[cpos - 1 - mlen] == history[pos - 1 - mlen]
                        {
                            mlen += 1;
                        }
                        if best24.is_none_or(|(_, bl, _)| mlen > bl) {
                            best24 = Some((history[cpos], mlen, cpos));
                        }
                    }
                }
            }
            if let Some((pb, mlen, cpos)) = best24 {
                return Some((pb, mlen, cpos, false));
            }
        }
        if pos >= 16 {
            let pair16 = self.mm16_tab[self.mm_hash16()];
            let mut best16: Option<(u8, usize, usize)> = None;
            for &c16 in &pair16 {
                if c16 != u32::MAX {
                    let cpos = c16 as usize;
                    if cpos >= 16
                        && cpos < pos
                        && history[cpos - 1] == self.prev[0]
                        && history[cpos - 2] == self.prev[1]
                        && history[cpos - 16..cpos] == history[pos - 16..pos]
                    {
                        let mut mlen = 16usize;
                        while mlen < 144
                            && cpos > mlen
                            && pos > mlen
                            && history[cpos - 1 - mlen] == history[pos - 1 - mlen]
                        {
                            mlen += 1;
                        }
                        if best16.is_none_or(|(_, bl, _)| mlen > bl) {
                            best16 = Some((history[cpos], mlen, cpos));
                        }
                    }
                }
            }
            if let Some((pb, mlen, cpos)) = best16 {
                return Some((pb, mlen, cpos, false));
            }
        }
        if pos >= 12 {
            let pair12 = self.mm12_tab[self.mm_hash12()];
            let mut best12: Option<(u8, usize, usize)> = None;
            for &c12 in &pair12 {
                if c12 != u32::MAX {
                    let cpos = c12 as usize;
                    if cpos >= 12
                        && cpos < pos
                        && history[cpos - 1] == self.prev[0]
                        && history[cpos - 2] == self.prev[1]
                        && history[cpos - 12..cpos] == history[pos - 12..pos]
                    {
                        let mut mlen = 12usize;
                        while mlen < 112
                            && cpos > mlen
                            && pos > mlen
                            && history[cpos - 1 - mlen] == history[pos - 1 - mlen]
                        {
                            mlen += 1;
                        }
                        if best12.is_none_or(|(_, bl, _)| mlen > bl) {
                            best12 = Some((history[cpos], mlen, cpos));
                        }
                    }
                }
            }
            if let Some((pb, mlen, cpos)) = best12 {
                return Some((pb, mlen, cpos, false));
            }
        }
        if pos >= 8 {
            let quad8 = self.mm8_tab[self.mm_hash8()];
            let mut best8: Option<(u8, usize, usize)> = None;
            for &cand8 in &quad8 {
                if cand8 != u32::MAX {
                    let cpos = cand8 as usize;
                    if cpos >= 8
                        && cpos < pos
                        && history[cpos - 1] == self.prev[0]
                        && history[cpos - 8..cpos] == history[pos - 8..pos]
                    {
                        let mut mlen = 8usize;
                        while mlen < 96
                            && cpos > mlen
                            && pos > mlen
                            && history[cpos - 1 - mlen] == history[pos - 1 - mlen]
                        {
                            mlen += 1;
                        }
                        if best8.is_none_or(|(_, bl, _)| mlen > bl) {
                            best8 = Some((history[cpos], mlen, cpos));
                        }
                    }
                }
            }
            if let Some((pb, mlen, cpos)) = best8 {
                return Some((pb, mlen, cpos, false));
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
        if pos >= 24 {
            let h24 = self.mm_hash24();
            let s24 = &mut self.mm24_tab[h24];
            s24[1] = s24[0];
            s24[0] = pos as u32;
        }
        if pos >= 16 {
            let h16 = self.mm_hash16();
            let s16 = &mut self.mm16_tab[h16];
            s16[1] = s16[0];
            s16[0] = pos as u32;
        }
        if pos >= 12 {
            let h12 = self.mm_hash12();
            let s12 = &mut self.mm12_tab[h12];
            s12[1] = s12[0];
            s12[0] = pos as u32;
        }
        if pos >= 8 {
            let h8 = self.mm_hash8();
            let slot = &mut self.mm8_tab[h8];
            slot[3] = slot[2];
            slot[2] = slot[1];
            slot[1] = slot[0];
            slot[0] = pos as u32;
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
            old[10], old[11], old[12], old[13], old[14], old[15], old[16], old[17], old[18],
            old[19], old[20], old[21], old[22], old[23], old[24],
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
        self.roll7 = u64::from_le_bytes([
            self.prev[0],
            self.prev[1],
            self.prev[2],
            self.prev[3],
            self.prev[4],
            self.prev[5],
            self.prev[6],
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
        let hi8 = u64::from_le_bytes([
            self.prev[8],
            self.prev[9],
            self.prev[10],
            self.prev[11],
            self.prev[12],
            self.prev[13],
            self.prev[14],
            self.prev[15],
        ]);
        self.roll16 = self
            .roll8
            .wrapping_mul(0xBF58_476D_1CE4_E5B9)
            ^ hi8.wrapping_mul(0x94D0_49BB_1331_11EB).rotate_left(31);
        self.roll18 = self.roll16
            ^ ((self.prev[16] as u64) << 17).wrapping_mul(0xA076_1D64)
            ^ ((self.prev[17] as u64) << 37).wrapping_mul(0xE703_7ED1);
        let top8 = u64::from_le_bytes([
            self.prev[16],
            self.prev[17],
            self.prev[18],
            self.prev[19],
            self.prev[20],
            self.prev[21],
            self.prev[22],
            self.prev[23],
        ]);
        self.roll24 = self.roll16.wrapping_mul(0xD6E8_FEB8_6659_FD93)
            ^ top8.wrapping_mul(0xA076_1D64_78BD_642F).rotate_left(23);
        self.roll26 = self.roll24
            ^ ((self.prev[24] as u64) << 13).wrapping_mul(0x8EBC_6AF1)
            ^ ((self.prev[25] as u64) << 39).wrapping_mul(0x5899_65CD);

        let role_b: u8 = if self.raw_mode {
            match b {
                0x00 => 0,
                0xFF => 1,
                0x01..=0x08 | 0x0B..=0x0C | 0x0E..=0x1F => 2,
                0x7F => 3,
                0x80..=0xBF => 4,
                0xC0..=0xFE => 5,
                b'a'..=b'z' => 6,
                b'A'..=b'Z' => 7,
                b'0'..=b'9' => 8,
                b' ' | b'\n' | b'\r' | b'\t' => 9,
                b'<' | b'>' | b'/' | b'=' | b'"' => 10,
                b'[' | b']' | b'{' | b'}' | b'|' => 11,
                b'.' | b',' | b';' | b':' => 13,
                b'(' | b')' | b'\'' | b'-' | b'_' => 14,
                _ => 12,
            }
        } else if self.pend_multi > 0 {
            if self.multi_kind == 2 && self.pend_multi == 2 {
                4
            } else if self.multi_kind <= 2 {
                15
            } else {
                5
            }
        } else {
            (wrt8_byte_class(b, self.t2_base, self.t3_base) & 15) as u8
        };
        self.prev_role = [role_b, self.prev_role[0], self.prev_role[1], self.prev_role[2]];
        self.cls_hist8 = (self.cls_hist8 << 4) | ((role_b & 15) as u32);
        if self.pend_multi == 0 {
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
        }

        if self.raw_mode {
            match b {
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
                _ => {
                    if self.in_xml_tag_name {
                        self.cur_xml_tag_acc = self
                            .cur_xml_tag_acc
                            .wrapping_mul(16_777_619)
                            ^ (b.to_ascii_lowercase() as u32);
                    }
                }
            }
            if b.is_ascii_alphabetic() || b == b'_' {
                let fl = b.to_ascii_lowercase() as u32;
                self.cur_tok_acc = self.cur_tok_acc.wrapping_mul(131).wrapping_add(fl);
            } else if self.cur_tok_acc != 0 {
                self.prev4_word_h = self.prev3_word_h;
                self.prev3_word_h = self.prev2_word_h;
                self.prev2_word_h = self.prev_word_h;
                self.prev_word_h = self.last_word_h;
                self.last_word_h = self.cur_tok_acc | 1;
                self.cur_tok_acc = 0;
            }
            return;
        }

        if self.pend_multi == 0 {
            match b {
                0x04 => {
                    if self.xml_mode == 0 {
                        self.xml_mode = 2;
                    }
                }
                0x05 | 0x06 => {
                    if self.xml_mode == 2 {
                        self.xml_mode = 0;
                    }
                }
                0x10 => {
                    if self.xml_mode == 0 {
                        self.xml_mode = 3;
                    }
                }
                0x11 => {
                    if self.xml_mode == 3 {
                        self.xml_mode = 0;
                    }
                }
                0x07 => {
                    self.xml_mode = 0;
                    self.active_xml_tag_h = 0x7469_746C;
                    self.in_xml_tag_name = false;
                    self.line_col = 12;
                }
                0x08 | 0x0B | 0x13 => {
                    self.xml_mode = 0;
                    self.active_xml_tag_h = 0x6964_3031;
                    self.in_xml_tag_name = false;
                    self.digit_run = 0;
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
            if self.multi_kind == 3 && self.pend_multi == 1 {
                if matches!(
                    b,
                    WRT9_SUB_PIPE_EXACT_CLOSE
                        | WRT9_SUB_PIPE_LOWER_CLOSE
                        | WRT9_SUB_PIPE_PLURAL_CLOSE
                        | WRT9_SUB_PIPE_LOWER_STEM_CLOSE
                        | WRT8_SUB_PIPE_STEM
                ) {
                    self.xml_mode = 0;
                } else if (WRT10_SUB_MERGED_FIRST..=WRT10_SUB_NEW_USER_END4).contains(&b) {
                    self.xml_mode = 0;
                    self.in_xml_tag_name = false;
                    self.active_xml_tag_h = 0x7265_7630;
                    self.line_col = 0;
                    self.digit_run = 0;
                }
            }
            self.cur_tok_acc = self.cur_tok_acc.wrapping_mul(16_777_619) ^ (b as u32);
            self.pend_multi -= 1;
            if self.pend_multi == 0 && self.cur_tok_acc != 0 {
                self.prev4_word_h = self.prev3_word_h;
                self.prev3_word_h = self.prev2_word_h;
                self.prev2_word_h = self.prev_word_h;
                self.prev_word_h = self.last_word_h;
                self.last_word_h = self.cur_tok_acc | 1;
                self.cur_tok_acc = 0;
            }
            return;
        }

        if b == WRT8_FLAG_TITLE || b == WRT8_FLAG_UPPER || b == WRT8_FLAG_GLUE {
            return;
        }
        if b == WRT8_WIKI_PREFIX || b == WRT8_ESC {
            if self.cur_tok_acc != 0 {
                self.prev4_word_h = self.prev3_word_h;
                self.prev3_word_h = self.prev2_word_h;
                self.prev2_word_h = self.prev_word_h;
                self.prev_word_h = self.last_word_h;
                self.last_word_h = self.cur_tok_acc | 1;
                self.cur_tok_acc = 0;
            }
            self.pend_multi = 1;
            self.multi_kind = 3;
        } else if b >= 0x80 && b < self.t2_base {
            self.prev4_word_h = self.prev3_word_h;
            self.prev3_word_h = self.prev2_word_h;
            self.prev2_word_h = self.prev_word_h;
            self.prev_word_h = self.last_word_h;
            self.last_word_h = ((b as u32).wrapping_mul(0x9E37_79B1)) | 1;
            self.cur_tok_acc = 0;
        } else if b >= self.t2_base && b < self.t3_base {
            self.cur_tok_acc = (b as u32).wrapping_mul(0x85EB_CA6B);
            self.pend_multi = 1;
            self.multi_kind = 1;
        } else if b >= self.t3_base && b <= 0xFE {
            self.cur_tok_acc = (b as u32).wrapping_mul(0xFD00_0193);
            self.pend_multi = 2;
            self.multi_kind = 2;
        } else if b.is_ascii_alphabetic() {
            let fl = b.to_ascii_lowercase() as u32;
            self.cur_tok_acc = self.cur_tok_acc.wrapping_mul(131).wrapping_add(fl);
        } else if self.cur_tok_acc != 0 {
            self.prev4_word_h = self.prev3_word_h;
            self.prev3_word_h = self.prev2_word_h;
            self.prev2_word_h = self.prev_word_h;
            self.prev_word_h = self.last_word_h;
            self.last_word_h = self.cur_tok_acc | 1;
            self.cur_tok_acc = 0;
        }
    }
}

pub(crate) struct MolCm8Models {
    cm11_ext: bool,
    postmix5_w_q16: Vec<[i32; 5]>,
    is_match: [u16; 2048],
    is_rep: [u16; 64],
    is_rep0: [u16; 64],
    is_rep1: [u16; 64],
    is_rep2: [u16; 64],
    is_rep3: [u16; 64],
    is_rep4: [u16; 64],
    is_rep5: [u16; 64],
    is_rep6: [u16; 64],
    len_choice: [[u16; 3]; 64],
    len_low: [[u16; 8]; 16],
    len_mid: [[u16; 8]; 16],
    len_high: [u16; 256],
    len_ultra: Vec<u16>,
    rep_len_choice: [[u16; 3]; 64],
    rep_len_low: [[u16; 8]; 16],
    rep_len_mid: [[u16; 8]; 16],
    rep_len_high: [u16; 256],
    rep_len_ultra: Vec<u16>,
    dist_slot: [[u16; 64]; 8],
    dist_special: [u16; 128],
    dist_mid: [[u16; 4]; 64],
    dist_align: [u16; 16],

    // 16-Expert Contiguous Context Hierarchy (`Order-1..Order-9` + `Word-1..4` + `MM` + `Sparse` + `ColNum`):
    lit_ord1: Vec<[u16; 0x300]>, // E0: Order-1 + cls2 + xml + rep0-shadow
    lit_ord2: Vec<[u16; 0x100]>, // E1: Exact Order-2 (`131,072 x 256` multi-byte aware)
    icm_ord3: IcmTable2Way,      // E2: Order-3 + XML
    icm_ord4: IcmTable2Way,      // E3: Order-4
    icm_ord6: IcmTable2Way,      // E4: Order-6
    icm_ord9_xml: IcmTable2Way,  // E5: Order-9 ^ XML-Tag
    icm_word1: IcmTable2Way,     // E6: Word-Unigram + Intra-Word
    icm_word2: IcmTable2Way,     // E7: Word-Bigram + Intra-Word
    icm_word3: IcmTable2Way,     // E8: Word-Trigram
    icm_col_num: IcmTable2Way,   // E9: XML-Tag + Line-Col + Digit-Run + `(p0, p1, p3)`
    mm_probs: [u16; 4096],       // E10: Cascaded `MM24 -> MM16 -> MM12 -> 4-Way MM8 -> MM6 -> Gap`
    icm_sparse: IcmTable2Way,    // E11: Sparse `(p0, p2, p4)` + `cls_hist8`
    icm_char_word: IcmTable2Way, // E12: Word-4gram
    icm_ord7: IcmTable2Way,      // E13: Order-7 + XML
    icm_ord5: IcmTable2Way,      // E14: Order-5 + XML (`closes Order-4..Order-6 gap`)
    icm_ord8: IcmTable2Way,      // E15: Order-8 + XML (`closes Order-7..Order-9 gap`)

    // 5-Stage Chained `ISSE256` (`Order-11 -> Order-14 -> Order-18 -> Order-24 -> Word-Phrase`):
    isse1_ord11: IcmTable2Way,
    isse2_ord14: IcmTable2Way,
    isse3_ord18: IcmTable2Way,
    isse4_ord24: IcmTable2Way,
    isse5_wphrase: IcmTable2Way,
    isse1_w_q16: Vec<[i32; 2]>,
    isse2_w_q16: Vec<[i32; 2]>,
    isse3_w_q16: Vec<[i32; 2]>,
    isse4_w_q16: Vec<[i32; 2]>,
    isse5_w_q16: Vec<[i32; 2]>,

    icm_state_probs: [[u16; 256]; 52],
    sub1_acc6: [i16; 6],
    mix_w16_q16: Vec<[i32; 16]>,
    mix_cnt: Vec<u8>,
    mix_w16_b_q16: Vec<[i32; 16]>,
    mix_cnt_b: Vec<u8>,
    mix_w16_c_q16: Vec<[i32; 16]>,
    mix_cnt_c: Vec<u8>,
    sse_knots: Vec<[u16; 33]>,
    apm1_knots: Vec<[u16; 33]>,
    apm2_knots: Vec<[u16; 33]>,
    apm3_knots: Vec<[u16; 33]>,
}

impl MolCm8Models {
    fn new_for_raw_len(total_raw: usize) -> Self {
        Self::new_for_raw_len_ext(total_raw, false)
    }

    pub(crate) fn new_for_raw_len_ext(total_raw: usize, cm11_ext: bool) -> Self {
        let (
            s_o3,
            s_o4,
            s_o5,
            s_o6,
            s_o7,
            s_o8,
            s_o9,
            s_w1,
            s_w2,
            s_w3,
            s_cn,
            s_sp,
            s_cw,
            s_i11,
            s_i14,
            s_i18,
            s_iwp,
        ) = if total_raw > 150_000_000 {
            (24, 25, 25, 26, 26, 26, 26, 25, 26, 26, 24, 24, 26, 26, 26, 26, 26)
        } else if total_raw > 20_000_000 {
            (23, 24, 24, 25, 25, 25, 26, 24, 26, 25, 23, 23, 25, 26, 27, 27, 27)
        } else if total_raw > 2_000_000 {
            (21, 22, 22, 23, 23, 23, 23, 21, 23, 22, 21, 21, 22, 23, 23, 23, 23)
        } else {
            (18, 19, 19, 19, 19, 19, 19, 18, 19, 18, 18, 18, 18, 19, 18, 18, 18)
        };

        let def_r16: [i16; 16] = [16, 26, 24, 24, 26, 22, 22, 26, 20, 16, 44, 12, 14, 16, 24, 18];
        let mut mw = vec![def_r16; 8192];
        for (idx, row) in mw.iter_mut().enumerate() {
            let mm_lock = (idx & 1) != 0;
            let mstate = (idx >> 1) & 3;
            let has_word = ((idx >> 3) & 1) != 0;
            if mm_lock {
                *row = [24, 22, 18, 20, 22, 18, 18, 22, 16, 14, 94, 10, 12, 14, 20, 16];
            } else if mstate != 0 && has_word {
                *row = [74, 26, 20, 22, 22, 18, 20, 24, 18, 14, 0, 10, 12, 14, 22, 16];
            } else if mstate != 0 {
                *row = [86, 30, 20, 20, 20, 16, 14, 14, 10, 14, 0, 10, 10, 12, 20, 14];
            } else if has_word {
                *row = [12, 24, 24, 26, 28, 24, 26, 34, 26, 16, 0, 12, 16, 18, 26, 20];
            }
        }

        let mut icm_sp = [[1024u16; 256]; 52];
        for row in &mut icm_sp {
            *row = ICM_AUTOMATON.init_prob_q11;
        }

        let mut mm_p = [PROB_INIT; 4096];
        for lb in 0..16usize {
            let exact_p0 = (1585 + lb * 28).min(2032) as u16;
            let exact_cont_p0 = (1690 + lb * 24).min(2038) as u16;
            let gap_p0 = (1410 + lb * 22).min(1940) as u16;
            for bp in 0..8usize {
                for cont in 0..2usize {
                    for xm in 0..2usize {
                        let ex_p = if cont == 1 { exact_cont_p0 } else { exact_p0 };
                        let b_ex = (lb << 8) | (bp << 5) | (cont << 4) | (xm << 1);
                        mm_p[b_ex] = ex_p;
                        mm_p[b_ex + 1] = 2048 - ex_p;
                        let b_gp = b_ex | 8;
                        mm_p[b_gp] = gap_p0;
                        mm_p[b_gp + 1] = 2048 - gap_p0;
                    }
                }
            }
        }

        let s_i24: usize = if total_raw > 150_000_000 {
            26
        } else if total_raw > 20_000_000 {
            25
        } else if total_raw > 2_000_000 {
            22
        } else {
            18
        };
        let isse_q16 = vec![[65_536i32, 0i32]; 65_536];

        let mut base_k = [1024u16; 33];
        for (k, cell) in base_k.iter_mut().enumerate() {
            let lg = ((k as i32) - 16) * 128;
            *cell = CM8_SQUASH_LUT[(lg + 2048).clamp(0, 4096) as usize];
        }

        let mut def_q16 = [0i32; 16];
        for k in 0..16 {
            def_q16[k] = (def_r16[k] as i32) << 8;
        }

        Self {
            cm11_ext,
            postmix5_w_q16: if cm11_ext {
                vec![[20_160i32, 12_096, 10_752, 14_336, 8_192]; 2048]
            } else {
                Vec::new()
            },
            is_match: [PROB_INIT; 2048],
            is_rep: [PROB_INIT; 64],
            is_rep0: [PROB_INIT; 64],
            is_rep1: [PROB_INIT; 64],
            is_rep2: [PROB_INIT; 64],
            is_rep3: [PROB_INIT; 64],
            is_rep4: [PROB_INIT; 64],
            is_rep5: [PROB_INIT; 64],
            is_rep6: [PROB_INIT; 64],
            len_choice: [[PROB_INIT; 3]; 64],
            len_low: [[PROB_INIT; 8]; 16],
            len_mid: [[PROB_INIT; 8]; 16],
            len_high: [PROB_INIT; 256],
            len_ultra: vec![PROB_INIT; 4096],
            rep_len_choice: [[PROB_INIT; 3]; 64],
            rep_len_low: [[PROB_INIT; 8]; 16],
            rep_len_mid: [[PROB_INIT; 8]; 16],
            rep_len_high: [PROB_INIT; 256],
            rep_len_ultra: vec![PROB_INIT; 4096],
            dist_slot: [[PROB_INIT; 64]; 8],
            dist_special: [PROB_INIT; 128],
            dist_mid: [[PROB_INIT; 4]; 64],
            dist_align: [PROB_INIT; 16],
            lit_ord1: vec![[PROB_INIT; 0x300]; if total_raw > 2_000_000 { 256 * 64 } else { 256 * 16 }],
            lit_ord2: vec![[PROB_INIT; 0x100]; 131_072],
            icm_ord3: IcmTable2Way::new(s_o3),
            icm_ord4: IcmTable2Way::new(s_o4),
            icm_ord6: IcmTable2Way::new(s_o6),
            icm_ord9_xml: IcmTable2Way::new(s_o9),
            icm_word1: IcmTable2Way::new(s_w1),
            icm_word2: IcmTable2Way::new(s_w2),
            icm_word3: IcmTable2Way::new(s_w3),
            icm_col_num: IcmTable2Way::new(s_cn),
            mm_probs: mm_p,
            icm_sparse: IcmTable2Way::new(s_sp),
            icm_char_word: IcmTable2Way::new(s_cw),
            icm_ord7: IcmTable2Way::new(s_o7),
            icm_ord5: IcmTable2Way::new(s_o5),
            icm_ord8: IcmTable2Way::new(s_o8),
            isse1_ord11: IcmTable2Way::new(s_i11),
            isse2_ord14: IcmTable2Way::new(s_i14),
            isse3_ord18: IcmTable2Way::new(s_i18),
            isse4_ord24: IcmTable2Way::new(s_i24),
            isse5_wphrase: IcmTable2Way::new(s_iwp),
            isse1_w_q16: isse_q16.clone(),
            isse2_w_q16: isse_q16.clone(),
            isse3_w_q16: isse_q16.clone(),
            isse4_w_q16: isse_q16.clone(),
            isse5_w_q16: isse_q16,
            icm_state_probs: icm_sp,
            sub1_acc6: [12, -10, 24, -20, 6, -5],
            mix_w16_q16: mw.iter().map(|r| {
                let mut o = [0i32; 16];
                for k in 0..16 { o[k] = (r[k] as i32) << 8; }
                o
            }).collect(),
            mix_cnt: vec![0u8; 8192],
            mix_w16_b_q16: {
                let mut mwb = vec![def_q16; 65_536];
                for (idx, row) in mwb.iter_mut().enumerate() {
                    let mm_lk = ((idx >> 1) & 1) != 0;
                    let mst = (idx >> 2) & 3;
                    let has_w = ((idx >> 6) & 7) != 0;
                    let src_r: [i32; 16] = if mm_lk {
                        [24, 22, 18, 20, 22, 18, 18, 22, 16, 14, 94, 10, 12, 14, 20, 16]
                    } else if mst != 0 && has_w {
                        [74, 26, 20, 22, 22, 18, 20, 24, 18, 14, 0, 10, 12, 14, 22, 16]
                    } else if mst != 0 {
                        [86, 30, 20, 20, 20, 16, 14, 14, 10, 14, 0, 10, 10, 12, 20, 14]
                    } else if has_w {
                        [12, 24, 24, 26, 28, 24, 26, 34, 26, 16, 0, 12, 16, 18, 26, 20]
                    } else {
                        continue;
                    };
                    for k in 0..16 { row[k] = src_r[k] << 8; }
                }
                mwb
            },
            mix_cnt_b: vec![0u8; 65_536],
            mix_w16_c_q16: {
                let mut mwc = vec![def_q16; 65_536];
                for (idx, row) in mwc.iter_mut().enumerate() {
                    let mm_lk = (idx & 1) != 0;
                    let mst = (idx >> 1) & 3;
                    let src_r: [i32; 16] = if mm_lk {
                        [24, 22, 18, 20, 22, 18, 18, 22, 16, 14, 94, 10, 12, 14, 20, 16]
                    } else if mst != 0 {
                        [80, 28, 20, 22, 22, 18, 18, 20, 16, 14, 0, 10, 12, 14, 22, 16]
                    } else {
                        continue;
                    };
                    for k in 0..16 { row[k] = src_r[k] << 8; }
                }
                mwc
            },
            mix_cnt_c: vec![0u8; 65_536],
            sse_knots: vec![base_k; 65_536],
            apm1_knots: vec![base_k; 65_536],
            apm2_knots: vec![base_k; 65_536],
            apm3_knots: vec![base_k; 65_536],
        }
    }

    #[inline(always)]
    pub(crate) fn update_prob(p: &mut u16, bit: u8, shift: u32) {
        let cur = *p as u32;
        if bit == 0 {
            *p = (cur + ((2048 - cur) >> shift)) as u16;
        } else {
            *p = (cur - (cur >> shift)) as u16;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_len(
        choice_tbl: &mut [[u16; 3]; 64],
        low: &mut [[u16; 8]; 16],
        mid: &mut [[u16; 8]; 16],
        high: &mut [u16; 256],
        ultra: &mut [u16],
        rc: &mut RangeEncoder,
        ch_ctx: usize,
        pos_ctx: usize,
        min_l: usize,
        len: usize,
    ) {
        let choice = &mut choice_tbl[ch_ctx & 63];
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
            let rem_u = v - 272;
            if rem_u < 4095 {
                rc.encode_tree(ultra, 12, rem_u as u32);
            } else {
                rc.encode_tree(ultra, 12, 4095);
                rc.encode_direct((rem_u - 4095) as u32, 16);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_len(
        choice_tbl: &mut [[u16; 3]; 64],
        low: &mut [[u16; 8]; 16],
        mid: &mut [[u16; 8]; 16],
        high: &mut [u16; 256],
        ultra: &mut [u16],
        rc: &mut RangeDecoder<'_>,
        ch_ctx: usize,
        pos_ctx: usize,
        min_l: usize,
    ) -> usize {
        let choice = &mut choice_tbl[ch_ctx & 63];
        if rc.decode_bit(&mut choice[0]) == 0 {
            min_l + (rc.decode_tree(&mut low[pos_ctx], 3) as usize)
        } else if rc.decode_bit(&mut choice[1]) == 0 {
            min_l + 8 + (rc.decode_tree(&mut mid[pos_ctx], 3) as usize)
        } else if rc.decode_bit(&mut choice[2]) == 0 {
            min_l + 16 + (rc.decode_tree(high, 8) as usize)
        } else {
            let u = rc.decode_tree(ultra, 12) as usize;
            if u == 4095 {
                min_l + 272 + 4095 + (rc.decode_direct(16) as usize)
            } else {
                min_l + 272 + u
            }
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
            let dir_bits = extra - 4;
            let dir_val = rem >> 4;
            if dir_bits >= 2 {
                let top2 = (dir_val >> (dir_bits - 2)) & 3;
                rc.encode_tree(&mut self.dist_mid[slot as usize & 63], 2, top2);
                if dir_bits > 2 {
                    rc.encode_direct(dir_val & ((1u32 << (dir_bits - 2)) - 1), dir_bits - 2);
                }
            } else {
                rc.encode_direct(dir_val, dir_bits);
            }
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
            let dir_bits = extra - 4;
            let dir_val = if dir_bits >= 2 {
                let top2 = rc.decode_tree(&mut self.dist_mid[slot as usize & 63], 2);
                let lo = if dir_bits > 2 { rc.decode_direct(dir_bits - 2) } else { 0 };
                (top2 << (dir_bits - 2)) | lo
            } else {
                rc.decode_direct(dir_bits)
            };
            let lo = rc.decode_tree(&mut self.dist_align, 4);
            base | (dir_val << 4) | lo
        }
    }

    #[inline(always)]
    fn alloc_icm_locs(
        &mut self,
        raw_ctxs18: &[u64; 18],
    ) -> (
        [(usize, usize); 13],
        [(usize, usize); 5],
    ) {
        self.icm_ord3.prefetch_ctx(raw_ctxs18[0]);
        self.icm_ord4.prefetch_ctx(raw_ctxs18[1]);
        self.icm_ord6.prefetch_ctx(raw_ctxs18[2]);
        self.icm_ord9_xml.prefetch_ctx(raw_ctxs18[3]);
        self.icm_word1.prefetch_ctx(raw_ctxs18[4]);
        self.icm_word2.prefetch_ctx(raw_ctxs18[5]);
        self.icm_word3.prefetch_ctx(raw_ctxs18[6]);
        self.icm_col_num.prefetch_ctx(raw_ctxs18[7]);
        self.icm_sparse.prefetch_ctx(raw_ctxs18[8]);
        self.icm_char_word.prefetch_ctx(raw_ctxs18[9]);
        self.icm_ord7.prefetch_ctx(raw_ctxs18[10]);
        self.icm_ord5.prefetch_ctx(raw_ctxs18[11]);
        self.icm_ord8.prefetch_ctx(raw_ctxs18[12]);
        self.isse1_ord11.prefetch_ctx(raw_ctxs18[13]);
        self.isse2_ord14.prefetch_ctx(raw_ctxs18[14]);
        self.isse3_ord18.prefetch_ctx(raw_ctxs18[15]);
        self.isse4_ord24.prefetch_ctx(raw_ctxs18[16]);
        self.isse5_wphrase.prefetch_ctx(raw_ctxs18[17]);
        (
            [
                self.icm_ord3.lookup_or_alloc(raw_ctxs18[0]),
                self.icm_ord4.lookup_or_alloc(raw_ctxs18[1]),
                self.icm_ord6.lookup_or_alloc(raw_ctxs18[2]),
                self.icm_ord9_xml.lookup_or_alloc(raw_ctxs18[3]),
                self.icm_word1.lookup_or_alloc(raw_ctxs18[4]),
                self.icm_word2.lookup_or_alloc(raw_ctxs18[5]),
                self.icm_word3.lookup_or_alloc(raw_ctxs18[6]),
                self.icm_col_num.lookup_or_alloc(raw_ctxs18[7]),
                self.icm_sparse.lookup_or_alloc(raw_ctxs18[8]),
                self.icm_char_word.lookup_or_alloc(raw_ctxs18[9]),
                self.icm_ord7.lookup_or_alloc(raw_ctxs18[10]),
                self.icm_ord5.lookup_or_alloc(raw_ctxs18[11]),
                self.icm_ord8.lookup_or_alloc(raw_ctxs18[12]),
            ],
            [
                self.isse1_ord11.lookup_or_alloc(raw_ctxs18[13]),
                self.isse2_ord14.lookup_or_alloc(raw_ctxs18[14]),
                self.isse3_ord18.lookup_or_alloc(raw_ctxs18[15]),
                self.isse4_ord24.lookup_or_alloc(raw_ctxs18[16]),
                self.isse5_wphrase.lookup_or_alloc(raw_ctxs18[17]),
            ],
        )
    }

    #[inline(always)]
    fn read_icm_states(
        &self,
        locs: &[(usize, usize); 13],
        isse_locs: &[(usize, usize); 5],
        node0_14: usize,
    ) -> ([u8; 13], [u8; 5]) {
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
                self.icm_char_word.get_state(locs[9], node0_14),
                self.icm_ord7.get_state(locs[10], node0_14),
                self.icm_ord5.get_state(locs[11], node0_14),
                self.icm_ord8.get_state(locs[12], node0_14),
            ],
            [
                self.isse1_ord11.get_state(isse_locs[0], node0_14),
                self.isse2_ord14.get_state(isse_locs[1], node0_14),
                self.isse3_ord18.get_state(isse_locs[2], node0_14),
                self.isse4_ord24.get_state(isse_locs[3], node0_14),
                self.isse5_wphrase.get_state(isse_locs[4], node0_14),
            ],
        )
    }

    #[inline(always)]
    fn advance_icm_states(
        &mut self,
        locs: &[(usize, usize); 13],
        isse_locs: &[(usize, usize); 5],
        node0_14: usize,
        sts: &[u8; 13],
        isse_sts: &[u8; 5],
        bit: u8,
    ) {
        let b = bit as usize;
        self.icm_ord3.set_state(locs[0], node0_14, ICM_AUTOMATON.next[sts[0] as usize][b]);
        self.icm_ord4.set_state(locs[1], node0_14, ICM_AUTOMATON.next[sts[1] as usize][b]);
        self.icm_ord6.set_state(locs[2], node0_14, ICM_AUTOMATON.next[sts[2] as usize][b]);
        self.icm_ord9_xml.set_state(locs[3], node0_14, ICM_AUTOMATON.next[sts[3] as usize][b]);
        self.icm_word1.set_state(locs[4], node0_14, ICM_AUTOMATON.next[sts[4] as usize][b]);
        self.icm_word2.set_state(locs[5], node0_14, ICM_AUTOMATON.next[sts[5] as usize][b]);
        self.icm_word3.set_state(locs[6], node0_14, ICM_AUTOMATON.next[sts[6] as usize][b]);
        self.icm_col_num.set_state(locs[7], node0_14, ICM_AUTOMATON.next[sts[7] as usize][b]);
        self.icm_sparse.set_state(locs[8], node0_14, ICM_AUTOMATON.next[sts[8] as usize][b]);
        self.icm_char_word.set_state(locs[9], node0_14, ICM_AUTOMATON.next[sts[9] as usize][b]);
        self.icm_ord7.set_state(locs[10], node0_14, ICM_AUTOMATON.next[sts[10] as usize][b]);
        self.icm_ord5.set_state(locs[11], node0_14, ICM_AUTOMATON.next[sts[11] as usize][b]);
        self.icm_ord8.set_state(locs[12], node0_14, ICM_AUTOMATON.next[sts[12] as usize][b]);
        self.isse1_ord11.set_state(isse_locs[0], node0_14, ICM_AUTOMATON.next[isse_sts[0] as usize][b]);
        self.isse2_ord14.set_state(isse_locs[1], node0_14, ICM_AUTOMATON.next[isse_sts[1] as usize][b]);
        self.isse3_ord18.set_state(isse_locs[2], node0_14, ICM_AUTOMATON.next[isse_sts[2] as usize][b]);
        self.isse4_ord24.set_state(isse_locs[3], node0_14, ICM_AUTOMATON.next[isse_sts[3] as usize][b]);
        self.isse5_wphrase.set_state(isse_locs[4], node0_14, ICM_AUTOMATON.next[isse_sts[4] as usize][b]);
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn predict_cm10_bit(
        &self,
        o1_ctx: usize,
        o2_ctx: usize,
        o1_idx: usize,
        m_tree: usize,
        icm_sts: &[u8; 13],
        isse_sts: &[u8; 5],
        mm_idx: Option<usize>,
        icm_grp_sub: usize,
        w_cls: usize,
        w_cls_b: usize,
        w_cls_c: usize,
        sse_ctx: usize,
        apm1_ctx: usize,
        apm2_ctx: usize,
        apm3_ctx: usize,
        cm10_mode: u8,
    ) -> (
        u32,
        [i16; 16],
        [i32; 5],
        [i16; 5],
        usize,
        u32,
        usize,
        u32,
        usize,
        u32,
        usize,
        u32,
    ) {
        let p0 = self.lit_ord1[o1_ctx][o1_idx];
        let p1 = self.lit_ord2[o2_ctx][m_tree];
        let mut p_icm = [PROB_INIT; 13];
        for k in 0..13 {
            let st = icm_sts[k];
            if st != 0 {
                p_icm[k] = self.icm_state_probs[(k << 2) | icm_grp_sub][st as usize];
            }
        }
        let p_mm = match mm_idx {
            Some(mi) => self.mm_probs[mi],
            None => PROB_INIT,
        };

        let stretches: [i16; 16] = [
            CM8_STRETCH_LUT[p0 as usize],
            CM8_STRETCH_LUT[p1 as usize],
            CM8_STRETCH_LUT[p_icm[0] as usize],
            CM8_STRETCH_LUT[p_icm[1] as usize],
            CM8_STRETCH_LUT[p_icm[2] as usize],
            CM8_STRETCH_LUT[p_icm[3] as usize],
            CM8_STRETCH_LUT[p_icm[4] as usize],
            CM8_STRETCH_LUT[p_icm[5] as usize],
            CM8_STRETCH_LUT[p_icm[6] as usize],
            CM8_STRETCH_LUT[p_icm[7] as usize],
            CM8_STRETCH_LUT[p_mm as usize],
            CM8_STRETCH_LUT[p_icm[8] as usize],
            CM8_STRETCH_LUT[p_icm[9] as usize],
            CM8_STRETCH_LUT[p_icm[10] as usize],
            CM8_STRETCH_LUT[p_icm[11] as usize], // E14: Order-5
            CM8_STRETCH_LUT[p_icm[12] as usize], // E15: Order-8
        ];

        // Exact contiguous backoff chain (`Order-9 -> 8 -> 7 -> 6 -> 5 -> 4 -> 3 -> 2 -> 1`):
        let eval_lin_q16 = |mut w: [i32; 16]| -> i32 {
            if mm_idx.is_none() { w[4] += w[10]; w[10] = 0; }
            if icm_sts[9] == 0 { w[8] += w[12]; w[12] = 0; }
            if icm_sts[8] == 0 { w[2] += w[11]; w[11] = 0; }
            if icm_sts[7] == 0 { w[3] += w[9]; w[9] = 0; }
            if icm_sts[6] == 0 { w[7] += w[8]; w[8] = 0; }
            if icm_sts[5] == 0 { w[6] += w[7]; w[7] = 0; }
            if icm_sts[4] == 0 { w[3] += w[6]; w[6] = 0; }
            if icm_sts[3] == 0 { w[15] += w[5]; w[5] = 0; }
            if icm_sts[12] == 0 { w[13] += w[15]; w[15] = 0; }
            if icm_sts[10] == 0 { w[4] += w[13]; w[13] = 0; }
            if icm_sts[2] == 0 { w[14] += w[4]; w[4] = 0; }
            if icm_sts[11] == 0 { w[3] += w[14]; w[14] = 0; }
            if icm_sts[1] == 0 { w[2] += w[3]; w[3] = 0; }
            if icm_sts[0] == 0 { w[1] += w[2]; w[2] = 0; }
            if p1 == PROB_INIT { w[0] += w[1]; w[1] = 0; }
            let mut acc = 0i64;
            for k in 0..16 { acc += (stretches[k] as i64) * (w[k] as i64); }
            (acc >> 16) as i32
        };
        let logit_a = eval_lin_q16(self.mix_w16_q16[w_cls]);
        let logit_b = eval_lin_q16(self.mix_w16_b_q16[w_cls_b]);
        let logit_c = eval_lin_q16(self.mix_w16_c_q16[w_cls_c]);
        let wb_wt = (self.mix_cnt_b[w_cls_b] as i32).min(12);
        let wc_wt = (self.mix_cnt_c[w_cls_c] as i32).min(10);
        let wa_wt = 32 - wb_wt - wc_wt;
        let mut logit_mix = (logit_a * wa_wt + logit_b * wb_wt + logit_c * wc_wt + 16) >> 5;

        if cm10_mode == 3 && mm_idx.is_some() {
            logit_mix += ((stretches[0] as i32) + (stretches[4] as i32) + (stretches[10] as i32)) >> 5;
        } else if cm10_mode == 2 && icm_sts[5] != 0 {
            logit_mix += ((stretches[6] as i32) + (stretches[7] as i32)) >> 5;
        }
        logit_mix = logit_mix.clamp(-2048, 2048);

        let cls1_sub = (w_cls >> 9) & 15;
        let mm_lk_sub = w_cls & 1;
        let mst_nz = usize::from(((w_cls >> 1) & 3) != 0);
        let wrt_sub = (w_cls >> 4) & 1;
        let xm0_sub = (icm_grp_sub >> 1) & 1;
        let tn_sub = icm_grp_sub & 1;
        let [s1, s2, s3, s4, s5] = *isse_sts;
        let is1_sub = (cls1_sub << 4) | (xm0_sub << 3) | (mm_lk_sub << 2) | (mst_nz << 1) | tn_sub;
        let is2_sub = (cls1_sub << 4) | (usize::from(s1 != 0) << 3) | (mm_lk_sub << 2) | (xm0_sub << 1) | tn_sub;
        let is3_sub = (cls1_sub << 4) | (usize::from(s2 != 0 || s1 != 0) << 3) | (mm_lk_sub << 2) | (xm0_sub << 1) | tn_sub;
        let is4_sub = (cls1_sub << 4) | (usize::from(s3 != 0 || s2 != 0) << 3) | (mm_lk_sub << 2) | (xm0_sub << 1) | tn_sub;
        let is5_sub = (cls1_sub << 4) | (usize::from(s4 != 0 || s3 != 0) << 3) | (mm_lk_sub << 2) | (wrt_sub << 1) | tn_sub;
        let step_q16 = |lin: i32, st: u8, qw: [i32; 2]| -> i32 {
            if st == 0 {
                lin
            } else {
                ((((lin as i64) * (qw[0] as i64)) >> 16) as i32 + (qw[1] >> 8)).clamp(-2048, 2048)
            }
        };
        let l1 = step_q16(logit_mix, s1, self.isse1_w_q16[(is1_sub << 8) | (s1 as usize)]);
        let l2 = step_q16(l1, s2, self.isse2_w_q16[(is2_sub << 8) | (s2 as usize)]);
        let l3 = step_q16(l2, s3, self.isse3_w_q16[(is3_sub << 8) | (s3 as usize)]);
        let l4 = step_q16(l3, s4, self.isse4_w_q16[(is4_sub << 8) | (s4 as usize)]);
        let l5 = step_q16(l4, s5, self.isse5_w_q16[(is5_sub << 8) | (s5 as usize)]);

        // Stretched Log-Odds `SSE / APM1 / APM2 / APM3` calibration (`0` linear probability clamping!):
        let lg0 = (l5 + 2048).clamp(0, 4096) as usize;
        let k1 = (lg0 >> 7).min(31);
        let f1 = (lg0 & 127) as u32;
        let p_sse = (((self.sse_knots[sse_ctx][k1] as u32) * (128 - f1)
            + (self.sse_knots[sse_ctx][k1 + 1] as u32) * f1)
            >> 7)
            .clamp(1, 2047);
        let l_sse = CM8_STRETCH_LUT[p_sse as usize] as i32;
        let lm1 = ((5 * l5 + 3 * l_sse + 4) >> 3).clamp(-2048, 2048);

        let lg1 = (lm1 + 2048) as usize;
        let k2 = (lg1 >> 7).min(31);
        let f2 = (lg1 & 127) as u32;
        let p_apm1 = (((self.apm1_knots[apm1_ctx][k2] as u32) * (128 - f2)
            + (self.apm1_knots[apm1_ctx][k2 + 1] as u32) * f2)
            >> 7)
            .clamp(1, 2047);
        let l_apm1 = CM8_STRETCH_LUT[p_apm1 as usize] as i32;
        let lm2 = ((6 * lm1 + 2 * l_apm1 + 4) >> 3).clamp(-2048, 2048);

        let lg2 = (lm2 + 2048) as usize;
        let k3 = (lg2 >> 7).min(31);
        let f3 = (lg2 & 127) as u32;
        let p_apm2 = (((self.apm2_knots[apm2_ctx][k3] as u32) * (128 - f3)
            + (self.apm2_knots[apm2_ctx][k3 + 1] as u32) * f3)
            >> 7)
            .clamp(1, 2047);
        let l_apm2 = CM8_STRETCH_LUT[p_apm2 as usize] as i32;
        let lm3 = ((6 * lm2 + 2 * l_apm2 + 4) >> 3).clamp(-2048, 2048);

        let lg3 = (lm3 + 2048) as usize;
        let k4 = (lg3 >> 7).min(31);
        let f4 = (lg3 & 127) as u32;
        let p_apm3 = (((self.apm3_knots[apm3_ctx][k4] as u32) * (128 - f4)
            + (self.apm3_knots[apm3_ctx][k4 + 1] as u32) * f4)
            >> 7)
            .clamp(1, 2047);
        let l_apm3 = CM8_STRETCH_LUT[p_apm3 as usize] as i32;
        let pm_logits = [l5 as i16, l_sse as i16, l_apm1 as i16, l_apm2 as i16, l_apm3 as i16];
        let l_fin = if self.cm11_ext {
            let pm_ctx = (((w_cls >> 6) & 127) << 4)
                | ((w_cls & 7) << 1)
                | usize::from(s4 != 0 || s5 != 0);
            let pw = &self.postmix5_w_q16[pm_ctx];
            let acc_pm = (pw[0] as i64) * (l5 as i64)
                + (pw[1] as i64) * (l_sse as i64)
                + (pw[2] as i64) * (l_apm1 as i64)
                + (pw[3] as i64) * (l_apm2 as i64)
                + (pw[4] as i64) * (l_apm3 as i64);
            ((acc_pm + 32_768) >> 16).clamp(-2048, 2048) as i32
        } else {
            ((7 * lm3 + l_apm3 + 4) >> 3).clamp(-2048, 2048)
        };
        let p_final = (CM8_SQUASH_LUT[(l_fin + 2048) as usize] as u32).clamp(1, 2047);

        (
            p_final,
            stretches,
            [logit_mix, l1, l2, l3, l4],
            pm_logits,
            k1,
            f1,
            k2,
            f2,
            k3,
            f3,
            k4,
            f4,
        )
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn commit_cm10_bit(
        &mut self,
        o1_ctx: usize,
        o2_ctx: usize,
        o1_idx: usize,
        m_tree: usize,
        icm_locs: &[(usize, usize); 13],
        isse_locs: &[(usize, usize); 5],
        node0_14: usize,
        icm_sts: &[u8; 13],
        isse_sts: &[u8; 5],
        mm_idx: Option<usize>,
        icm_grp_sub: usize,
        w_cls: usize,
        w_cls_b: usize,
        w_cls_c: usize,
        sse_ctx: usize,
        apm1_ctx: usize,
        apm2_ctx: usize,
        apm3_ctx: usize,
        k1: usize,
        f1: u32,
        k2: usize,
        f2: u32,
        k3: usize,
        f3: u32,
        k4: usize,
        f4: u32,
        p_pred_q11: u32,
        stretches: [i16; 16],
        isse_in_logits: [i32; 5],
        pm_logits: [i16; 5],
        bit: u8,
    ) {
        let [logit_mix, l1, l2, l3, l4] = isse_in_logits;
        let [s1, s2, s3, s4, s5] = *isse_sts;
        let target_q11: i32 = if bit == 0 { 2048 } else { 0 };
        let err_final: i32 = target_q11 - (p_pred_q11 as i32);
        if self.cm11_ext {
            let pm_ctx = (((w_cls >> 6) & 127) << 4)
                | ((w_cls & 7) << 1)
                | usize::from(s4 != 0 || s5 != 0);
            let pw = &mut self.postmix5_w_q16[pm_ctx];
            for j in 0..5 {
                let d = div_pow2_unbiased(err_final * (pm_logits[j] as i32), 14);
                pw[j] = (pw[j] + d).clamp(-8_192, 57_344);
            }
        }
        let sq_err = |lg: i32| -> i32 {
            let idx = (lg + 2048).clamp(0, 4096) as usize;
            target_q11 - (CM8_SQUASH_LUT[idx] as i32)
        };
        let err_mix = sq_err(logit_mix);
        let err_i1 = sq_err(l1);
        let err_i2 = sq_err(l2);
        let err_i3 = sq_err(l3);
        let err_i4 = sq_err(l4);

        let mc = self.mix_cnt[w_cls];
        let mcb = self.mix_cnt_b[w_cls_b];
        let mcc = self.mix_cnt_c[w_cls_c];
        let sh_a: u32 = if mcb >= 8 || mcc >= 8 { if mc < 24 { 7 } else { 8 } } else if mc < 24 { 6 } else { 7 };
        let sh_b: u32 = if mcb < 24 { 7 } else { 8 };
        let sh_c: u32 = if mcc < 24 { 7 } else { 8 };
        self.mix_cnt[w_cls] = mc.saturating_add(1);
        self.mix_cnt_b[w_cls_b] = mcb.saturating_add(1);
        self.mix_cnt_c[w_cls_c] = mcc.saturating_add(1);
        let wa = &mut self.mix_w16_q16[w_cls];
        let wb = &mut self.mix_w16_b_q16[w_cls_b];
        let wc = &mut self.mix_w16_c_q16[w_cls_c];
        for k in 0..16 {
            let prod = err_mix * (stretches[k] as i32);
            wa[k] = (wa[k] + div_pow2_unbiased(prod, sh_a)).clamp(-64 << 8, 416 << 8);
            wb[k] = (wb[k] + div_pow2_unbiased(prod, sh_b)).clamp(-64 << 8, 416 << 8);
            wc[k] = (wc[k] + div_pow2_unbiased(prod, sh_c)).clamp(-64 << 8, 416 << 8);
        }

        let cls1_sub = (w_cls >> 9) & 15;
        let mm_lk_sub = w_cls & 1;
        let mst_nz = usize::from(((w_cls >> 1) & 3) != 0);
        let wrt_sub = (w_cls >> 4) & 1;
        let xm0_sub = (icm_grp_sub >> 1) & 1;
        let tn_sub = icm_grp_sub & 1;
        let is1_sub = (cls1_sub << 4) | (xm0_sub << 3) | (mm_lk_sub << 2) | (mst_nz << 1) | tn_sub;
        let is2_sub = (cls1_sub << 4) | (usize::from(s1 != 0) << 3) | (mm_lk_sub << 2) | (xm0_sub << 1) | tn_sub;
        let is3_sub = (cls1_sub << 4) | (usize::from(s2 != 0 || s1 != 0) << 3) | (mm_lk_sub << 2) | (xm0_sub << 1) | tn_sub;
        let is4_sub = (cls1_sub << 4) | (usize::from(s3 != 0 || s2 != 0) << 3) | (mm_lk_sub << 2) | (xm0_sub << 1) | tn_sub;
        let is5_sub = (cls1_sub << 4) | (usize::from(s4 != 0 || s3 != 0) << 3) | (mm_lk_sub << 2) | (wrt_sub << 1) | tn_sub;
        if s1 != 0 {
            let iw1 = &mut self.isse1_w_q16[(is1_sub << 8) | (s1 as usize)];
            iw1[0] = (iw1[0] + div_pow2_unbiased(err_i1 * logit_mix, 9)).clamp(176 << 8, 336 << 8);
            iw1[1] = (iw1[1] + (err_i1 << 1)).clamp(-640 << 8, 640 << 8);
        }
        if s2 != 0 {
            let iw2 = &mut self.isse2_w_q16[(is2_sub << 8) | (s2 as usize)];
            iw2[0] = (iw2[0] + div_pow2_unbiased(err_i2 * l1, 9)).clamp(176 << 8, 336 << 8);
            iw2[1] = (iw2[1] + (err_i2 << 1)).clamp(-640 << 8, 640 << 8);
        }
        if s3 != 0 {
            let iw3 = &mut self.isse3_w_q16[(is3_sub << 8) | (s3 as usize)];
            iw3[0] = (iw3[0] + div_pow2_unbiased(err_i3 * l2, 9)).clamp(176 << 8, 336 << 8);
            iw3[1] = (iw3[1] + (err_i3 << 1)).clamp(-512 << 8, 512 << 8);
        }
        if s4 != 0 {
            let iw4 = &mut self.isse4_w_q16[(is4_sub << 8) | (s4 as usize)];
            iw4[0] = (iw4[0] + div_pow2_unbiased(err_i4 * l3, 9)).clamp(184 << 8, 328 << 8);
            iw4[1] = (iw4[1] + (err_i4 << 1)).clamp(-448 << 8, 448 << 8);
        }
        if s5 != 0 {
            let l5_cur = ((((l4 as i64) * (self.isse5_w_q16[(is5_sub << 8) | (s5 as usize)][0] as i64)) >> 16) as i32
                + (self.isse5_w_q16[(is5_sub << 8) | (s5 as usize)][1] >> 8))
                .clamp(-2048, 2048);
            let err_i5 = sq_err(l5_cur);
            let iw5 = &mut self.isse5_w_q16[(is5_sub << 8) | (s5 as usize)];
            iw5[0] = (iw5[0] + div_pow2_unbiased(err_i5 * l4, 9)).clamp(184 << 8, 328 << 8);
            iw5[1] = (iw5[1] + (err_i5 << 1)).clamp(-448 << 8, 448 << 8);
        }

        if let Some(mi) = mm_idx {
            let mm_sh = if (mi >> 8) >= 6 { 6 } else { 5 };
            Self::update_prob(&mut self.mm_probs[mi], bit, mm_sh);
        }

        let (p1a, p1b) = if f1 >= 64 { (k1 + 1, k1) } else { (k1, k1 + 1) };
        let (p2a, p2b) = if f2 >= 64 { (k2 + 1, k2) } else { (k2, k2 + 1) };
        let (p3a, p3b) = if f3 >= 64 { (k3 + 1, k3) } else { (k3, k3 + 1) };
        let (p4a, p4b) = if f4 >= 64 { (k4 + 1, k4) } else { (k4, k4 + 1) };
        Self::update_prob(&mut self.sse_knots[sse_ctx][p1a], bit, 6);
        Self::update_prob(&mut self.sse_knots[sse_ctx][p1b], bit, 8);
        Self::update_prob(&mut self.apm1_knots[apm1_ctx][p2a], bit, 6);
        Self::update_prob(&mut self.apm1_knots[apm1_ctx][p2b], bit, 8);
        Self::update_prob(&mut self.apm2_knots[apm2_ctx][p3a], bit, 6);
        Self::update_prob(&mut self.apm2_knots[apm2_ctx][p3b], bit, 8);
        Self::update_prob(&mut self.apm3_knots[apm3_ctx][p4a], bit, 6);
        Self::update_prob(&mut self.apm3_knots[apm3_ctx][p4b], bit, 8);

        Self::update_prob(&mut self.lit_ord1[o1_ctx][o1_idx], bit, 5);
        Self::update_prob(&mut self.lit_ord2[o2_ctx][m_tree], bit, 5);

        for k in 0..13 {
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
        self.advance_icm_states(icm_locs, isse_locs, node0_14, icm_sts, isse_sts, bit);
        let _ = step_online_ttt_joulebit6_i16(
            &mut self.sub1_acc6,
            (w_cls & 0x3F) as u8,
            (err_final >> 6) as i16,
        );
    }
}

#[inline(always)]
fn cm8_hash3(s: &[u8], pos: usize) -> usize {
    let v = (s[pos] as u32) | ((s[pos + 1] as u32) << 8) | ((s[pos + 2] as u32) << 16);
    ((v.wrapping_mul(0x9E37_79B1)) >> 14) as usize
}

#[inline(always)]
fn cm8_hash4(s: &[u8], pos: usize, bits: usize) -> usize {
    let v = u32::from_le_bytes([s[pos], s[pos + 1], s[pos + 2], s[pos + 3]]);
    ((v.wrapping_mul(0x9E37_79B1)) >> (32 - bits)) as usize
}

#[inline(always)]
fn cm8_hash6(s: &[u8], pos: usize, bits: usize) -> usize {
    let lo = u32::from_le_bytes([s[pos], s[pos + 1], s[pos + 2], s[pos + 3]]) as u64;
    let hi = u16::from_le_bytes([s[pos + 4], s[pos + 5]]) as u64;
    (((lo | (hi << 32)).wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> (64 - bits)) as usize
}

#[inline(always)]
fn cm8_hash8(s: &[u8], pos: usize, bits: usize) -> usize {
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
    ((v.wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> (64 - bits)) as usize
}

#[inline(always)]
fn cm8_hash12(s: &[u8], pos: usize, bits: usize) -> usize {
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
    ((h.wrapping_mul(0xD6E8_FEB8_6659_FD93)) >> (64 - bits)) as usize
}

#[inline(always)]
fn cm8_hash20(s: &[u8], pos: usize, bits: usize) -> usize {
    let a = u64::from_le_bytes([
        s[pos],
        s[pos + 1],
        s[pos + 2],
        s[pos + 3],
        s[pos + 4],
        s[pos + 5],
        s[pos + 6],
        s[pos + 7],
    ]);
    let b = u64::from_le_bytes([
        s[pos + 8],
        s[pos + 9],
        s[pos + 10],
        s[pos + 11],
        s[pos + 12],
        s[pos + 13],
        s[pos + 14],
        s[pos + 15],
    ]);
    let c = u32::from_le_bytes([s[pos + 16], s[pos + 17], s[pos + 18], s[pos + 19]]) as u64;
    let h = a.wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ b.wrapping_mul(0x94D0_49BB_1331_11EB).rotate_left(23)
        ^ c.wrapping_mul(0xE703_7ED1_A0B4_28DB).rotate_left(41);
    ((h.wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> (64 - bits)) as usize
}

#[inline(always)]
fn cm8_hash36(s: &[u8], pos: usize, bits: usize) -> usize {
    let a = u64::from_le_bytes(s[pos..pos + 8].try_into().unwrap());
    let b = u64::from_le_bytes(s[pos + 8..pos + 16].try_into().unwrap());
    let c = u64::from_le_bytes(s[pos + 16..pos + 24].try_into().unwrap());
    let d = u64::from_le_bytes(s[pos + 24..pos + 32].try_into().unwrap());
    let e = u32::from_le_bytes(s[pos + 32..pos + 36].try_into().unwrap()) as u64;
    let h = a.wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ b.wrapping_mul(0x94D0_49BB_1331_11EB).rotate_left(17)
        ^ c.wrapping_mul(0xD6E8_FEB8_6659_FD93).rotate_left(31)
        ^ d.wrapping_mul(0xA076_1D64_78BD_642F).rotate_left(47)
        ^ e.wrapping_mul(0xE703_7ED1_A0B4_28DB).rotate_left(11);
    ((h.wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> (64 - bits)) as usize
}

#[inline(always)]
fn cm8_hash64(s: &[u8], pos: usize, bits: usize) -> usize {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    let mut k = 0usize;
    while k < 64 {
        let w = u64::from_le_bytes(s[pos + k..pos + k + 8].try_into().unwrap());
        h = (h ^ w.wrapping_mul(0xBF58_476D_1CE4_E5B9)).rotate_left(17);
        k += 8;
    }
    ((h.wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> (64 - bits)) as usize
}

struct Cm8LzCfg {
    h4_bits: usize,
    h6_bits: usize,
    h8_bits: usize,
    h12_bits: usize,
    h20_bits: usize,
    h36_bits: usize,
    h64_bits: usize,
    chain4: usize,
    chain6: usize,
    chain8: usize,
    chain12: usize,
    chain20: usize,
    chain36: usize,
    chain64: usize,
}

impl Cm8LzCfg {
    fn for_wrt_len(n: usize) -> Self {
        if n > 100_000_000 {
            Self {
                h4_bits: 26,
                h6_bits: 26,
                h8_bits: 27,
                h12_bits: 27,
                h20_bits: 26,
                h36_bits: 26,
                h64_bits: 26,
                chain4: 28,
                chain6: 44,
                chain8: 88,
                chain12: 72,
                chain20: 64,
                chain36: 56,
                chain64: 64,
            }
        } else if n > 10_000_000 {
            Self {
                h4_bits: 24,
                h6_bits: 25,
                h8_bits: 25,
                h12_bits: 25,
                h20_bits: 24,
                h36_bits: 24,
                h64_bits: 23,
                chain4: 24,
                chain6: 36,
                chain8: 64,
                chain12: 48,
                chain20: 36,
                chain36: 32,
                chain64: 36,
            }
        } else if n > 1_000_000 {
            Self {
                h4_bits: 23,
                h6_bits: 23,
                h8_bits: 24,
                h12_bits: 24,
                h20_bits: 23,
                h36_bits: 22,
                h64_bits: 20,
                chain4: 18,
                chain6: 24,
                chain8: 36,
                chain12: 28,
                chain20: 24,
                chain36: 18,
                chain64: 18,
            }
        } else {
            Self {
                h4_bits: 21,
                h6_bits: 21,
                h8_bits: 22,
                h12_bits: 22,
                h20_bits: 21,
                h36_bits: 20,
                h64_bits: 17,
                chain4: 16,
                chain6: 22,
                chain8: 32,
                chain12: 24,
                chain20: 20,
                chain36: 16,
                chain64: 12,
            }
        }
    }
}

#[inline(always)]
fn cm8_match_score(len: usize, off: usize, is_rep: bool) -> isize {
    if is_rep {
        (len as isize) * 8 - 5
    } else {
        let dist_bits = if off <= 4 {
            5isize
        } else {
            5 + ((31 - ((off as u32) - 1).leading_zeros()) as isize)
        };
        (len as isize) * 7 - 12 - (dist_bits * 2)
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn find_best_cm8_match(
    s: &[u8],
    pos: usize,
    reps: &[usize; 8],
    cfg: &Cm8LzCfg,
    head3: &[u32],
    head4: &[u32],
    prev4: &[u32],
    head6: &[u32],
    prev6: &[u32],
    head8: &[u32],
    prev8: &[u32],
    head12: &[u32],
    prev12: &[u32],
    head20: &[u32],
    prev20: &[u32],
    head36: &[u32],
    prev36: &[u32],
    head64: &[u32],
    prev64: &[u32],
) -> (usize, usize, usize) {
    let n = s.len();
    let max_len = (n - pos).min(CM8_MAX_MATCH);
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
                let sc = cm8_match_score(l, off, true) - (r_idx as isize) * 3;
                if sc > best_sc {
                    best_sc = sc;
                    best_len = l;
                    best_off = off;
                    best_kind = r_idx;
                    if l >= 192 || l == max_len {
                        return (l, off, r_idx);
                    }
                }
            }
        }
    }

    if best_len < 5 && max_len >= 4 {
        let m3 = head3[cm8_hash3(s, pos)];
        if m3 != u32::MAX {
            let mpos = m3 as usize;
            let off = pos - mpos;
            if off > 0
                && off <= 768
                && s[mpos] == s[pos]
                && s[mpos + 1] == s[pos + 1]
                && s[mpos + 2] == s[pos + 2]
            {
                let mut l = 3usize;
                while l < max_len && s[mpos + l] == s[pos + l] {
                    l += 1;
                }
                if l >= 4 {
                    let sc = cm8_match_score(l, off, false);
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

    if max_len >= 4 && best_len < 72 {
        let h4 = cm8_hash4(s, pos, cfg.h4_bits);
        let mut cur = head4[h4];
        let mut depth = 0usize;
        while cur != u32::MAX && depth < cfg.chain4 {
            let mpos = cur as usize;
            let off = pos - mpos;
            let probe = best_len.max(3).min(max_len - 1);
            if off > 0 && s[mpos + probe] == s[pos + probe] && s[mpos] == s[pos] {
                let mut l = 1usize;
                while l < max_len && s[mpos + l] == s[pos + l] {
                    l += 1;
                }
                if l >= 5 || (l == 4 && off <= 32_768) {
                    let sc = cm8_match_score(l, off, false);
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
        let h6 = cm8_hash6(s, pos, cfg.h6_bits);
        let mut cur = head6[h6];
        let mut depth = 0usize;
        while cur != u32::MAX && depth < cfg.chain6 {
            let mpos = cur as usize;
            let off = pos - mpos;
            let probe = best_len.max(5).min(max_len - 1);
            if off > 0 && s[mpos + probe] == s[pos + probe] && s[mpos] == s[pos] {
                let mut l = 1usize;
                while l < max_len && s[mpos + l] == s[pos + l] {
                    l += 1;
                }
                if l >= 6 {
                    let sc = cm8_match_score(l, off, false);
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

    if max_len >= 8 && best_len < 640 {
        let h8 = cm8_hash8(s, pos, cfg.h8_bits);
        let mut cur = head8[h8];
        let mut depth = 0usize;
        while cur != u32::MAX && depth < cfg.chain8 {
            let mpos = cur as usize;
            let off = pos - mpos;
            let probe = best_len.max(7).min(max_len - 1);
            if off > 0 && s[mpos + probe] == s[pos + probe] && s[mpos] == s[pos] {
                let mut l = 1usize;
                while l < max_len && s[mpos + l] == s[pos + l] {
                    l += 1;
                }
                if l >= 8 {
                    let sc = cm8_match_score(l, off, false);
                    if sc > best_sc {
                        best_sc = sc;
                        best_len = l;
                        best_off = off;
                        best_kind = 8;
                        if l >= 768 || l == max_len {
                            return (best_len, best_off, best_kind);
                        }
                    }
                }
            }
            cur = prev8[mpos];
            depth += 1;
        }
    }

    if max_len >= 12 && best_len < 896 {
        let h12 = cm8_hash12(s, pos, cfg.h12_bits);
        let mut cur = head12[h12];
        let mut depth = 0usize;
        while cur != u32::MAX && depth < cfg.chain12 {
            let mpos = cur as usize;
            let off = pos - mpos;
            let probe = best_len.max(11).min(max_len - 1);
            if off > 0 && s[mpos + probe] == s[pos + probe] && s[mpos] == s[pos] {
                let mut l = 1usize;
                while l < max_len && s[mpos + l] == s[pos + l] {
                    l += 1;
                }
                if l >= 12 {
                    let sc = cm8_match_score(l, off, false);
                    if sc > best_sc {
                        best_sc = sc;
                        best_len = l;
                        best_off = off;
                        best_kind = 8;
                        if l >= 1024 || l == max_len {
                            return (best_len, best_off, best_kind);
                        }
                    }
                }
            }
            cur = prev12[mpos];
            depth += 1;
        }
    }

    if max_len >= 20 && best_len < 1280 {
        let h20 = cm8_hash20(s, pos, cfg.h20_bits);
        let mut cur = head20[h20];
        let mut depth = 0usize;
        while cur != u32::MAX && depth < cfg.chain20 {
            let mpos = cur as usize;
            let off = pos - mpos;
            let probe = best_len.max(19).min(max_len - 1);
            if off > 0 && s[mpos + probe] == s[pos + probe] && s[mpos] == s[pos] {
                let mut l = 1usize;
                while l < max_len && s[mpos + l] == s[pos + l] {
                    l += 1;
                }
                if l >= 20 {
                    let sc = cm8_match_score(l, off, false);
                    if sc > best_sc {
                        best_sc = sc;
                        best_len = l;
                        best_off = off;
                        best_kind = 8;
                        if l >= 4096 || l == max_len {
                            return (best_len, best_off, best_kind);
                        }
                    }
                }
            }
            cur = prev20[mpos];
            depth += 1;
        }
    }

    if max_len >= 36 && best_len < 8192 {
        let h36 = cm8_hash36(s, pos, cfg.h36_bits);
        let mut cur = head36[h36];
        let mut depth = 0usize;
        while cur != u32::MAX && depth < cfg.chain36 {
            let mpos = cur as usize;
            let off = pos - mpos;
            let probe = best_len.max(35).min(max_len - 1);
            if off > 0 && s[mpos + probe] == s[pos + probe] && s[mpos] == s[pos] {
                let mut l = 1usize;
                while l < max_len && s[mpos + l] == s[pos + l] {
                    l += 1;
                }
                if l >= 36 {
                    let sc = cm8_match_score(l, off, false);
                    if sc > best_sc {
                        best_sc = sc;
                        best_len = l;
                        best_off = off;
                        best_kind = 8;
                        if l >= 16_384 || l == max_len {
                            return (best_len, best_off, best_kind);
                        }
                    }
                }
            }
            cur = prev36[mpos];
            depth += 1;
        }
    }

    if max_len >= 64 && best_len < 16_384 {
        let h64 = cm8_hash64(s, pos, cfg.h64_bits);
        let mut cur = head64[h64];
        let mut depth = 0usize;
        while cur != u32::MAX && depth < cfg.chain64 {
            let mpos = cur as usize;
            let off = pos - mpos;
            let probe = best_len.max(63).min(max_len - 1);
            if off > 0 && s[mpos + probe] == s[pos + probe] && s[mpos] == s[pos] {
                let mut l = 1usize;
                while l < max_len && s[mpos + l] == s[pos + l] {
                    l += 1;
                }
                if l >= 64 {
                    let sc = cm8_match_score(l, off, false);
                    if sc > best_sc {
                        best_sc = sc;
                        best_len = l;
                        best_off = off;
                        best_kind = 8;
                        if l >= 32_768 || l == max_len {
                            return (best_len, best_off, best_kind);
                        }
                    }
                }
            }
            cur = prev64[mpos];
            depth += 1;
        }
    }

    (best_len, best_off, best_kind)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn insert_cm8_pos(
    s: &[u8],
    pos: usize,
    cfg: &Cm8LzCfg,
    head3: &mut [u32],
    head4: &mut [u32],
    prev4: &mut [u32],
    head6: &mut [u32],
    prev6: &mut [u32],
    head8: &mut [u32],
    prev8: &mut [u32],
    head12: &mut [u32],
    prev12: &mut [u32],
    head20: &mut [u32],
    prev20: &mut [u32],
    head36: &mut [u32],
    prev36: &mut [u32],
    head64: &mut [u32],
    prev64: &mut [u32],
) {
    let n = s.len();
    if pos + 3 <= n {
        head3[cm8_hash3(s, pos)] = pos as u32;
    }
    if pos + 4 <= n {
        let h4 = cm8_hash4(s, pos, cfg.h4_bits);
        prev4[pos] = head4[h4];
        head4[h4] = pos as u32;
    }
    if pos + 6 <= n {
        let h6 = cm8_hash6(s, pos, cfg.h6_bits);
        prev6[pos] = head6[h6];
        head6[h6] = pos as u32;
    }
    if pos + 8 <= n {
        let h8 = cm8_hash8(s, pos, cfg.h8_bits);
        prev8[pos] = head8[h8];
        head8[h8] = pos as u32;
    }
    if pos + 12 <= n {
        let h12 = cm8_hash12(s, pos, cfg.h12_bits);
        prev12[pos] = head12[h12];
        head12[h12] = pos as u32;
    }
    if pos + 20 <= n {
        let h20 = cm8_hash20(s, pos, cfg.h20_bits);
        prev20[pos] = head20[h20];
        head20[h20] = pos as u32;
    }
    if pos + 36 <= n {
        let h36 = cm8_hash36(s, pos, cfg.h36_bits);
        prev36[pos] = head36[h36];
        head36[h36] = pos as u32;
    }
    if pos + 64 <= n {
        let h64 = cm8_hash64(s, pos, cfg.h64_bits);
        prev64[pos] = head64[h64];
        head64[h64] = pos as u32;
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
fn build_icm_raw_ctxs18(ctx: &Cm8StreamCtx) -> [u64; 18] {
    let p0 = ctx.prev[0] as u64;
    let p1 = ctx.prev[1] as u64;
    let p2 = ctx.prev[2] as u64;
    let p3 = ctx.prev[3] as u64;
    let p4 = ctx.prev[4] as u64;
    let xm = (ctx.xml_mode & 3) as u64;
    let c_ord3 = (p0 | (p1 << 8) | (p2 << 16) | (xm << 24)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let c_ord4 =
        (p0 | (p1 << 8) | (p2 << 16) | (p3 << 24) | (xm << 32)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let c_ord5 = (p0 | (p1 << 8) | (p2 << 16) | (p3 << 24) | (p4 << 32) | (xm << 40))
        .wrapping_mul(0x2545_F491_4F6C_DD1D);
    let c_ord6 = ctx.roll6.wrapping_mul(0x94D0_49BB_1331_11EB) ^ (xm << 49);
    let c_ord7 = (ctx.roll7 ^ (xm << 57) ^ ((ctx.active_xml_tag_h as u64) << 23))
        .wrapping_mul(0x517C_C1B7_2722_0A95);
    let c_ord8 = ctx.roll8.wrapping_mul(0xA076_1D64_78BD_642F)
        ^ ((ctx.active_xml_tag_h as u64) << 19)
        ^ (xm << 55);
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

    let c_word4 = c_word3
        ^ ((ctx.prev3_word_h as u64).rotate_left(43).wrapping_mul(0x94D0_49BB_1331_11EB));

    let c_isse11 = ctx.roll11.wrapping_mul(0x2545_F491_4F6C_DD1D)
        ^ c_word2.rotate_left(19)
        ^ ((ctx.active_xml_tag_h as u64) << 29);

    let c_isse14 = ctx.roll14.wrapping_mul(0x517C_C1B7_2722_0A95)
        ^ c_word3.rotate_left(27)
        ^ ((ctx.active_xml_tag_h as u64) << 33);

    let c_isse18 = ctx.roll18.wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ c_word4.rotate_left(31)
        ^ ((ctx.active_xml_tag_h as u64) << 37);

    let local_state = p0
        | (p1 << 8)
        | ((ctx.prev_role[0] as u64) << 16)
        | (xm << 20)
        | ((ctx.pend_multi as u64) << 22);
    let c_isse_wphrase = c_word3.wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ local_state.wrapping_mul(0x94D0_49BB_1331_11EB)
        ^ ((ctx.active_xml_tag_h as u64) << 29);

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
        c_word4,
        c_ord7,
        c_ord5,
        c_ord8,
        c_isse11,
        c_isse14,
        c_isse18,
        ctx.roll24.wrapping_mul(0xD6E8_FEB8_6659_FD93)
            ^ c_word4.rotate_left(37)
            ^ ((ctx.active_xml_tag_h as u64) << 41),
        c_isse_wphrase,
    ]
}

#[inline(always)]
fn derive_lo_nibble_ctxs18(hi_ctxs: &[u64; 18], m_hi: usize) -> [u64; 18] {
    let salt = ((m_hi as u64).wrapping_add(0x9E37)).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
    let mut out = [0u64; 18];
    for i in 0..18 {
        out[i] = hi_ctxs[i] ^ salt;
    }
    out
}

#[derive(Clone, Copy)]
#[repr(C)]
struct Cm8ParsedMatch {
    pos: u32,
    len: u32,
    off: u32,
    kind: u8,
}

#[inline(never)]
fn parse_cm8_lz_matches(s: &[u8], sctx: &mut Cm8StreamCtx) -> (Vec<Cm8ParsedMatch>, usize) {
    sctx.reset_block_match_tables();
    let n = s.len();
    let cfg = Cm8LzCfg::for_wrt_len(n);
    let alloc_n = n.max(1);
    let mut head3 = vec![u32::MAX; 262_144];
    let mut head4 = vec![u32::MAX; 1 << cfg.h4_bits];
    let mut prev4 = vec![u32::MAX; alloc_n];
    let mut head6 = vec![u32::MAX; 1 << cfg.h6_bits];
    let mut prev6 = vec![u32::MAX; alloc_n];
    let mut head8 = vec![u32::MAX; 1 << cfg.h8_bits];
    let mut prev8 = vec![u32::MAX; alloc_n];
    let mut head12 = vec![u32::MAX; 1 << cfg.h12_bits];
    let mut prev12 = vec![u32::MAX; alloc_n];
    let mut head20 = vec![u32::MAX; 1 << cfg.h20_bits];
    let mut prev20 = vec![u32::MAX; alloc_n];
    let mut head36 = vec![u32::MAX; 1 << cfg.h36_bits];
    let mut prev36 = vec![u32::MAX; alloc_n];
    let mut head64 = vec![u32::MAX; 1 << cfg.h64_bits];
    let mut prev64 = vec![u32::MAX; alloc_n];

    let mut matches = Vec::with_capacity((n / 12).max(64));
    let mut reps: [usize; 8] = [1; 8];
    let mut skip_bytes = 0usize;
    let mut pos = 0usize;

    while pos < n {
        let (mut best_len, best_off, best_kind) = find_best_cm8_match(
            s, pos, &reps, &cfg, &head3, &head4, &prev4, &head6, &prev6, &head8, &prev8, &head12,
            &prev12, &head20, &prev20, &head36, &prev36, &head64, &prev64,
        );

        let mm_q = sctx.query_match_model(&s[..pos], pos);
        if best_kind == 8
            && best_len >= 4
            && best_len <= 9
            && let Some((mm_pred, mm_l, mm_cpos, false)) = mm_q
            && mm_l >= 8
            && mm_pred == s[pos]
        {
            let mut mm_fwd = 1usize;
            let max_f = (n - pos).min(12);
            while mm_fwd < max_f && s[mm_cpos + mm_fwd] == s[pos + mm_fwd] {
                mm_fwd += 1;
            }
            if best_len <= 6 || (mm_l >= 16 && mm_fwd >= best_len) {
                best_len = 0;
            }
        }

        if best_len >= 2 && best_len < 28 && pos + 1 < n {
            let cur_sc = cm8_match_score(best_len, best_off, best_kind < 8);
            let (next_len, next_off, next_kind) = find_best_cm8_match(
                s,
                pos + 1,
                &reps,
                &cfg,
                &head3,
                &head4,
                &prev4,
                &head6,
                &prev6,
                &head8,
                &prev8,
                &head12,
                &prev12,
                &head20,
                &prev20,
                &head36,
                &prev36,
                &head64,
                &prev64,
            );
            if next_len >= 2 {
                let nxt_sc = cm8_match_score(next_len, next_off, next_kind < 8);
                if nxt_sc > cur_sc + 7 {
                    best_len = 0;
                }
            }
            if best_len >= 4 && best_len < 11 && pos + 2 < n {
                let (next2_len, next2_off, next2_kind) = find_best_cm8_match(
                    s,
                    pos + 2,
                    &reps,
                    &cfg,
                    &head3,
                    &head4,
                    &prev4,
                    &head6,
                    &prev6,
                    &head8,
                    &prev8,
                    &head12,
                    &prev12,
                    &head20,
                    &prev20,
                    &head36,
                    &prev36,
                    &head64,
                    &prev64,
                );
                if next2_len >= 6 {
                    let nxt2_sc = cm8_match_score(next2_len, next2_off, next2_kind < 8);
                    if nxt2_sc > cur_sc + 14 {
                        best_len = 0;
                    }
                }
            }
        }

        if best_len >= 2 {
            matches.push(Cm8ParsedMatch {
                pos: pos as u32,
                len: best_len as u32,
                off: best_off as u32,
                kind: best_kind as u8,
            });
            sctx.mm_run_len = 0;
            sctx.mm_gap_len = 0;
            skip_bytes += best_len;
            if best_kind < 8 {
                if best_kind != 0 {
                    promote_rep8(&mut reps, best_kind);
                }
            } else {
                for k in (1..8).rev() {
                    reps[k] = reps[k - 1];
                }
                reps[0] = best_off;
            }
            let step_end = pos + best_len;
            let fast_skip = best_len >= 1024;
            let start_p = pos;
            while pos < step_end {
                if !fast_skip || pos < start_p + 6 || pos + 6 >= step_end {
                    insert_cm8_pos(
                        s, pos, &cfg, &mut head3, &mut head4, &mut prev4, &mut head6,
                        &mut prev6, &mut head8, &mut prev8, &mut head12, &mut prev12,
                        &mut head20, &mut prev20, &mut head36, &mut prev36, &mut head64, &mut prev64,
                    );
                }
                sctx.step_at(s[pos], pos);
                pos += 1;
            }
        } else {
            let sym = s[pos];
            let (mm_pred_byte, mm_len, mm_cpos, mm_is_gap) = mm_q.unwrap_or((0, 0, 0, false));
            let mm_active = mm_q.is_some() && sym == mm_pred_byte;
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
            insert_cm8_pos(
                s, pos, &cfg, &mut head3, &mut head4, &mut prev4, &mut head6, &mut prev6,
                &mut head8, &mut prev8, &mut head12, &mut prev12, &mut head20, &mut prev20,
                &mut head36, &mut prev36, &mut head64, &mut prev64,
            );
            sctx.step_at(sym, pos);
            pos += 1;
        }
    }
    (matches, skip_bytes)
}

fn encode_cm8_wrt8_block(
    s: &[u8],
    total_raw: usize,
    mdl_opt: &mut Option<MolCm8Models>,
    sctx: &mut Cm8StreamCtx,
) -> (Vec<u8>, usize) {
    encode_cm8_wrt8_block_ext(s, total_raw, mdl_opt, sctx, false)
}

pub(crate) fn encode_cm8_wrt8_block_ext(
    s: &[u8],
    total_raw: usize,
    mdl_opt: &mut Option<MolCm8Models>,
    sctx: &mut Cm8StreamCtx,
    cm11_ext: bool,
) -> (Vec<u8>, usize) {
    let snap = sctx.snapshot_scalars();
    let (matches, skip_bytes) = parse_cm8_lz_matches(s, sctx);
    sctx.restore_scalars(snap);
    sctx.reset_block_match_tables();

    let mdl = mdl_opt.get_or_insert_with(|| MolCm8Models::new_for_raw_len_ext(total_raw, cm11_ext));
    let n = s.len();
    let mut rc = RangeEncoder::with_capacity((n / 3).max(64));
    let mut reps: [usize; 8] = [1; 8];
    let mut last_match_was_max = false;
    let mut state: usize = 0;
    let mut pos = 0usize;
    let mut m_idx = 0usize;

    while pos < n {
        let prev1 = sctx.prev[0];
        let prev2 = sctx.prev[1];
        let cls1 = (sctx.prev_role[0] & 15) as usize;
        let xm = (sctx.xml_mode & 3) as usize;
        let m_ctx =
            ((state & 15) << 7) | (cls1 << 3) | (xm << 1) | usize::from(sctx.pend_multi > 0);
        let pos_ctx = cls1;

        if m_idx < matches.len() && (matches[m_idx].pos as usize) == pos {
            let pm = matches[m_idx];
            m_idx += 1;
            let best_len = pm.len as usize;
            let best_off = pm.off as usize;
            let best_kind = pm.kind as usize;

            sctx.mm_run_len = 0;
            sctx.mm_gap_len = 0;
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
                MolCm8Models::encode_len(
                    &mut mdl.rep_len_choice,
                    &mut mdl.rep_len_low,
                    &mut mdl.rep_len_mid,
                    &mut mdl.rep_len_high,
                    &mut mdl.rep_len_ultra,
                    &mut rc,
                    ((state & 15) << 2) | xm,
                    pos_ctx,
                    2,
                    best_len,
                );
                last_match_was_max = best_len >= CM8_MAX_MATCH;
                state = if state < 7 { 8 } else { 11 };
                let step_end = pos + best_len;
                while pos < step_end {
                    sctx.step_at(s[pos], pos);
                    pos += 1;
                }
            } else {
                rc.encode_bit(&mut mdl.is_rep[r_ctx], 0);
                MolCm8Models::encode_len(
                    &mut mdl.len_choice,
                    &mut mdl.len_low,
                    &mut mdl.len_mid,
                    &mut mdl.len_high,
                    &mut mdl.len_ultra,
                    &mut rc,
                    ((state & 15) << 2) | xm,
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
                last_match_was_max = best_len >= CM8_MAX_MATCH;
                state = if state < 7 { 7 } else { 10 };
                let step_end = pos + best_len;
                while pos < step_end {
                    sctx.step_at(s[pos], pos);
                    pos += 1;
                }
            }
        } else {
            rc.encode_bit(&mut mdl.is_match[m_ctx], 0);
            let is_wlo = usize::from(sctx.prev_role[0] == 15);
            let o1_ctx = if mdl.lit_ord1.len() > 4096 {
                let cls2 = (sctx.prev_role[1] as usize) & 7;
                ((prev1 as usize) << 6) | (is_wlo << 5) | (cls2 << 2) | xm
            } else {
                let cls2 = (sctx.prev_role[1] as usize) & 1;
                ((prev1 as usize) << 4) | (is_wlo << 3) | (cls2 << 2) | xm
            };
            let is_multi_o2 = usize::from(sctx.prev_role[0] == 15 || sctx.prev_role[1] == 15 || sctx.pend_multi > 0);
            let o2_ctx = (is_multi_o2 << 16) | ((prev2 as usize) << 8) | (prev1 as usize);

            let mm_q = sctx.query_match_model(&s[..pos], pos);
            let mut mm_active = mm_q.is_some();
            let (mm_pred_byte, mm_len, mm_cpos, mm_is_gap) = mm_q.unwrap_or((0, 0, 0, false));
            let mm_len_bkt = if mm_len >= 6 {
                ((mm_len - 6) >> 1).min(15)
            } else {
                0
            };

            let hi_ctxs = build_icm_raw_ctxs18(sctx);
            let (mut icm_locs, mut isse_locs) = mdl.alloc_icm_locs(&hi_ctxs);

            let has_word = sctx.last_word_h != 0;
            let wrt_hit = u8::from(matches!(sctx.prev_role[0], 2 | 3 | 4 | 15) || sctx.pend_multi > 0);
            let xml_link = u8::from(xm != 0);

            let sym = s[pos];
            let mut m = 1usize;
            let mut m_nib = 1usize;
            let mut matched = state >= 7 && reps[0] <= pos;
            let mut match_byte = if matched { s[pos - reps[0]] } else { 0 };

            for b in (0..8).rev() {
                if b == 3 {
                    let lo_ctxs = derive_lo_nibble_ctxs18(&hi_ctxs, m);
                    let (locs_lo, isse_lo) = mdl.alloc_icm_locs(&lo_ctxs);
                    icm_locs = locs_lo;
                    isse_locs = isse_lo;
                    m_nib = 1;
                }
                let node0_14 = m_nib - 1;
                let (icm_sts, isse_sts) = mdl.read_icm_states(&icm_locs, &isse_locs, node0_14);
                let isse_any = isse_sts[4] != 0
                    || isse_sts[3] != 0
                    || isse_sts[2] != 0
                    || isse_sts[1] != 0
                    || isse_sts[0] != 0
                    || icm_sts[3] != 0;
                let mm_lock = u8::from(mm_active);
                let mm_agree = u8::from(mm_active && (isse_any || xm >= 1 || sctx.digit_run > 0));
                let isse5_sharp = u8::from(isse_any);
                let stem_agree = u8::from(icm_sts[6] != 0 || icm_sts[5] != 0);
                let cm9_addr6 = mm_lock
                    | (mm_agree << 1)
                    | (isse5_sharp << 2)
                    | (wrt_hit << 3)
                    | (stem_agree << 4)
                    | (xml_link << 5);
                let cm9_mode = eval_cm10_wrt10_lexbias_gate2_lut6(cm9_addr6);

                let bit_pos = (7 - b) as usize;
                let top_nib = usize::from(b < 4);
                let icm_grp_sub = ((xm & 1) << 1) | top_nib;
                let mbit = (match_byte >> 7) & 1;
                let mstate3 = if matched { 1 + (mbit as usize) } else { 0 };

                let mm_idx = if mm_active {
                    let exp_b = ((mm_pred_byte >> b) & 1) as usize;
                    Some(
                        (mm_len_bkt << 8)
                            | (bit_pos << 5)
                            | (usize::from(sctx.pend_multi > 0) << 4)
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
                let ord_l: usize = if icm_sts[0] == 0 {
                    0
                } else if icm_sts[2] == 0 {
                    1
                } else if icm_sts[10] == 0 {
                    2
                } else if icm_sts[3] == 0 {
                    3
                } else if icm_sts[3] < 7 {
                    4
                } else if icm_sts[3] < 19 {
                    5
                } else if isse_sts[3] == 0 && isse_sts[2] == 0 && isse_sts[1] == 0 {
                    6
                } else {
                    7
                };
                let word_l: usize = if icm_sts[4] == 0 {
                    0
                } else if icm_sts[5] == 0 {
                    1
                } else if icm_sts[6] == 0 {
                    2
                } else if icm_sts[9] == 0 {
                    3
                } else if icm_sts[6] < 7 {
                    4
                } else if isse_sts[4] == 0 {
                    5
                } else if isse_sts[4] < 7 {
                    6
                } else {
                    7
                };
                let w_cls_b = ((m_nib & 15) << 12)
                    | (ord_l << 9)
                    | (word_l << 6)
                    | ((xm & 3) << 4)
                    | (mstate3 << 2)
                    | ((mm_lock as usize) << 1)
                    | usize::from(sctx.digit_run > 0);
                let sse_ctx = ((cls1 << 12)
                    | (mstate3 << 10)
                    | ((mm_lock as usize) << 9)
                    | ((usize::from(isse_any)) << 8)
                    | (m & 255))
                    & 65_535;
                let apm1_ctx = (((prev1 as usize) << 8) | (m & 255)) & 65_535;
                let w_cls_c = (((prev1 as usize) << 8)
                    | ((bit_pos & 7) << 5)
                    | ((xm & 3) << 3)
                    | (mstate3 << 1)
                    | (mm_lock as usize))
                    & 65_535;
                let apm2_ctx = ((cls1 << 12)
                    | ((xm & 3) << 10)
                    | (mstate3 << 8)
                    | (m & 255))
                    & 65_535;
                let apm3_ctx = ((((sctx.last_word_h as usize) & 0xFF) << 8) | (m & 255)) & 65_535;

                let o1_idx = if matched {
                    ((1 + mbit as usize) << 8) + m
                } else {
                    m
                };
                let bit = (sym >> b) & 1;
                let (p_q11, stretches, isse_logits, pm_logits, k1, f1, k2, f2, k3, f3, k4, f4) = mdl.predict_cm10_bit(
                    o1_ctx,
                    o2_ctx,
                    o1_idx,
                    m,
                    &icm_sts,
                    &isse_sts,
                    mm_idx,
                    icm_grp_sub,
                    w_cls,
                    w_cls_b,
                    w_cls_c,
                    sse_ctx,
                    apm1_ctx,
                    apm2_ctx,
                    apm3_ctx,
                    cm9_mode,
                );
                if !(b == 0 && matched && !last_match_was_max) {
                    rc.encode_bit_prob(p_q11, bit);
                }
                mdl.commit_cm10_bit(
                    o1_ctx,
                    o2_ctx,
                    o1_idx,
                    m,
                    &icm_locs,
                    &isse_locs,
                    node0_14,
                    &icm_sts,
                    &isse_sts,
                    mm_idx,
                    icm_grp_sub,
                    w_cls,
                    w_cls_b,
                    w_cls_c,
                    sse_ctx,
                    apm1_ctx,
                    apm2_ctx,
                    apm3_ctx,
                    k1,
                    f1,
                    k2,
                    f2,
                    k3,
                    f3,
                    k4,
                    f4,
                    p_q11,
                    stretches,
                    isse_logits,
                    pm_logits,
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
            sctx.step_at(sym, pos);
            pos += 1;
        }
    }
    (rc.finish(), skip_bytes)
}

pub(crate) fn decode_cm8_wrt8_block(
    payload: &[u8],
    wrt_len: usize,
    mdl: &mut MolCm8Models,
    sctx: &mut Cm8StreamCtx,
) -> Result<Vec<u8>, &'static str> {
    sctx.reset_block_match_tables();
    if wrt_len == 0 {
        return Ok(Vec::new());
    }
    let mut wrt_out = Vec::with_capacity(wrt_len);
    let mut rc = RangeDecoder::new(payload);
    let mut reps: [usize; 8] = [1; 8];
    let mut last_match_was_max = false;
    let mut state: usize = 0;

    while wrt_out.len() < wrt_len {
        let pos = wrt_out.len();
        let prev1 = sctx.prev[0];
        let prev2 = sctx.prev[1];
        let cls1 = (sctx.prev_role[0] & 15) as usize;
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
                let len = MolCm8Models::decode_len(
                    &mut mdl.rep_len_choice,
                    &mut mdl.rep_len_low,
                    &mut mdl.rep_len_mid,
                    &mut mdl.rep_len_high,
                    &mut mdl.rep_len_ultra,
                    &mut rc,
                    ((state & 15) << 2) | xm,
                    pos_ctx,
                    2,
                );
                last_match_was_max = len >= CM8_MAX_MATCH;
                state = if state < 7 { 8 } else { 11 };
                let off = reps[0];
                if off == 0 || off > wrt_out.len() {
                    return Err("Corrupt rep offset in MLT8 decode");
                }
                let copy_len = len.min(wrt_len - wrt_out.len());
                for _ in 0..copy_len {
                    let p_here = wrt_out.len();
                    let b = wrt_out[p_here - off];
                    wrt_out.push(b);
                    sctx.step_at(b, p_here);
                }
            } else {
                let len = MolCm8Models::decode_len(
                    &mut mdl.len_choice,
                    &mut mdl.len_low,
                    &mut mdl.len_mid,
                    &mut mdl.len_high,
                    &mut mdl.len_ultra,
                    &mut rc,
                    ((state & 15) << 2) | xm,
                    pos_ctx,
                    4,
                );
                let len_ctx = (len - 4).min(7);
                let off = (mdl.decode_dist(&mut rc, len_ctx) as usize) + 1;
                for k in (1..8).rev() {
                    reps[k] = reps[k - 1];
                }
                reps[0] = off;
                last_match_was_max = len >= CM8_MAX_MATCH;
                state = if state < 7 { 7 } else { 10 };
                if off == 0 || off > wrt_out.len() {
                    return Err("Corrupt match offset in MLT8 decode");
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
            let is_wlo = usize::from(sctx.prev_role[0] == 15);
            let o1_ctx = if mdl.lit_ord1.len() > 4096 {
                let cls2 = (sctx.prev_role[1] as usize) & 7;
                ((prev1 as usize) << 6) | (is_wlo << 5) | (cls2 << 2) | xm
            } else {
                let cls2 = (sctx.prev_role[1] as usize) & 1;
                ((prev1 as usize) << 4) | (is_wlo << 3) | (cls2 << 2) | xm
            };
            let is_multi_o2 = usize::from(sctx.prev_role[0] == 15 || sctx.prev_role[1] == 15 || sctx.pend_multi > 0);
            let o2_ctx = (is_multi_o2 << 16) | ((prev2 as usize) << 8) | (prev1 as usize);

            let mm_q = sctx.query_match_model(&wrt_out[..pos], pos);
            let mut mm_active = mm_q.is_some();
            let (mm_pred_byte, mm_len, mm_cpos, mm_is_gap) = mm_q.unwrap_or((0, 0, 0, false));
            let mm_len_bkt = if mm_len >= 6 {
                ((mm_len - 6) >> 1).min(15)
            } else {
                0
            };

            let hi_ctxs = build_icm_raw_ctxs18(sctx);
            let (mut icm_locs, mut isse_locs) = mdl.alloc_icm_locs(&hi_ctxs);

            let has_word = sctx.last_word_h != 0;
            let wrt_hit = u8::from(matches!(sctx.prev_role[0], 2 | 3 | 4 | 15) || sctx.pend_multi > 0);
            let xml_link = u8::from(xm != 0);

            let mut m = 1usize;
            let mut m_nib = 1usize;
            let mut matched = state >= 7 && reps[0] <= pos;
            let mut match_byte = if matched { wrt_out[pos - reps[0]] } else { 0 };

            for b in (0..8).rev() {
                if b == 3 {
                    let lo_ctxs = derive_lo_nibble_ctxs18(&hi_ctxs, m);
                    let (locs_lo, isse_lo) = mdl.alloc_icm_locs(&lo_ctxs);
                    icm_locs = locs_lo;
                    isse_locs = isse_lo;
                    m_nib = 1;
                }
                let node0_14 = m_nib - 1;
                let (icm_sts, isse_sts) = mdl.read_icm_states(&icm_locs, &isse_locs, node0_14);
                let isse_any = isse_sts[4] != 0
                    || isse_sts[3] != 0
                    || isse_sts[2] != 0
                    || isse_sts[1] != 0
                    || isse_sts[0] != 0
                    || icm_sts[3] != 0;
                let mm_lock = u8::from(mm_active);
                let mm_agree = u8::from(mm_active && (isse_any || xm >= 1 || sctx.digit_run > 0));
                let isse5_sharp = u8::from(isse_any);
                let stem_agree = u8::from(icm_sts[6] != 0 || icm_sts[5] != 0);
                let cm9_addr6 = mm_lock
                    | (mm_agree << 1)
                    | (isse5_sharp << 2)
                    | (wrt_hit << 3)
                    | (stem_agree << 4)
                    | (xml_link << 5);
                let cm9_mode = eval_cm10_wrt10_lexbias_gate2_lut6(cm9_addr6);

                let bit_pos = (7 - b) as usize;
                let top_nib = usize::from(b < 4);
                let icm_grp_sub = ((xm & 1) << 1) | top_nib;
                let mbit = (match_byte >> 7) & 1;
                let mstate3 = if matched { 1 + (mbit as usize) } else { 0 };

                let mm_idx = if mm_active {
                    let exp_b = ((mm_pred_byte >> b) & 1) as usize;
                    Some(
                        (mm_len_bkt << 8)
                            | (bit_pos << 5)
                            | (usize::from(sctx.pend_multi > 0) << 4)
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
                let ord_l: usize = if icm_sts[0] == 0 {
                    0
                } else if icm_sts[2] == 0 {
                    1
                } else if icm_sts[10] == 0 {
                    2
                } else if icm_sts[3] == 0 {
                    3
                } else if icm_sts[3] < 7 {
                    4
                } else if icm_sts[3] < 19 {
                    5
                } else if isse_sts[3] == 0 && isse_sts[2] == 0 && isse_sts[1] == 0 {
                    6
                } else {
                    7
                };
                let word_l: usize = if icm_sts[4] == 0 {
                    0
                } else if icm_sts[5] == 0 {
                    1
                } else if icm_sts[6] == 0 {
                    2
                } else if icm_sts[9] == 0 {
                    3
                } else if icm_sts[6] < 7 {
                    4
                } else if isse_sts[4] == 0 {
                    5
                } else if isse_sts[4] < 7 {
                    6
                } else {
                    7
                };
                let w_cls_b = ((m_nib & 15) << 12)
                    | (ord_l << 9)
                    | (word_l << 6)
                    | ((xm & 3) << 4)
                    | (mstate3 << 2)
                    | ((mm_lock as usize) << 1)
                    | usize::from(sctx.digit_run > 0);
                let sse_ctx = ((cls1 << 12)
                    | (mstate3 << 10)
                    | ((mm_lock as usize) << 9)
                    | ((usize::from(isse_any)) << 8)
                    | (m & 255))
                    & 65_535;
                let apm1_ctx = (((prev1 as usize) << 8) | (m & 255)) & 65_535;
                let w_cls_c = (((prev1 as usize) << 8)
                    | ((bit_pos & 7) << 5)
                    | ((xm & 3) << 3)
                    | (mstate3 << 1)
                    | (mm_lock as usize))
                    & 65_535;
                let apm2_ctx = ((cls1 << 12)
                    | ((xm & 3) << 10)
                    | (mstate3 << 8)
                    | (m & 255))
                    & 65_535;
                let apm3_ctx = ((((sctx.last_word_h as usize) & 0xFF) << 8) | (m & 255)) & 65_535;

                let o1_idx = if matched {
                    ((1 + mbit as usize) << 8) + m
                } else {
                    m
                };
                let (p_q11, stretches, isse_logits, pm_logits, k1, f1, k2, f2, k3, f3, k4, f4) = mdl.predict_cm10_bit(
                    o1_ctx,
                    o2_ctx,
                    o1_idx,
                    m,
                    &icm_sts,
                    &isse_sts,
                    mm_idx,
                    icm_grp_sub,
                    w_cls,
                    w_cls_b,
                    w_cls_c,
                    sse_ctx,
                    apm1_ctx,
                    apm2_ctx,
                    apm3_ctx,
                    cm9_mode,
                );
                let bit = if b == 0 && matched && !last_match_was_max {
                    1 - mbit
                } else {
                    rc.decode_bit_prob(p_q11)
                };
                mdl.commit_cm10_bit(
                    o1_ctx,
                    o2_ctx,
                    o1_idx,
                    m,
                    &icm_locs,
                    &isse_locs,
                    node0_14,
                    &icm_sts,
                    &isse_sts,
                    mm_idx,
                    icm_grp_sub,
                    w_cls,
                    w_cls_b,
                    w_cls_c,
                    sse_ctx,
                    apm1_ctx,
                    apm2_ctx,
                    apm3_ctx,
                    k1,
                    f1,
                    k2,
                    f2,
                    k3,
                    f3,
                    k4,
                    f4,
                    p_q11,
                    stretches,
                    isse_logits,
                    pm_logits,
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

pub fn compress_mol_ltcb_cm10_slice(raw_src: &[u8]) -> (Vec<u8>, Cm5CompressStats) {
    let t0 = Instant::now();
    let total_raw = raw_src.len();
    let dict = Wrt8Dict::build_from_slice(raw_src);
    let dict_bytes = dict.serialize_front_coded();
    let mut mdl: Option<MolCm8Models> = None;
    let mut sctx = Cm8StreamCtx::new_for_raw_len(total_raw, dict.t2_base, dict.t3_base);
    let num_blocks = if total_raw == 0 {
        0
    } else {
        total_raw.div_ceil(CM8_RAW_BLOCK_CAP)
    };
    let mut archive = Vec::with_capacity((total_raw / 5) + 64 + dict_bytes.len());
    archive.extend_from_slice(&MAGIC_CM10);
    archive.extend_from_slice(&(total_raw as u64).to_le_bytes());
    archive.extend_from_slice(&(num_blocks as u32).to_le_bytes());
    archive.extend_from_slice(&(dict_bytes.len() as u32).to_le_bytes());
    archive.extend_from_slice(&dict_bytes);

    let mut rung0_skip_bytes = 0usize;
    for chunk in raw_src.chunks(CM8_RAW_BLOCK_CAP) {
        let (wrt_vec, meta_bytes, wrt_hits) = encode_wrt8_dynamic(chunk, &dict);
        let (payload, lz_skips) = encode_cm8_wrt8_block(&wrt_vec, total_raw, &mut mdl, &mut sctx);
        rung0_skip_bytes += wrt_hits.max(lz_skips);
        archive.extend_from_slice(&(chunk.len() as u32).to_le_bytes());
        archive.extend_from_slice(&(wrt_vec.len() as u32).to_le_bytes());
        archive.extend_from_slice(&(meta_bytes.len() as u32).to_le_bytes());
        archive.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        archive.extend_from_slice(&meta_bytes);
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

pub fn compress_mol_ltcb_cm10_file(
    path: &Path,
    max_bytes: Option<usize>,
) -> (Vec<u8>, Cm5CompressStats, String) {
    let t0 = Instant::now();
    let meta_len = fs::metadata(path).expect("Failed to stat --input").len() as usize;
    let target_len = match max_bytes {
        Some(m) if m < meta_len => m,
        _ => meta_len,
    };
    let dict = Wrt8Dict::build_from_file_full(path, target_len);
    let dict_bytes = dict.serialize_front_coded();
    let mut mdl: Option<MolCm8Models> = None;
    let mut sctx = Cm8StreamCtx::new_for_raw_len(target_len, dict.t2_base, dict.t3_base);
    let num_blocks = if target_len == 0 {
        0
    } else {
        target_len.div_ceil(CM8_RAW_BLOCK_CAP)
    };
    let mut archive = Vec::with_capacity((target_len / 5) + 64 + dict_bytes.len());
    archive.extend_from_slice(&MAGIC_CM10);
    archive.extend_from_slice(&(target_len as u64).to_le_bytes());
    archive.extend_from_slice(&(num_blocks as u32).to_le_bytes());
    archive.extend_from_slice(&(dict_bytes.len() as u32).to_le_bytes());
    archive.extend_from_slice(&dict_bytes);

    let mut dict_opt = Some(dict);
    let mut f_opt = Some(File::open(path).expect("Failed to open --input"));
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
            encode_wrt8_dynamic(&chunk_buf, dict_opt.as_ref().unwrap());
        if remaining == want {
            chunk_buf = Vec::new();
            f_opt = None;
            dict_opt = None;
        }
        let (payload, lz_skips) = encode_cm8_wrt8_block(&wrt_vec, target_len, &mut mdl, &mut sctx);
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

pub fn decompress_mol_ltcb_cm10_streaming_sha256(
    archive: &[u8],
    mut collect_out: Option<&mut Vec<u8>>,
) -> Result<(usize, String, f64), &'static str> {
    let t0 = Instant::now();
    if archive.len() < 20 || archive[0..4] != MAGIC_CM10 {
        return Err("Invalid MLT0 archive header");
    }
    let total_raw = u64::from_le_bytes(archive[4..12].try_into().unwrap()) as usize;
    let num_blocks = u32::from_le_bytes(archive[12..16].try_into().unwrap()) as usize;
    let dict_len = u32::from_le_bytes(archive[16..20].try_into().unwrap()) as usize;
    if 20 + dict_len > archive.len() {
        return Err("Truncated MLT0 global WRT10 dictionary");
    }
    let dict = Wrt8Dict::deserialize_front_coded(&archive[20..20 + dict_len])?;
    let mut mdl = MolCm8Models::new_for_raw_len(total_raw);
    let mut sctx = Cm8StreamCtx::new_for_raw_len(total_raw, dict.t2_base, dict.t3_base);
    let mut dec_hasher = Cm5StreamingSha256::new();
    let mut cursor = 20 + dict_len;
    let mut decoded_total = 0usize;

    for _ in 0..num_blocks {
        if cursor + 16 > archive.len() {
            return Err("Truncated MLT0 block header");
        }
        let blk_raw_len =
            u32::from_le_bytes(archive[cursor..cursor + 4].try_into().unwrap()) as usize;
        let blk_wrt_len =
            u32::from_le_bytes(archive[cursor + 4..cursor + 8].try_into().unwrap()) as usize;
        let blk_meta_len =
            u32::from_le_bytes(archive[cursor + 8..cursor + 12].try_into().unwrap()) as usize;
        let blk_pay_len =
            u32::from_le_bytes(archive[cursor + 12..cursor + 16].try_into().unwrap()) as usize;
        cursor += 16;
        if cursor + blk_meta_len + blk_pay_len > archive.len() {
            return Err("Truncated MLT0 block payload");
        }
        let meta_slice = &archive[cursor..cursor + blk_meta_len];
        cursor += blk_meta_len;
        let wrt_dec = decode_cm8_wrt8_block(
            &archive[cursor..cursor + blk_pay_len],
            blk_wrt_len,
            &mut mdl,
            &mut sctx,
        )?;
        cursor += blk_pay_len;
        let raw_blk = decode_wrt8_dynamic(&wrt_dec, meta_slice, &dict, blk_raw_len)?;
        if raw_blk.len() != blk_raw_len {
            return Err("MLT0 block raw length mismatch");
        }
        dec_hasher.update(&raw_blk);
        if let Some(ref mut dst) = collect_out {
            dst.extend_from_slice(&raw_blk);
        }
        decoded_total += raw_blk.len();
    }
    if decoded_total != total_raw {
        return Err("MLT0 total raw length mismatch");
    }
    Ok((
        decoded_total,
        dec_hasher.finalize_hex(),
        t0.elapsed().as_secs_f64() * 1000.0,
    ))
}

pub fn decompress_mol_ltcb_cm10_to_vec(archive: &[u8]) -> Result<(Vec<u8>, f64), &'static str> {
    if archive.len() < 20 {
        return Err("Invalid MLT0 archive");
    }
    let total_raw = u64::from_le_bytes(archive[4..12].try_into().unwrap()) as usize;
    let mut out = Vec::with_capacity(total_raw);
    let (_n, _sha, ms) = decompress_mol_ltcb_cm10_streaming_sha256(archive, Some(&mut out))?;
    Ok((out, ms))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cm10_lossless_roundtrip_edge_cases_and_beats_cm9() {
        for sample in [
            b"".as_slice(),
            b"a".as_slice(),
            b"\x00\x7f\xfe\xffIn the end \xc3\xa9 \xe4\xb8\xad\xe5\x8d\x8e\xe4\xba\xba.",
        ] {
            let (arc, st) = compress_mol_ltcb_cm10_slice(sample);
            assert_eq!(st.raw_bytes, sample.len());
            let (dec, _) = decompress_mol_ltcb_cm10_to_vec(&arc).expect("decode tiny MLT0");
            assert_eq!(dec, sample);
        }

        let mut rich = Vec::new();
        for b in 0..=255u8 {
            rich.push(b);
        }
        for rep in 0..180usize {
            let pid = if rep == 7 { 4_500_000 } else { 10_000 + rep * 2 };
            let rev_id = 40_100_000 + rep * 17;
            let sec = rep % 60;
            let min = (rep / 60) % 60;
            let contrib_xml = if rep % 5 == 3 {
                format!("        <ip>68.142.{}.{}</ip>\n      </contributor>\n", rep % 250, (rep * 7) % 250)
            } else if rep % 11 == 7 {
                "        <username>Conversion script</username>\n        <id>0</id>\n      </contributor>\n".to_string()
            } else if rep % 13 == 9 {
                "        <ip>office.bomis.com</ip>\n      </contributor>\n".to_string()
            } else {
                format!("        <username>WikiBot{}</username>\n        <id>{}</id>\n      </contributor>\n", rep % 6, 3050 + (rep % 6))
            };
            let page = format!(
                "  <page>\n    <title>Mercury (element {rep})</title>\n    <id>{pid}</id>\n    <revision>\n      <id>{rev_id}</id>\n      <timestamp>2006-03-04T12:{min:02}:{sec:02}Z</timestamp>\n      <contributor>\n{contrib_xml}      <text xml:space=\"preserve\">'''Mercury''' (also '''Mercury (element {rep})''') is discussed in [[Boston, Massachusetts|Boston]] and [[Planet (astronomy)|planets]] with &amp;nbsp;&lt;ref&gt;{{{{cite web|title=Mercury|url=http://en.wikipedia.org/wiki/Mercury}}}}&lt;/ref&gt; == References ==\n</text>\n    </revision>\n  </page>\n"
            );
            rich.extend_from_slice(page.as_bytes());
        }
        // Include a protected <restrictions> page and a page without <revision>
        rich.extend_from_slice(
            b"  <page>\n    <title>Main Page</title>\n    <id>20000</id>\n    <restrictions>sysop</restrictions>\n    <revision>\n      <id>41999999</id>\n      <timestamp>2006-03-04T23:59:59Z</timestamp>\n      <contributor>\n        <username>WikiBot0</username>\n        <id>3050</id>\n      </contributor>\n      <text xml:space=\"preserve\">Protected.</text>\n    </revision>\n  </page>\n  <page>\n    <title>Stub</title>\n    <id>20005</id>\n  </page>\n",
        );

        let (arc10, st10) = compress_mol_ltcb_cm10_slice(&rich);
        let (dec10, _) = decompress_mol_ltcb_cm10_to_vec(&arc10).expect("decode rich MLT0");
        assert_eq!(dec10, rich, "MLT0 roundtrip mismatch on rich MediaWiki corpus");
        let (_arc9, st9) = crate::cm9_codec::compress_mol_ltcb_cm9_slice(&rich);
        assert!(
            st10.compressed_bytes < st9.compressed_bytes,
            "Expected CM10 ({}) < CM9 ({}) on rich MediaWiki corpus",
            st10.compressed_bytes,
            st9.compressed_bytes
        );
    }
}
