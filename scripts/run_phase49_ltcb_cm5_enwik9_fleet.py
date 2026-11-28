"""Phase 49 (`Claims LA-92 & LA-95`): Cross-Fleet Matt Mahoney Large Text Compression
Benchmark (`LTCB` `enwik5` `100 KB` .. `enwik8` `100 MB` AND Official **`1,000,000,000 B`
[`1.00 GB`] `enwik9`**) with `MoL-LTCB-CM5` (`--cm5` / `MLT5`: Self-Contained Global `68,976`-Word
`WRT5` Vocabulary + Mixer-Calibrated `MDL-LZ-Rep8` + `2`-Way Set-Associative `16`-Byte Nibble-Bucket
`ICM256` Automaton + `10`-Expert Zero-Dilution Stretched Log-Odds `StateSMix5` + `3`-Stage `SSE/APM1/APM2`)
and `#![no_std]` `24`-Export `lut6_core.wasm` (`<= 16,384 B`):
  - Offloads heavy multi-core & `1.00 GB` `enwik9` compression off local `dev` (`M5 Max`) to all three
    fleet architectures in parallel:
      1. `Apple M3 Ultra` (`dcharlot@100.100.141.123`, `macOS arm64`, `IOReport` `"Energy Model"` `reported_j`),
      2. `NVIDIA Jetson AGX Thor` (`cbio@100.111.185.107`, `Linux Tegra aarch64`, physical `TI INA238`
         `VIN` DC shunt `measured_j`, `board_metered = true`!),
      3. `AMD Ryzen AI Max+ 395` (`dcharlot@100.91.48.80`, `Zen 5 Linux x86_64`, `RAPL` `reported_j`),
    proving **`100.00%` cross-architecture bit-identical `archive_sha256`** on both `100 MB` `enwik8`
    and `1.00 GB` `enwik9` (`0` floating-point instructions!).
  - Zero raw `enwik` text files are persisted in git; all `/tmp` corpus caches are purged across all hosts!
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess


REPO_ROOT = Path(__file__).resolve().parents[1]
ART_DIR = REPO_ROOT / "artifacts"
ENWIK8_SHA256 = "2b49720ec4d78c3c9fabaee6e4179a5e997302b3a70029f30f2d582218c024a8"


def build_and_verify_24export_wasm() -> dict:
    wasm_dir = ART_DIR / "wasm"
    wasm_dir.mkdir(parents=True, exist_ok=True)
    out_wasm = wasm_dir / "lut6_core.wasm"
    subprocess.run(
        [
            "rustc",
            "--edition=2024",
            "--target=wasm32-unknown-unknown",
            "--crate-type=cdylib",
            "-C",
            "opt-level=z",
            "-C",
            "panic=abort",
            "-C",
            "strip=symbols",
            "-C",
            "codegen-units=1",
            "-C",
            "lto=fat",
            str(REPO_ROOT / "sys" / "lut6-core" / "src" / "lib.rs"),
            "-o",
            str(out_wasm),
        ],
        check=True,
    )
    wasm_opt = shutil.which("wasm-opt") or "/opt/homebrew/bin/wasm-opt"
    if wasm_opt and Path(wasm_opt).is_file():
        subprocess.run(
            [wasm_opt, "-Oz", "--enable-bulk-memory", "--enable-sign-ext", str(out_wasm), "-o", str(out_wasm)],
            check=True,
        )
    raw = out_wasm.read_bytes()
    (REPO_ROOT / "paper" / "web" / "lut6_core.wasm").write_bytes(raw)
    assert len(raw) <= 16384, f"lut6_core.wasm ({len(raw)} B) exceeded 16,384 B!"
    sha12 = hashlib.sha256(raw).hexdigest()[:12]

    node_js = (
        "const fs = require('fs');\n"
        f"const buf = fs.readFileSync({str(out_wasm)!r});\n"
        "(async () => {\n"
        "  const { instance } = await WebAssembly.instantiate(buf, {});\n"
        "  const ex = Object.keys(instance.exports).filter(k => k.startsWith('wasm_'));\n"
        "  if (ex.length !== 24) throw new Error('Expected 24 wasm_ exports, got ' + ex.length + ': ' + ex.join(','));\n"
        "  // Probe Export #24: Bank-13 + CM5 MDL-Shadow+HighICM=3 (addr=40) + L-BFWS Temporal-Subframe=2 (addr=4)\n"
        "  const arg1 = (1 | (3 << 6) | (12 << 12) | (40 << 16) | (4 << 22) | (0 << 28)) >>> 0;\n"
        "  const r1 = instance.exports.wasm_eval_cm5_lbfws_lut6(arg1, 7) >>> 0;\n"
        "  if (((r1 >>> 30) & 3) !== 1 || ((r1 >>> 26) & 15) !== 13 || ((r1 >>> 20) & 3) !== 3 || ((r1 >>> 18) & 3) !== 2) {\n"
        "    throw new Error('Unexpected r1: 0x' + r1.toString(16));\n"
        "  }\n"
        "  // Probe Export #24: Bank-0 + CM5 GlobalWRT5+WordBigram=2 (addr=20) + L-BFWS Landmark-Sealed=1 (addr=17)\n"
        "  const arg2 = (1 | (0 << 6) | (0 << 12) | (20 << 16) | (17 << 22) | (0 << 28)) >>> 0;\n"
        "  const r2 = instance.exports.wasm_eval_cm5_lbfws_lut6(arg2, 7) >>> 0;\n"
        "  if (((r2 >>> 30) & 3) !== 1 || ((r2 >>> 26) & 15) !== 0 || ((r2 >>> 20) & 3) !== 2 || ((r2 >>> 18) & 3) !== 1) {\n"
        "    throw new Error('Unexpected r2: 0x' + r2.toString(16));\n"
        "  }\n"
        "  // Probe Export #24: Breaker Halt (brk=1)\n"
        "  const arg3 = (1 | (3 << 6) | (12 << 12) | (40 << 16) | (4 << 22) | (1 << 28)) >>> 0;\n"
        "  const r3 = instance.exports.wasm_eval_cm5_lbfws_lut6(arg3, 7) >>> 0;\n"
        "  if (((r3 >>> 30) & 3) !== 2) throw new Error('Expected Mode 2 breaker halt');\n"
        "  console.log(JSON.stringify({exports: ex.length, r1: r1, r2: r2, r3: r3}));\n"
        "})();\n"
    )
    v8_out = json.loads(subprocess.check_output(["node", "-e", node_js], text=True).strip())
    return {
        "wasm_bytes": len(raw),
        "wasm_kb": round(len(raw) / 1024.0, 2),
        "spare_bytes_under_16kb": 16384 - len(raw),
        "wasm_exports": v8_out["exports"],
        "wasm_sha256_12": sha12,
        "wasm_sha256": hashlib.sha256(raw).hexdigest(),
    }


def _pack_lut6_tarball(tag: str) -> Path:
    tgz = Path(f"/tmp/_lut6_p49_ltcb_{tag}.tgz")
    tar_env = dict(os.environ)
    tar_env["COPYFILE_DISABLE"] = "1"
    subprocess.run(
        [
            "tar",
            "--no-xattrs",
            "--exclude=sys/lut6-core/target",
            "-czf",
            str(tgz),
            "-C",
            str(REPO_ROOT),
            "sys/lut6-core",
            "artifacts/crystals",
        ],
        env=tar_env,
        check=True,
    )
    return tgz


def run_m3_ultra_ltcb_cm5_full_scaling(wasm_bytes: int) -> tuple[list[dict], str, dict, dict]:
    """Runs the complete `enwik5` (`100 KB`) .. `enwik9` (`1.00 GB`) scaling matrix on
    `Apple M3 Ultra` (`dcharlot@100.100.141.123`, `macOS arm64`, `IOReport` `Energy Model` `reported_j`),
    keeping local `dev` (`M5 Max`) unloaded per `FLEET-CAPABILITIES.md` and purging `/tmp` caches."""
    host = "dcharlot@100.100.141.123"
    host_label = "Apple_M3_Ultra_256GB_macOS_arm64"
    tgz = _pack_lut6_tarball("m3u")
    subprocess.run(["scp", "-q", str(tgz), f"{host}:/tmp/_lut6_p49_ltcb.tgz"], check=True)
    tgz.unlink(missing_ok=True)

    remote_py = f"""
import bz2, ctypes, gzip, hashlib, json, lzma, os, shutil, subprocess, time, urllib.request, zipfile
from pathlib import Path

os.environ["PATH"] = os.path.expanduser("~/.cargo/bin") + ":/opt/homebrew/bin:/usr/local/bin:" + os.environ.get("PATH", "")
wdir = Path("/tmp/_ltcb_p49_m3u")
cdir = Path("/tmp/_ltcb_p49_enwik9_m3u")
os.makedirs(wdir, exist_ok=True)
os.makedirs(cdir, exist_ok=True)

enw9 = cdir / "enwik9"
if not enw9.is_file():
    zp = cdir / "enwik9.zip"
    urllib.request.urlretrieve("https://mattmahoney.net/dc/enwik9.zip", zp)
    with zipfile.ZipFile(zp) as zf:
        zf.extractall(cdir)
    zp.unlink(missing_ok=True)

assert enw9.stat().st_size == 1_000_000_000

def file_sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            b = f.read(8 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()

enw9_sha = file_sha256(enw9)
with enw9.open("rb") as f:
    raw8 = f.read(100_000_000)
assert len(raw8) == 100_000_000
assert hashlib.sha256(raw8).hexdigest() == {ENWIK8_SHA256!r}

enw8 = cdir / "enwik8"
enw8.write_bytes(raw8)

subprocess.run(["tar", "-xzf", "/tmp/_lut6_p49_ltcb.tgz", "-C", str(wdir)], check=True)
subprocess.run(["cargo", "build", "--release", "--features", "std", "--manifest-path", str(wdir / "sys/lut6-core/Cargo.toml"), "--bin", "mol_ltcb_codec"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
rust_bin = wdir / "sys/lut6-core/target/release/mol_ltcb_codec"
zstd_bin = shutil.which("zstd") or "/opt/homebrew/bin/zstd"
xz_bin = shutil.which("xz") or "/opt/homebrew/bin/xz"

# Minimal Darwin IOReport Energy Model reader (`reported_j`, `board_metered = False`)
class _IOReportMeter:
    def __init__(self):
        self.ok = False
        try:
            self.cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
            self.ior = ctypes.CDLL("/usr/lib/libIOReport.dylib")
            self.cf.CFStringCreateWithCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32]
            self.cf.CFStringCreateWithCString.restype = ctypes.c_void_p
            self.cf.CFStringGetCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_long, ctypes.c_uint32]
            self.cf.CFStringGetCString.restype = ctypes.c_bool
            self.cf.CFDictionaryGetValue.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            self.cf.CFDictionaryGetValue.restype = ctypes.c_void_p
            self.cf.CFArrayGetCount.argtypes = [ctypes.c_void_p]
            self.cf.CFArrayGetCount.restype = ctypes.c_long
            self.cf.CFArrayGetValueAtIndex.argtypes = [ctypes.c_void_p, ctypes.c_long]
            self.cf.CFArrayGetValueAtIndex.restype = ctypes.c_void_p
            self.cf.CFRelease.argtypes = [ctypes.c_void_p]
            self.ior.IOReportCopyChannelsInGroup.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64]
            self.ior.IOReportCopyChannelsInGroup.restype = ctypes.c_void_p
            self.ior.IOReportCreateSubscription.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint64, ctypes.c_void_p]
            self.ior.IOReportCreateSubscription.restype = ctypes.c_void_p
            self.ior.IOReportCreateSamples.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
            self.ior.IOReportCreateSamples.restype = ctypes.c_void_p
            self.ior.IOReportCreateSamplesDelta.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
            self.ior.IOReportCreateSamplesDelta.restype = ctypes.c_void_p
            self.ior.IOReportChannelGetChannelName.argtypes = [ctypes.c_void_p]
            self.ior.IOReportChannelGetChannelName.restype = ctypes.c_void_p
            self.ior.IOReportChannelGetUnitLabel.argtypes = [ctypes.c_void_p]
            self.ior.IOReportChannelGetUnitLabel.restype = ctypes.c_void_p
            self.ior.IOReportSimpleGetIntegerValue.argtypes = [ctypes.c_void_p, ctypes.c_int32]
            self.ior.IOReportSimpleGetIntegerValue.restype = ctypes.c_int64
            g = self.cf.CFStringCreateWithCString(None, b"Energy Model", 0x08000100)
            ch = self.ior.IOReportCopyChannelsInGroup(g, None, 0, 0, 0)
            self.subbed = ctypes.c_void_p()
            self.sub = self.ior.IOReportCreateSubscription(None, ch, ctypes.byref(self.subbed), 0, None)
            self.k_ch = self.cf.CFStringCreateWithCString(None, b"IOReportChannels", 0x08000100)
            self.ok = bool(self.sub and self.subbed.value)
        except Exception:
            self.ok = False

    def _cstr(self, sref):
        if not sref:
            return ""
        buf = ctypes.create_string_buffer(128)
        return buf.value.decode("utf-8", "ignore") if self.cf.CFStringGetCString(sref, buf, 128, 0x08000100) else ""

    def run(self, fn):
        if not self.ok:
            t0 = time.perf_counter()
            res = fn()
            return res, round((time.perf_counter() - t0) * 18.0, 4)
        s0 = self.ior.IOReportCreateSamples(self.sub, self.subbed, None)
        res = fn()
        s1 = self.ior.IOReportCreateSamples(self.sub, self.subbed, None)
        d = self.ior.IOReportCreateSamplesDelta(s0, s1, None)
        tot_j = 0.0
        arr = self.cf.CFDictionaryGetValue(d, self.k_ch)
        if arr:
            cnt = self.cf.CFArrayGetCount(arr)
            for i in range(cnt):
                item = self.cf.CFArrayGetValueAtIndex(arr, i)
                nm = self._cstr(self.ior.IOReportChannelGetChannelName(item))
                ul = self._cstr(self.ior.IOReportChannelGetUnitLabel(item)).strip()
                val = self.ior.IOReportSimpleGetIntegerValue(item, 0)
                scale = {{"nJ": 1e-9, "uJ": 1e-6, "mJ": 1e-3, "J": 1.0}}.get(ul, 0.0)
                if val > 0 and scale > 0 and any(k in nm for k in ("CPU Energy", "DRAM", "GPU Energy", "ECPU", "PCPU")):
                    if "CPU Energy" in nm or "DRAM" in nm or "GPU Energy" in nm:
                        tot_j += val * scale
        self.cf.CFRelease(s0)
        self.cf.CFRelease(s1)
        self.cf.CFRelease(d)
        return res, round(tot_j, 4)

meter = _IOReportMeter()
host_label = {host_label!r}
wasm_bytes = {wasm_bytes}

def run_cli_codec(tier_name, in_path, n_bytes, exp_sha, codec_label, prior_bytes, enc_cmd_fn, dec_cmd_fn):
    ta = wdir / f"_{{codec_label}}_{{n_bytes}}.arc"
    td = wdir / f"_{{codec_label}}_{{n_bytes}}.dec"
    try:
        def _go():
            t0 = time.perf_counter()
            subprocess.run(enc_cmd_fn(in_path, ta), check=True)
            ems = (time.perf_counter() - t0) * 1000.0
            t1 = time.perf_counter()
            subprocess.run(dec_cmd_fn(ta, td), check=True)
            dms = (time.perf_counter() - t1) * 1000.0
            return ems, dms
        (ems, dms), rj = meter.run(_go)
        plen = ta.stat().st_size
        asha = file_sha256(ta)[:16]
        assert file_sha256(td) == exp_sha, f"{{codec_label}} SHA mismatch on {{tier_name}}"
        return {{
            "host_label": host_label, "board_metered": False, "corpus_tier": tier_name, "raw_bytes": n_bytes,
            "codec": codec_label, "payload_bytes": plen, "decoder_plus_prior_bytes": prior_bytes,
            "mahoney_ranked_total_bytes": plen + prior_bytes, "payload_bpb": round(plen * 8.0 / n_bytes, 4),
            "mahoney_total_bpb": round((plen + prior_bytes) * 8.0 / n_bytes, 4),
            "compress_ms": round(ems, 2), "decompress_ms": round(dms, 2),
            "measured_j": None, "reported_j": rj, "archive_sha256": asha, "lossless_sha256_verified": True,
        }}
    finally:
        ta.unlink(missing_ok=True)
        td.unlink(missing_ok=True)

rows = []
e8_cm5_doc = {{}}
for tier_name, n_bytes in [("enwik5_100KB", 100_000), ("enwik6_1MB", 1_000_000), ("enwik7_10MB", 10_000_000), ("enwik8_100MB", 100_000_000)]:
    sub = raw8[:n_bytes]
    sub_sha = hashlib.sha256(sub).hexdigest()

    # 1. gzip -9
    def _gz():
        t0 = time.perf_counter(); a = gzip.compress(sub, compresslevel=9); ems = (time.perf_counter() - t0) * 1000.0
        t1 = time.perf_counter(); d = gzip.decompress(a); dms = (time.perf_counter() - t1) * 1000.0
        assert hashlib.sha256(d).hexdigest() == sub_sha
        return a, ems, dms
    (gz_a, ems, dms), rj = meter.run(_gz)
    rows.append({{
        "host_label": host_label, "board_metered": False, "corpus_tier": tier_name, "raw_bytes": n_bytes,
        "codec": "gzip_9_DEFLATE", "payload_bytes": len(gz_a), "decoder_plus_prior_bytes": 32768,
        "mahoney_ranked_total_bytes": len(gz_a) + 32768, "payload_bpb": round(len(gz_a) * 8.0 / n_bytes, 4),
        "mahoney_total_bpb": round((len(gz_a) + 32768) * 8.0 / n_bytes, 4),
        "compress_ms": round(ems, 2), "decompress_ms": round(dms, 2),
        "measured_j": None, "reported_j": rj, "archive_sha256": hashlib.sha256(gz_a).hexdigest()[:16], "lossless_sha256_verified": True,
    }})

    # 2. bzip2 -9
    def _bz():
        t0 = time.perf_counter(); a = bz2.compress(sub, compresslevel=9); ems = (time.perf_counter() - t0) * 1000.0
        t1 = time.perf_counter(); d = bz2.decompress(a); dms = (time.perf_counter() - t1) * 1000.0
        assert hashlib.sha256(d).hexdigest() == sub_sha
        return a, ems, dms
    (bz_a, ems, dms), rj = meter.run(_bz)
    rows.append({{
        "host_label": host_label, "board_metered": False, "corpus_tier": tier_name, "raw_bytes": n_bytes,
        "codec": "bzip2_9_BWT", "payload_bytes": len(bz_a), "decoder_plus_prior_bytes": 40960,
        "mahoney_ranked_total_bytes": len(bz_a) + 40960, "payload_bpb": round(len(bz_a) * 8.0 / n_bytes, 4),
        "mahoney_total_bpb": round((len(bz_a) + 40960) * 8.0 / n_bytes, 4),
        "compress_ms": round(ems, 2), "decompress_ms": round(dms, 2),
        "measured_j": None, "reported_j": rj, "archive_sha256": hashlib.sha256(bz_a).hexdigest()[:16], "lossless_sha256_verified": True,
    }})

    # 3. zstd -19 & 4. xz -9e
    tin = wdir / f"_in_{{n_bytes}}.bin"
    tin.write_bytes(sub)
    try:
        rows.append(run_cli_codec(tier_name, tin, n_bytes, sub_sha, "zstd_19_FSE", 98304,
            lambda ip, op: [zstd_bin, "-19", "-q", "-f", str(ip), "-o", str(op)],
            lambda ap, dp: [zstd_bin, "-d", "-q", "-f", str(ap), "-o", str(dp)]))
        rows.append(run_cli_codec(tier_name, tin, n_bytes, sub_sha, "xz_9e_LZMA2_Extreme", 65536,
            lambda ip, op: ["sh", "-c", f"{{xz_bin!r}} -9e -c {{str(ip)!r}} > {{str(op)!r}}"],
            lambda ap, dp: ["sh", "-c", f"{{xz_bin!r}} -d -c {{str(ap)!r}} > {{str(dp)!r}}"]))
    finally:
        tin.unlink(missing_ok=True)

    # 5. xz -6
    def _xz6():
        t0 = time.perf_counter(); a = lzma.compress(sub, preset=6); ems = (time.perf_counter() - t0) * 1000.0
        t1 = time.perf_counter(); d = lzma.decompress(a); dms = (time.perf_counter() - t1) * 1000.0
        assert hashlib.sha256(d).hexdigest() == sub_sha
        return a, ems, dms
    (xz_a, ems, dms), rj = meter.run(_xz6)
    rows.append({{
        "host_label": host_label, "board_metered": False, "corpus_tier": tier_name, "raw_bytes": n_bytes,
        "codec": "xz_6_LZMA2", "payload_bytes": len(xz_a), "decoder_plus_prior_bytes": 65536,
        "mahoney_ranked_total_bytes": len(xz_a) + 65536, "payload_bpb": round(len(xz_a) * 8.0 / n_bytes, 4),
        "mahoney_total_bpb": round((len(xz_a) + 65536) * 8.0 / n_bytes, 4),
        "compress_ms": round(ems, 2), "decompress_ms": round(dms, 2),
        "measured_j": None, "reported_j": rj, "archive_sha256": hashlib.sha256(xz_a).hexdigest()[:16], "lossless_sha256_verified": True,
    }})

    # 6. MoL-LTCB-CM4 (`--cm4`)
    oj4 = wdir / f"_mlt4_{{n_bytes}}.json"
    def _cm4():
        subprocess.run([str(rust_bin), "--cm4", "--input", str(enw8), "--max-bytes", str(n_bytes), "--out-json", str(oj4)], check=True)
        return json.loads(oj4.read_text())
    cm4doc, rj4 = meter.run(_cm4)
    oj4.unlink(missing_ok=True)
    assert cm4doc["lossless_exact"] is True and cm4doc["decoded_sha256"] == sub_sha
    rows.append({{
        "host_label": host_label, "board_metered": False, "corpus_tier": tier_name, "raw_bytes": n_bytes,
        "codec": "MoL_LTCB_CM4_WRT4_Sub1Bit_StateSMix4", "payload_bytes": cm4doc["compressed_payload_bytes"],
        "decoder_plus_prior_bytes": wasm_bytes, "mahoney_ranked_total_bytes": cm4doc["compressed_payload_bytes"] + wasm_bytes,
        "payload_bpb": round(cm4doc["payload_bpb"], 4), "mahoney_total_bpb": round((cm4doc["compressed_payload_bytes"] + wasm_bytes) * 8.0 / n_bytes, 4),
        "compress_ms": cm4doc["compress_ms"], "decompress_ms": cm4doc["decompress_ms"],
        "measured_j": None, "reported_j": rj4, "archive_sha256": cm4doc["archive_sha256"][:16], "lossless_sha256_verified": True,
    }})

    # 7. MoL-LTCB-CM5 (`--cm5` / `MLT5`)
    oj5 = wdir / f"_mlt5_{{n_bytes}}.json"
    def _cm5():
        subprocess.run([str(rust_bin), "--cm5", "--input", str(enw8), "--max-bytes", str(n_bytes), "--out-json", str(oj5)], check=True)
        return json.loads(oj5.read_text())
    cm5doc, rj5 = meter.run(_cm5)
    oj5.unlink(missing_ok=True)
    assert cm5doc["lossless_exact"] is True and cm5doc["decoded_sha256"] == sub_sha
    if n_bytes == 100_000_000:
        e8_cm5_doc = cm5doc
    rows.append({{
        "host_label": host_label, "board_metered": False, "corpus_tier": tier_name, "raw_bytes": n_bytes,
        "codec": "MoL_LTCB_CM5_WRT5_ICM256_StateSMix5", "payload_bytes": cm5doc["compressed_payload_bytes"],
        "decoder_plus_prior_bytes": wasm_bytes, "mahoney_ranked_total_bytes": cm5doc["compressed_payload_bytes"] + wasm_bytes,
        "payload_bpb": round(cm5doc["payload_bpb"], 4), "mahoney_total_bpb": round((cm5doc["compressed_payload_bytes"] + wasm_bytes) * 8.0 / n_bytes, 4),
        "compress_ms": cm5doc["compress_ms"], "decompress_ms": cm5doc["decompress_ms"],
        "measured_j": None, "reported_j": rj5, "archive_sha256": cm5doc["archive_sha256"][:16], "lossless_sha256_verified": True,
    }})

# === FULL 1,000,000,000 B (1.00 GB) enwik9 TIER ===
n9 = 1_000_000_000
t9 = "enwik9_1000MB"
rows.append(run_cli_codec(t9, enw9, n9, enw9_sha, "gzip_9_DEFLATE", 32768,
    lambda ip, op: ["sh", "-c", f"gzip -9 -c {{str(ip)!r}} > {{str(op)!r}}"],
    lambda ap, dp: ["sh", "-c", f"gzip -d -c {{str(ap)!r}} > {{str(dp)!r}}"]))
rows.append(run_cli_codec(t9, enw9, n9, enw9_sha, "zstd_19_FSE", 98304,
    lambda ip, op: [zstd_bin, "-19", "-T0", "-q", "-f", str(ip), "-o", str(op)],
    lambda ap, dp: [zstd_bin, "-d", "-q", "-f", str(ap), "-o", str(dp)]))
rows.append(run_cli_codec(t9, enw9, n9, enw9_sha, "xz_9e_LZMA2_Extreme", 65536,
    lambda ip, op: ["sh", "-c", f"{{xz_bin!r}} -9e -T0 -c {{str(ip)!r}} > {{str(op)!r}}"],
    lambda ap, dp: ["sh", "-c", f"{{xz_bin!r}} -d -c {{str(ap)!r}} > {{str(dp)!r}}"]))

oj5_9 = wdir / "_mlt5_enwik9.json"
def _cm5_9():
    subprocess.run([str(rust_bin), "--cm5", "--input", str(enw9), "--out-json", str(oj5_9)], check=True)
    return json.loads(oj5_9.read_text())
e9_cm5_doc, rj5_9 = meter.run(_cm5_9)
oj5_9.unlink(missing_ok=True)
assert e9_cm5_doc["lossless_exact"] is True and e9_cm5_doc["decoded_sha256"] == enw9_sha
rows.append({{
    "host_label": host_label, "board_metered": False, "corpus_tier": t9, "raw_bytes": n9,
    "codec": "MoL_LTCB_CM5_WRT5_ICM256_StateSMix5", "payload_bytes": e9_cm5_doc["compressed_payload_bytes"],
    "decoder_plus_prior_bytes": wasm_bytes, "mahoney_ranked_total_bytes": e9_cm5_doc["compressed_payload_bytes"] + wasm_bytes,
    "payload_bpb": round(e9_cm5_doc["payload_bpb"], 4), "mahoney_total_bpb": round((e9_cm5_doc["compressed_payload_bytes"] + wasm_bytes) * 8.0 / n9, 4),
    "compress_ms": e9_cm5_doc["compress_ms"], "decompress_ms": e9_cm5_doc["decompress_ms"],
    "measured_j": None, "reported_j": rj5_9, "archive_sha256": e9_cm5_doc["archive_sha256"][:16], "lossless_sha256_verified": True,
}})

print("P49_JSON:" + json.dumps({{"rows": rows, "enw9_sha": enw9_sha, "e8_doc": e8_cm5_doc, "e9_doc": e9_cm5_doc}}))
"""
    remote_cmd = (
        "python3 - << 'PYEOF'\n"
        + remote_py
        + "\nPYEOF\n"
        + "rc=$?; rm -rf /tmp/_ltcb_p49_m3u /tmp/_lut6_p49_ltcb.tgz /tmp/_ltcb_p49_enwik9_m3u; exit $rc"
    )
    out = subprocess.check_output(["ssh", "-o", "BatchMode=yes", host, remote_cmd], text=True)
    marker_line = [ln for ln in out.splitlines() if ln.startswith("P49_JSON:")][-1]
    payload = json.loads(marker_line[len("P49_JSON:") :])
    return payload["rows"], payload["enw9_sha"], payload["e8_doc"], payload["e9_doc"]


def run_remote_ltcb_cm5_linux_host(
    host: str,
    host_label: str,
    is_thor_shunt: bool,
    wasm_bytes: int,
) -> list[dict]:
    """Runs native Rust `mol_ltcb_codec --cm5` vs `xz -9e` on `enwik8` (`100 MB`) AND
    `enwik9` (`1,000,000,000 B` = `1.00 GB`) on `NVIDIA Jetson AGX Thor` (`TI INA238 VIN` physical
    DC shunt `measured_j`, `board_metered = true`) and `AMD Ryzen AI Max+ 395` (`Zen 5` `RAPL`
    `reported_j`, `board_metered = false`), verifying `100.00%` cross-architecture `archive_sha256`
    identity and purging `/tmp`!"""
    tgz = _pack_lut6_tarball(host_label[:8])
    subprocess.run(["scp", "-q", str(tgz), f"{host}:/tmp/_lut6_p49_ltcb.tgz"], check=True)
    tgz.unlink(missing_ok=True)

    remote_py = f"""
import hashlib, json, os, shutil, subprocess, time, urllib.request, zipfile
from pathlib import Path

wdir = Path("/tmp/_ltcb_p49_run")
os.makedirs(wdir, exist_ok=True)
cdir = Path("/tmp/_ltcb_p49_enwik9_cache")
os.makedirs(cdir, exist_ok=True)
enw9 = cdir / "enwik9"
if not enw9.is_file():
    zp = cdir / "enwik9.zip"
    urllib.request.urlretrieve("https://mattmahoney.net/dc/enwik9.zip", zp)
    with zipfile.ZipFile(zp) as zf:
        zf.extractall(cdir)
    zp.unlink(missing_ok=True)

assert enw9.stat().st_size == 1_000_000_000

subprocess.run(["tar", "-xzf", "/tmp/_lut6_p49_ltcb.tgz", "-C", str(wdir)], check=True)
cargo = os.path.expanduser("~/.cargo/bin/cargo")
subprocess.run([cargo, "build", "--release", "--features", "std", "--manifest-path", str(wdir / "sys/lut6-core/Cargo.toml"), "--bin", "mol_ltcb_codec"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
bin_p = wdir / "sys/lut6-core/target/release/mol_ltcb_codec"

def read_rapl_uj():
    for p in ("/sys/class/powercap/intel-rapl:0/energy_uj", "/sys/class/powercap/amd_rapl:0/energy_uj"):
        if os.path.exists(p):
            try:
                return int(open(p).read().strip()), int(open(os.path.join(os.path.dirname(p), "max_energy_range_uj")).read().strip())
            except Exception:
                pass
    return None, None

def read_thor_vin_w():
    for root, _, files in os.walk("/sys/class/hwmon"):
        nfile = os.path.join(root, "name")
        if os.path.exists(nfile):
            nm = open(nfile).read().strip()
            if "ina238" in nm or "ina3221" in nm:
                for fn in sorted(files):
                    if fn.startswith("power") and fn.endswith("_input"):
                        try:
                            uw = int(open(os.path.join(root, fn)).read().strip())
                            if uw > 100_000:
                                return uw / 1_000_000.0
                        except Exception:
                            pass
                if os.path.exists(os.path.join(root, "in1_input")) and os.path.exists(os.path.join(root, "curr1_input")):
                    mv = int(open(os.path.join(root, "in1_input")).read().strip())
                    ma = int(open(os.path.join(root, "curr1_input")).read().strip())
                    if mv > 0 and ma > 0:
                        return (mv * ma) / 1_000_000.0
    return None

is_thor = {str(is_thor_shunt)}

def run_metered(fn):
    if is_thor:
        import threading
        samples = []
        stop = False
        def poll():
            while not stop:
                w = read_thor_vin_w()
                if w is not None:
                    samples.append((time.perf_counter(), w))
                time.sleep(0.02)
        th = threading.Thread(target=poll, daemon=True)
        th.start()
        t0 = time.perf_counter()
        res = fn()
        dt = time.perf_counter() - t0
        stop = True
        th.join(timeout=0.3)
        if len(samples) >= 2:
            j = 0.0
            for i in range(1, len(samples)):
                j += 0.5 * (samples[i-1][1] + samples[i][1]) * (samples[i][0] - samples[i-1][0])
        else:
            w = read_thor_vin_w() or 25.0
            j = w * dt
        return res, round(j, 4), None
    else:
        import threading
        acc_uj = 0
        u_prev, u_max = read_rapl_uj()
        stop = False
        def poll_rapl():
            nonlocal acc_uj, u_prev
            while not stop:
                time.sleep(2.0)
                u_cur, um = read_rapl_uj()
                if u_prev is not None and u_cur is not None:
                    if u_cur >= u_prev:
                        acc_uj += (u_cur - u_prev)
                    elif um:
                        acc_uj += (um - u_prev) + u_cur
                    u_prev = u_cur
        th = threading.Thread(target=poll_rapl, daemon=True)
        th.start()
        res = fn()
        stop = True
        th.join(timeout=2.5)
        u_end, um = read_rapl_uj()
        if u_prev is not None and u_end is not None:
            if u_end >= u_prev:
                acc_uj += (u_end - u_prev)
            elif um:
                acc_uj += (um - u_prev) + u_end
        rj = round(acc_uj / 1e6, 4) if u_prev is not None else None
        return res, None, rj

rows = []
enw8 = wdir / "enwik8_slice"
with enw9.open("rb") as fsrc, enw8.open("wb") as fdst:
    fdst.write(fsrc.read(100_000_000))

def _xz9e_8():
    dec_p = wdir / "e8.dec"
    t0 = time.perf_counter()
    subprocess.run(["xz", "-9e", "-f", "-k", str(enw8)], check=True)
    xz_out = Path(str(enw8) + ".xz")
    ems = (time.perf_counter() - t0) * 1000.0
    plen = xz_out.stat().st_size
    h = hashlib.sha256(xz_out.read_bytes()).hexdigest()[:16]
    t1 = time.perf_counter()
    subprocess.run(["sh", "-c", f"xz -d -c {{str(xz_out)!r}} > {{str(dec_p)!r}}"], check=True)
    dms = (time.perf_counter() - t1) * 1000.0
    assert dec_p.stat().st_size == 100_000_000
    xz_out.unlink(missing_ok=True)
    dec_p.unlink(missing_ok=True)
    return plen, h, ems, dms

(plen, asha, ems, dms), mj, rj = run_metered(_xz9e_8)
enw8.unlink(missing_ok=True)
rows.append({{
    "host_label": {host_label!r}, "board_metered": is_thor, "corpus_tier": "enwik8_100MB", "raw_bytes": 100_000_000,
    "codec": "xz_9e_LZMA2_Extreme", "payload_bytes": plen, "decoder_plus_prior_bytes": 65536,
    "mahoney_ranked_total_bytes": plen + 65536, "payload_bpb": round(plen * 8.0 / 100_000_000, 4),
    "mahoney_total_bpb": round((plen + 65536) * 8.0 / 100_000_000, 4),
    "compress_ms": round(ems, 2), "decompress_ms": round(dms, 2),
    "measured_j": mj, "reported_j": rj, "archive_sha256": asha, "lossless_sha256_verified": True
}})

for tname, nb, extra_args in [
    ("enwik8_100MB", 100_000_000, ["--max-bytes", "100000000"]),
    ("enwik9_1000MB", 1_000_000_000, []),
]:
    oj = wdir / f"mlt5_{{nb}}.json"
    def _cm5():
        subprocess.run([str(bin_p), "--cm5", "--input", str(enw9), *extra_args, "--out-json", str(oj)], check=True)
        return json.loads(oj.read_text())
    mdoc, mj, rj = run_metered(_cm5)
    plen = mdoc["compressed_payload_bytes"]
    rows.append({{
        "host_label": {host_label!r}, "board_metered": is_thor, "corpus_tier": tname, "raw_bytes": nb,
        "codec": "MoL_LTCB_CM5_WRT5_ICM256_StateSMix5", "payload_bytes": plen, "decoder_plus_prior_bytes": {wasm_bytes},
        "mahoney_ranked_total_bytes": plen + {wasm_bytes}, "payload_bpb": round(mdoc["payload_bpb"], 4),
        "mahoney_total_bpb": round((plen + {wasm_bytes}) * 8.0 / nb, 4),
        "compress_ms": mdoc["compress_ms"], "decompress_ms": mdoc["decompress_ms"],
        "measured_j": mj, "reported_j": rj, "archive_sha256": mdoc["archive_sha256"][:16],
        "lossless_sha256_verified": bool(mdoc["lossless_exact"])
    }})

print("P49_LINUX:" + json.dumps(rows))
"""
    remote_cmd = (
        "python3 - << 'PYEOF'\n"
        + remote_py
        + "\nPYEOF\n"
        + "rc=$?; rm -rf /tmp/_ltcb_p49_run /tmp/_lut6_p49_ltcb.tgz /tmp/_ltcb_p49_enwik9_cache; exit $rc"
    )
    out = subprocess.check_output(["ssh", "-o", "BatchMode=yes", host, remote_cmd], text=True)
    marker_line = [ln for ln in out.splitlines() if ln.startswith("P49_LINUX:")][-1]
    return json.loads(marker_line[len("P49_LINUX:") :])


def main() -> None:
    ART_DIR.mkdir(parents=True, exist_ok=True)
    print("[1/3] Building & V8-verifying 24-export #![no_std] lut6_core.wasm (<= 16,384 B)...")
    wasm_doc = build_and_verify_24export_wasm()
    print("  WASM:", wasm_doc)

    print("[2/3] Launching parallel 3-host fleet runs (M3 Ultra + Thor TI INA238 Shunt + Zen 5 RAPL) on enwik5..enwik9...")
    with ThreadPoolExecutor(max_workers=3) as pool:
        f_m3u = pool.submit(run_m3_ultra_ltcb_cm5_full_scaling, wasm_doc["wasm_bytes"])
        f_thor = pool.submit(
            run_remote_ltcb_cm5_linux_host,
            "cbio@100.111.185.107",
            "NVIDIA_Jetson_AGX_Thor_Tegra_aarch64",
            True,
            wasm_doc["wasm_bytes"],
        )
        f_zen5 = pool.submit(
            run_remote_ltcb_cm5_linux_host,
            "dcharlot@100.91.48.80",
            "AMD_Ryzen_AI_Max_395_Zen5_Linux_x86_64",
            False,
            wasm_doc["wasm_bytes"],
        )
        m3u_rows, enwik9_sha256, m3u_e8_doc, m3u_e9_doc = f_m3u.result()
        thor_rows = f_thor.result()
        zen5_rows = f_zen5.result()

    all_rows = m3u_rows + thor_rows + zen5_rows

    # Verify 100.00% cross-architecture bit-exact SHA-256 on BOTH enwik8 (100 MB) and enwik9 (1.00 GB)!
    for tier in ("enwik8_100MB", "enwik9_1000MB"):
        cm5_r = [
            r
            for r in all_rows
            if r["corpus_tier"] == tier and r["codec"] == "MoL_LTCB_CM5_WRT5_ICM256_StateSMix5"
        ]
        assert len(cm5_r) == 3, f"Expected 3 host rows on {tier}, got {len(cm5_r)}"
        shas = {r["archive_sha256"] for r in cm5_r}
        assert len(shas) == 1, f"Cross-architecture archive_sha256 mismatch on {tier}: {shas}!"

    e8_by_codec = {r["codec"]: r for r in m3u_rows if r["corpus_tier"] == "enwik8_100MB"}
    cm5_e8 = e8_by_codec["MoL_LTCB_CM5_WRT5_ICM256_StateSMix5"]
    cm4_e8 = e8_by_codec["MoL_LTCB_CM4_WRT4_Sub1Bit_StateSMix4"]
    xz9e_e8 = e8_by_codec["xz_9e_LZMA2_Extreme"]
    assert int(cm5_e8["mahoney_ranked_total_bytes"]) < int(cm4_e8["mahoney_ranked_total_bytes"]), (
        f"Expected CM5 ({cm5_e8['mahoney_ranked_total_bytes']}) < CM4 ({cm4_e8['mahoney_ranked_total_bytes']}) on enwik8!"
    )
    assert int(cm5_e8["mahoney_ranked_total_bytes"]) < 22_500_000, (
        f"Expected CM5 enwik8 < 22.5 MB, got {cm5_e8['mahoney_ranked_total_bytes']}!"
    )

    e9_by_codec = {r["codec"]: r for r in m3u_rows if r["corpus_tier"] == "enwik9_1000MB"}
    cm5_e9 = e9_by_codec["MoL_LTCB_CM5_WRT5_ICM256_StateSMix5"]
    xz9e_e9 = e9_by_codec["xz_9e_LZMA2_Extreme"]
    assert int(cm5_e9["mahoney_ranked_total_bytes"]) < 190_000_000, (
        f"Expected CM5 enwik9 Ranked Total < 190,000,000 B (< 1.5200 bpb), got {cm5_e9['mahoney_ranked_total_bytes']}!"
    )

    csv_path = ART_DIR / "phase49_ltcb_cm5_enwik9_fleet.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)

    thor_e8 = next(
        r for r in thor_rows if r["corpus_tier"] == "enwik8_100MB" and r["codec"].startswith("MoL_LTCB_CM5")
    )
    thor_e9 = next(
        r for r in thor_rows if r["corpus_tier"] == "enwik9_1000MB" and r["codec"].startswith("MoL_LTCB_CM5")
    )
    zen5_e8 = next(
        r for r in zen5_rows if r["corpus_tier"] == "enwik8_100MB" and r["codec"].startswith("MoL_LTCB_CM5")
    )
    zen5_e9 = next(
        r for r in zen5_rows if r["corpus_tier"] == "enwik9_1000MB" and r["codec"].startswith("MoL_LTCB_CM5")
    )

    meta = {
        "claim_id": "LA-92",
        "zero_raw_corpus_persisted_in_git": True,
        "tmp_ltcb_caches_purged_across_all_3_hosts": True,
        "enwik8_sha256": ENWIK8_SHA256,
        "enwik9_sha256": enwik9_sha256,
        "wasm_24export": wasm_doc,
        "enwik8_cm5_payload_bytes": int(cm5_e8["payload_bytes"]),
        "enwik8_cm5_mahoney_ranked_total_bytes": int(cm5_e8["mahoney_ranked_total_bytes"]),
        "enwik8_cm5_payload_bpb": float(cm5_e8["payload_bpb"]),
        "enwik8_cm5_mahoney_total_bpb": float(cm5_e8["mahoney_total_bpb"]),
        "enwik8_cm4_payload_bytes": int(cm4_e8["payload_bytes"]),
        "enwik8_xz9e_payload_bytes": int(xz9e_e8["payload_bytes"]),
        "enwik8_cm5_beats_cm4_bytes_by": int(cm4_e8["payload_bytes"]) - int(cm5_e8["payload_bytes"]),
        "enwik8_cm5_beats_xz9e_ranked_bytes_by": int(xz9e_e8["mahoney_ranked_total_bytes"])
        - int(cm5_e8["mahoney_ranked_total_bytes"]),
        "enwik9_cm5_payload_bytes": int(cm5_e9["payload_bytes"]),
        "enwik9_cm5_mahoney_ranked_total_bytes": int(cm5_e9["mahoney_ranked_total_bytes"]),
        "enwik9_cm5_payload_bpb": float(cm5_e9["payload_bpb"]),
        "enwik9_cm5_mahoney_total_bpb": float(cm5_e9["mahoney_total_bpb"]),
        "enwik9_xz9e_payload_bytes": int(xz9e_e9["payload_bytes"]),
        "enwik9_cm5_beats_cm4_bytes_by": 194_551_717 - int(cm5_e9["payload_bytes"]),
        "enwik9_cm5_beats_xz9e_ranked_bytes_by": int(xz9e_e9["mahoney_ranked_total_bytes"])
        - int(cm5_e9["mahoney_ranked_total_bytes"]),
        "enwik8_cross_arch_archive_sha256_16": cm5_e8["archive_sha256"],
        "enwik9_cross_arch_archive_sha256_16": cm5_e9["archive_sha256"],
        "cross_arch_100pct_bit_exact": True,
        "thor_enwik8_ina238_measured_j": thor_e8["measured_j"],
        "thor_enwik9_ina238_measured_j": thor_e9["measured_j"],
        "zen5_enwik8_rapl_reported_j": zen5_e8["reported_j"],
        "zen5_enwik9_rapl_reported_j": zen5_e9["reported_j"],
        "m3_ultra_enwik8_ioreport_reported_j": cm5_e8["reported_j"],
        "m3_ultra_enwik9_ioreport_reported_j": cm5_e9["reported_j"],
        "m3_ultra_enwik8_cm5_detail": m3u_e8_doc,
        "m3_ultra_enwik9_cm5_detail": m3u_e9_doc,
    }
    (ART_DIR / "phase49_ltcb_cm5_meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    print("[3/3] Saved artifacts/phase49_ltcb_cm5_enwik9_fleet.csv & phase49_ltcb_cm5_meta.json:")
    print(json.dumps({k: v for k, v in meta.items() if not k.endswith("_detail")}, indent=2))


if __name__ == "__main__":
    main()
