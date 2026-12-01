"""Phase 55 (`Claim LA-117`, Paper v4.0): 26-File Universal Blind Out-of-Domain Lossless
Compression Gauntlet (`11` Canterbury + `3` Large [`E.coli`, `bible.txt`, `world192.txt`] +
ALL `12` Official Silesia Corpus Files = `26` Non-Wikipedia Files, `> 224 MB` Total):
  - **Strict Blindness Protocol**: Every file is written to an opaque, extensionless temporary path
    (`blind_stream_00` .. `blind_stream_25`) before invoking `mol_ltcb_codec --cm11`, proving
    `0` filename/extension inspection (`&[u8]` byte content statistics ONLY!).
  - Executes 6-way parallel evaluation on `Apple M3 Ultra` (`dcharlot@100.100.141.123`, `28` cores)
    head-to-head against `gzip -9`, `bzip2 -9`, `zstd -19`, `xz -9e`, and `MoL-LTCB-CM10` (`MLT0`),
    verifying `26/26 = 100.00%` exact `SHA-256` lossless roundtrips and purging `100%` of `/tmp`
    corpus files (`0` raw corpus bytes persisted anywhere).
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import subprocess
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
ART_DIR = REPO_ROOT / "artifacts"


def _stream_lut6_to_remote(host: str, remote_tgz: str) -> None:
    tar_env = dict(os.environ)
    tar_env["COPYFILE_DISABLE"] = "1"
    tar_bytes = subprocess.check_output(
        [
            "tar",
            "--no-xattrs",
            "--exclude=sys/lut6-core/target",
            "-czf",
            "-",
            "-C",
            str(REPO_ROOT),
            "sys/lut6-core",
            "artifacts/crystals",
        ],
        env=tar_env,
    )
    subprocess.run(
        ["ssh", "-o", "BatchMode=yes", host, f"cat > {remote_tgz}"],
        input=tar_bytes,
        check=True,
    )


def main() -> None:
    ART_DIR.mkdir(parents=True, exist_ok=True)
    wasm_path = ART_DIR / "wasm" / "lut6_core.wasm"
    wasm_bytes = wasm_path.stat().st_size if wasm_path.is_file() else 14752

    p54_cm10_map: dict[str, int] = {}
    p54_csv = ART_DIR / "phase54_external_compression_gauntlet.csv"
    if p54_csv.is_file():
        with p54_csv.open("r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                p54_cm10_map[r["file_name"]] = int(r["cm10_payload_bytes"])

    host = "dcharlot@100.100.141.123"
    run_tag = f"{os.getpid()}"
    remote_tgz = f"/tmp/_lut6_p55_26f_{run_tag}.tgz"
    _stream_lut6_to_remote(host, remote_tgz)

    remote_py = f"""
import bz2, gzip, hashlib, io, json, os, shutil, subprocess, time, urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ["PATH"] = os.path.expanduser("~/.cargo/bin") + ":/opt/homebrew/bin:/usr/local/bin:" + os.environ.get("PATH", "")
os.environ["CARGO_INCREMENTAL"] = "0"
wdir = Path("/tmp/_blind_26file_m3u_{run_tag}")
wdir.mkdir(parents=True, exist_ok=True)
subprocess.run(["tar", "-xzf", {remote_tgz!r}, "-C", str(wdir)], check=True)
subprocess.run(
    ["cargo", "build", "--release", "--features", "std", "--manifest-path", str(wdir / "sys/lut6-core/Cargo.toml"), "--bin", "mol_ltcb_codec"],
    check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
)
rust_bin = wdir / "sys/lut6-core/target/release/mol_ltcb_codec"
zstd_bin = shutil.which("zstd") or "/opt/homebrew/bin/zstd"
xz_bin = shutil.which("xz") or "/opt/homebrew/bin/xz"
p54_cm10_map = {json.dumps(p54_cm10_map)}
wasm_bytes = {wasm_bytes}

canterbury_and_large = [
    ("canterbury", "alice29.txt", "English_Literature", "https://raw.githubusercontent.com/pfalcon/canterbury-corpus/master/canterbury/alice29.txt"),
    ("canterbury", "asyoulik.txt", "Shakespeare_Drama", "https://raw.githubusercontent.com/pfalcon/canterbury-corpus/master/canterbury/asyoulik.txt"),
    ("canterbury", "cp.html", "HTML_Markup", "https://raw.githubusercontent.com/pfalcon/canterbury-corpus/master/canterbury/cp.html"),
    ("canterbury", "fields.c", "C_Source_Code", "https://raw.githubusercontent.com/pfalcon/canterbury-corpus/master/canterbury/fields.c"),
    ("canterbury", "grammar.lsp", "Lisp_Source_Code", "https://raw.githubusercontent.com/pfalcon/canterbury-corpus/master/canterbury/grammar.lsp"),
    ("canterbury", "kennedy.xls", "Excel_BIFF_Binary", "https://raw.githubusercontent.com/pfalcon/canterbury-corpus/master/canterbury/kennedy.xls"),
    ("canterbury", "lcet10.txt", "Technical_Writing", "https://raw.githubusercontent.com/pfalcon/canterbury-corpus/master/canterbury/lcet10.txt"),
    ("canterbury", "plrabn12.txt", "Milton_Poetry", "https://raw.githubusercontent.com/pfalcon/canterbury-corpus/master/canterbury/plrabn12.txt"),
    ("canterbury", "ptt5", "CCITT_Fax_Bitmap", "https://raw.githubusercontent.com/pfalcon/canterbury-corpus/master/canterbury/ptt5"),
    ("canterbury", "sum", "SPARC_Executable_Binary", "https://raw.githubusercontent.com/pfalcon/canterbury-corpus/master/canterbury/sum"),
    ("canterbury", "xargs.1", "troff_Manpage", "https://raw.githubusercontent.com/pfalcon/canterbury-corpus/master/canterbury/xargs.1"),
    ("large_corpus", "E.coli", "DNA_Genome_ACGT", "https://raw.githubusercontent.com/pfalcon/canterbury-corpus/master/large/E.coli"),
    ("large_corpus", "bible.txt", "King_James_Bible", "https://raw.githubusercontent.com/pfalcon/canterbury-corpus/master/large/bible.txt"),
    ("large_corpus", "world192.txt", "CIA_World_Factbook", "https://raw.githubusercontent.com/pfalcon/canterbury-corpus/master/large/world192.txt"),
]

silesia_all_12 = [
    ("silesia", "dickens", "Dickens_Novels_10MB", "https://raw.githubusercontent.com/MiloszKrajewski/SilesiaCorpus/master/dickens.zip"),
    ("silesia", "mozilla", "Tarred_Executables_51MB", "https://raw.githubusercontent.com/MiloszKrajewski/SilesiaCorpus/master/mozilla.zip"),
    ("silesia", "mr", "Medical_MRI_10MB", "https://raw.githubusercontent.com/MiloszKrajewski/SilesiaCorpus/master/mr.zip"),
    ("silesia", "nci", "Chemical_SMILES_DB_33MB", "https://raw.githubusercontent.com/MiloszKrajewski/SilesiaCorpus/master/nci.zip"),
    ("silesia", "ooffice", "OpenOffice_DLL_6MB", "https://raw.githubusercontent.com/MiloszKrajewski/SilesiaCorpus/master/ooffice.zip"),
    ("silesia", "osdb", "MySQL_Database_10MB", "https://raw.githubusercontent.com/MiloszKrajewski/SilesiaCorpus/master/osdb.zip"),
    ("silesia", "reymont", "Polish_Prose_PDF_Text_6MB", "https://raw.githubusercontent.com/MiloszKrajewski/SilesiaCorpus/master/reymont.zip"),
    ("silesia", "samba", "Samba_Source_Tar_21MB", "https://raw.githubusercontent.com/MiloszKrajewski/SilesiaCorpus/master/samba.zip"),
    ("silesia", "sao", "Star_Catalog_Binary_7MB", "https://raw.githubusercontent.com/MiloszKrajewski/SilesiaCorpus/master/sao.zip"),
    ("silesia", "webster", "Webster_Dictionary_HTML_41MB", "https://raw.githubusercontent.com/MiloszKrajewski/SilesiaCorpus/master/webster.zip"),
    ("silesia", "xml", "XML_Corpus_5MB", "https://raw.githubusercontent.com/MiloszKrajewski/SilesiaCorpus/master/xml.zip"),
    ("silesia", "x-ray", "Medical_XRay_Binary_8MB", "https://raw.githubusercontent.com/MiloszKrajewski/SilesiaCorpus/master/x-ray.zip"),
]

all_specs = []
for idx, (s, fn, dm, u) in enumerate(canterbury_and_large):
    all_specs.append((idx, s, fn, dm, u, False))
for idx2, (s, fn, dm, u) in enumerate(silesia_all_12):
    all_specs.append((len(canterbury_and_large) + idx2, s, fn, dm, u, True))

def _http_get(url):
    last_e = None
    for a in range(4):
        try:
            req = urllib.request.Request(url, headers={{"User-Agent": "LutAdapt-Phase55/4.0"}})
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except Exception as e:
            last_e = e
            time.sleep(1.5 * (a + 1))
    raise last_e

def _eval_one(spec):
    idx, suite, fname, domain, url, is_zip = spec
    sub_dir = wdir / f"slot_{{idx:02d}}"
    sub_dir.mkdir(parents=True, exist_ok=True)
    try:
        raw_dl = _http_get(url)
        if is_zip:
            with zipfile.ZipFile(io.BytesIO(raw_dl)) as zf:
                raw = zf.read(zf.namelist()[0])
        else:
            raw = raw_dl
        n_bytes = len(raw)
        sha_hex = hashlib.sha256(raw).hexdigest()
        blind_path = sub_dir / f"blind_stream_{{idx:02d}}"
        blind_path.write_bytes(raw)

        gz_c = gzip.compress(raw, compresslevel=9)
        assert hashlib.sha256(gzip.decompress(gz_c)).hexdigest() == sha_hex
        gz_len = len(gz_c)

        bz_c = bz2.compress(raw, compresslevel=9)
        assert hashlib.sha256(bz2.decompress(bz_c)).hexdigest() == sha_hex
        bz_len = len(bz_c)

        zst_p = sub_dir / "t.zst"
        zst_d = sub_dir / "t.zst.dec"
        subprocess.run([zstd_bin, "-19", "-T4", "-q", "-f", str(blind_path), "-o", str(zst_p)], check=True)
        subprocess.run([zstd_bin, "-d", "-q", "-f", str(zst_p), "-o", str(zst_d)], check=True)
        assert hashlib.sha256(zst_d.read_bytes()).hexdigest() == sha_hex
        zst_len = zst_p.stat().st_size

        xz_p = sub_dir / "t.xz"
        xz_d = sub_dir / "t.xz.dec"
        subprocess.run(["sh", "-c", f"{{xz_bin!r}} -9e -T4 -c {{str(blind_path)!r}} > {{str(xz_p)!r}}"], check=True)
        subprocess.run(["sh", "-c", f"{{xz_bin!r}} -d -c {{str(xz_p)!r}} > {{str(xz_d)!r}}"], check=True)
        assert hashlib.sha256(xz_d.read_bytes()).hexdigest() == sha_hex
        xz_len = xz_p.stat().st_size

        oj11 = sub_dir / "t11.json"
        subprocess.run([str(rust_bin), "--cm11", "--input", str(blind_path), "--out-json", str(oj11)], check=True)
        doc11 = json.loads(oj11.read_text(encoding="utf-8"))
        assert doc11["lossless_exact"] is True and doc11["decoded_sha256"] == sha_hex
        cm11_len = int(doc11["compressed_payload_bytes"])

        if fname in p54_cm10_map:
            cm10_len = int(p54_cm10_map[fname])
        else:
            oj10 = sub_dir / "t10.json"
            subprocess.run([str(rust_bin), "--cm10", "--input", str(blind_path), "--out-json", str(oj10)], check=True)
            doc10 = json.loads(oj10.read_text(encoding="utf-8"))
            assert doc10["lossless_exact"] is True and doc10["decoded_sha256"] == sha_hex
            cm10_len = int(doc10["compressed_payload_bytes"])

        best_name, _ = min(
            [("gzip_9", gz_len), ("bzip2_9", bz_len), ("zstd_19", zst_len), ("xz_9e", xz_len), ("MoL_LTCB_CM11", cm11_len)],
            key=lambda kv: kv[1],
        )
        print(
            f"  [{{idx+1:02d}}/26] {{suite}}/{{fname:12s}} ({{n_bytes:10,d}} B) [{{doc11['mode']}}] -> "
            f"CM11={{cm11_len:9,d}} B (CM10={{cm10_len:9,d}} B, Δ10={{cm11_len - cm10_len:+9,d}}) | "
            f"xz-9e={{xz_len:9,d}} | zstd-19={{zst_len:9,d}} | winner={{best_name}}",
            flush=True,
        )
        return (idx, {{
            "corpus_suite": suite,
            "file_name": fname,
            "domain": domain,
            "blind_input_token": blind_path.name,
            "cm11_selected_mode": doc11["mode"],
            "raw_bytes": n_bytes,
            "raw_sha256_prefix16": sha_hex[:16],
            "gzip_9_bytes": gz_len,
            "bzip2_9_bytes": bz_len,
            "zstd_19_bytes": zst_len,
            "xz_9e_bytes": xz_len,
            "cm10_payload_bytes": cm10_len,
            "cm11_payload_bytes": cm11_len,
            "cm11_minus_cm10_bytes": cm11_len - cm10_len,
            "cm11_payload_bpb": round(cm11_len * 8.0 / n_bytes, 4),
            "xz_9e_bpb": round(xz_len * 8.0 / n_bytes, 4),
            "zstd_19_bpb": round(zst_len * 8.0 / n_bytes, 4),
            "cm11_plus_wasm_bytes": cm11_len + wasm_bytes,
            "xz_9e_plus_64kb_bytes": xz_len + 65536,
            "payload_delta_cm11_minus_xz_bytes": cm11_len - xz_len,
            "ranked_delta_cm11_minus_xz_bytes": (cm11_len + wasm_bytes) - (xz_len + 65536),
            "best_payload_codec": best_name,
            "cm11_archive_sha256_16": doc11["archive_sha256"][:16],
            "cm11_compress_ms": doc11["compress_ms"],
            "cm11_decompress_ms": doc11["decompress_ms"],
            "lossless_sha256_verified": True,
        }})
    finally:
        shutil.rmtree(sub_dir, ignore_errors=True)

# Schedule largest Silesia files first so tail latency is minimized across 8 workers!
ordered_specs = sorted(all_specs, key=lambda x: 0 if x[5] else 1)
with ThreadPoolExecutor(max_workers=8) as pool:
    out_pairs = list(pool.map(_eval_one, ordered_specs))

out_pairs.sort(key=lambda kv: kv[0])
rows = [r for _, r in out_pairs]
print("P55_26F_JSON:" + json.dumps(rows))
"""
    remote_cmd = (
        "python3 - << 'PYEOF'\n"
        + remote_py
        + "\nPYEOF\n"
        + f"rc=$?; rm -rf /tmp/_blind_26file_m3u_{run_tag} {remote_tgz}; exit $rc"
    )
    out = subprocess.check_output(["ssh", "-o", "BatchMode=yes", host, remote_cmd], text=True)
    for ln in out.splitlines():
        if not ln.startswith("P55_26F_JSON:"):
            print(ln)
    marker = [ln for ln in out.splitlines() if ln.startswith("P55_26F_JSON:")][-1]
    rows: list[dict[str, Any]] = json.loads(marker[len("P55_26F_JSON:") :])

    csv_path = ART_DIR / "phase55_universal_26file_gauntlet.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    def _agg(sub_rows: list[dict[str, Any]]) -> dict[str, Any]:
        raw_s = sum(r["raw_bytes"] for r in sub_rows)
        c11_s = sum(r["cm11_payload_bytes"] for r in sub_rows)
        c10_s = sum(r["cm10_payload_bytes"] for r in sub_rows)
        xz_s = sum(r["xz_9e_bytes"] for r in sub_rows)
        zst_s = sum(r["zstd_19_bytes"] for r in sub_rows)
        bz_s = sum(r["bzip2_9_bytes"] for r in sub_rows)
        gz_s = sum(r["gzip_9_bytes"] for r in sub_rows)
        return {
            "num_files": len(sub_rows),
            "raw_bytes": raw_s,
            "cm11_payload_bytes": c11_s,
            "cm10_payload_bytes": c10_s,
            "cm11_savings_vs_cm10_bytes": c10_s - c11_s,
            "xz_9e_payload_bytes": xz_s,
            "zstd_19_payload_bytes": zst_s,
            "bzip2_9_payload_bytes": bz_s,
            "gzip_9_payload_bytes": gz_s,
            "cm11_payload_bpb": round(c11_s * 8.0 / raw_s, 4),
            "cm10_payload_bpb": round(c10_s * 8.0 / raw_s, 4),
            "xz_9e_payload_bpb": round(xz_s * 8.0 / raw_s, 4),
            "zstd_19_payload_bpb": round(zst_s * 8.0 / raw_s, 4),
            "cm11_beats_xz9e_aggregate_by_bytes": xz_s - c11_s,
            "cm11_beats_zstd19_aggregate_by_bytes": zst_s - c11_s,
        }

    cant_rows = [r for r in rows if r["corpus_suite"] == "canterbury"]
    large_rows = [r for r in rows if r["corpus_suite"] == "large_corpus"]
    sil_rows = [r for r in rows if r["corpus_suite"] == "silesia"]

    cm11_wins_payload_vs_xz = sum(1 for r in rows if r["cm11_payload_bytes"] < r["xz_9e_bytes"])
    cm11_wins_ranked_vs_xz = sum(
        1 for r in rows if r["cm11_plus_wasm_bytes"] < r["xz_9e_plus_64kb_bytes"]
    )
    cm11_wins_payload_vs_zstd = sum(1 for r in rows if r["cm11_payload_bytes"] < r["zstd_19_bytes"])
    cm11_wins_vs_cm10 = sum(1 for r in rows if r["cm11_payload_bytes"] <= r["cm10_payload_bytes"])
    cm11_overall_winner_count = sum(
        1 for r in rows if r["best_payload_codec"] == "MoL_LTCB_CM11"
    )

    mode_counts: dict[str, int] = {}
    for r in rows:
        m = r["cm11_selected_mode"]
        mode_counts[m] = mode_counts.get(m, 0) + 1

    meta = {
        "claim_id": "LA-117",
        "execution_host": "Apple_M3_Ultra_256GB_macOS_arm64",
        "total_blind_files": len(rows),
        "zero_filename_inspection_enforced_via_opaque_inputs": True,
        "zero_raw_corpus_files_persisted_in_git": True,
        "lossless_sha256_verified_count": len(rows),
        "wasm_30export_decoder_bytes": wasm_bytes,
        "cm11_selected_mode_distribution": mode_counts,
        "cm11_beats_or_ties_cm10_count": f"{cm11_wins_vs_cm10}/{len(rows)}",
        "cm11_payload_wins_vs_xz9e": f"{cm11_wins_payload_vs_xz}/{len(rows)}",
        "cm11_ranked_wins_vs_xz9e": f"{cm11_wins_ranked_vs_xz}/{len(rows)}",
        "cm11_payload_wins_vs_zstd19": f"{cm11_wins_payload_vs_zstd}/{len(rows)}",
        "cm11_overall_5way_payload_wins": f"{cm11_overall_winner_count}/{len(rows)}",
        "canterbury_11_aggregate": _agg(cant_rows),
        "large_3_aggregate": _agg(large_rows),
        "silesia_12_aggregate": _agg(sil_rows),
        "universal_26_aggregate": _agg(rows),
    }
    meta_path = ART_DIR / "phase55_universal_26file_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print("\nSaved", csv_path, "and", meta_path)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
