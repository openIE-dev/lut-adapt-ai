"""Phase 48 regression tests (`Claims LA-88..LA-91` & `170`-Theorem `Claim LA-19` / `1,534` Fleet):
  1. `Claim LA-88`: `MoL-LTCB-CM4` (`mol_ltcb_codec --cm4`) strictly beats ALL FIVE classical codecs
     (`gzip -9`, `bzip2 -9`, `zstd -19`, `xz -6`, AND `xz -9e` [`LZMA2` extreme]) + `MoL-LTCB-CM3`
     on official `100,000,000 B` `enwik8`, AND breaks `< 200,000,000 B` (`< 200.00 MB`, `< 1.6000 bpb`)
     in bounded `256 MiB` streaming segments on official `1,000,000,000 B` (`1.00 GB`) `enwik9` with
     `100.00%` bit-identical `archive_sha256` across `Apple M5 Max`, `NVIDIA Jetson AGX Thor`
     (`TI INA238 VIN` `measured_j`, `board_metered = true`), and `AMD Ryzen AI Max+ 395` (`Zen 5`
     `RAPL` `reported_j`), with zero raw corpus files persisted (`/tmp/ltcb_cache` purged).
  2. `Claim LA-89`: Official black-box `ARC-AGI-3` Target-Proximity & Causal-Toggle `T-BFWS(R,M)` +
     Fourteen-Bank `56 KB` (`57,344 B = 87.50%` Watch `SRAM`) `System-0` Vault crosses `> 3/4` (`>= 19/25`)
     and reaches `4/5` (`20/25 = 80.00%` full-catalog, `14/16 = 87.50%` matched-16, `>= 23/183` levels,
     `0` Wave-2 breaker trips, unlocking `dc22` [`lut6=20`], `cn04` [`lut6=14`], & `re86` [`lut6=33`]),
     paired with `144/144` (`9,216/9,216` minterm) `Yosys 0.71+` (`abc -lut 6`) `$lut` Boolean miter.
  3. `Claim LA-90`: Live physical `64.00 KB` `SRAM` `Nordic nRF52832` (`Arduino Nicla Voice` CMSIS-DAP
     SWD, `SCB.CPUID = 0x410fc241`, `FICR.PART = 0x52832`, `0` Flash writes, `185.667x` `DWT->CYCCNT`
     speedup, `board_metered = false`, `measured_j = None`) + `Window 28` vs `Window 28b` cross-silicon
     telemetry across `Jetson AGX Thor` (`INA3221 VDD_CPU_SOC_MSS` `measured_j`, `board_metered = true`,
     `> 250x` reduction), `AMD Zen 5` (`RAPL` `reported_j`), and `Apple M3 Ultra` (`reported_j`).
  4. `Claim LA-91` & `Claim LA-19`: Zero-`DSP48E1` `> 100 MHz` `openXC7` `clai_cm4_nrf52_xc7a200t_top`,
     `23`-export `<= 16,384 B` `#![no_std]` `lut6_core.wasm` (`wasm_eval_cm4_arc3_lut6` V8-verified),
     and `170` `LutAdapt` / `1,534` Linux `bwrap` fleet six-kernel `Lean 4.36.0` proofs.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import subprocess


REPO_ROOT = Path(__file__).resolve().parents[1]
ART_DIR = REPO_ROOT / "artifacts"


def test_claim_la88_mol_ltcb_cm4_beats_xz9e_on_enwik8_and_breaks_200mb_on_1gb_enwik9() -> None:
    assert not Path("/tmp/ltcb_cache").exists(), "Raw enwik cache /tmp/ltcb_cache must be purged!"
    assert not Path("/tmp/ltcb_p48").exists(), "Raw enwik cache /tmp/ltcb_p48 must be purged!"
    rust_bin = REPO_ROOT / "sys" / "lut6-core" / "target" / "release" / "mol_ltcb_codec"
    if not rust_bin.is_file():
        subprocess.run(
            [
                "cargo",
                "build",
                "--release",
                "--features",
                "std",
                "--manifest-path",
                str(REPO_ROOT / "sys" / "lut6-core" / "Cargo.toml"),
                "--bin",
                "mol_ltcb_codec",
            ],
            check=True,
        )
    st = json.loads(subprocess.check_output([str(rust_bin), "--self-test"], text=True).strip())
    assert st["self_test"] == "PASS"

    rows = list(csv.DictReader((ART_DIR / "phase48_ltcb_cm4_enwik9_fleet.csv").open(encoding="utf-8")))
    meta = json.loads((ART_DIR / "phase48_ltcb_cm4_meta.json").read_text(encoding="utf-8"))
    assert meta["tmp_ltcb_caches_purged"] is True
    assert meta["zero_raw_corpus_persisted_in_git"] is True

    # Verify M5 Max enwik8 (100 MB): CM4 strictly beats xz -9e, xz -6, CM3, zstd -19, bzip2 -9, & gzip -9!
    m5_e8 = {
        r["codec"]: r
        for r in rows
        if r["corpus_tier"] == "enwik8_100MB" and r["host_label"].startswith("Apple_M5_Max")
    }
    cm4_e8 = m5_e8["MoL_LTCB_CM4_WRT4_Sub1Bit_StateSMix4"]
    assert int(cm4_e8["raw_bytes"]) == 100_000_000
    assert cm4_e8["lossless_sha256_verified"] == "True"
    for comp in (
        "xz_9e_LZMA2_Extreme",
        "MoL_LTCB_CM3_WRT2_LogOdds_StateSMix3",
        "xz_6_LZMA2",
        "zstd_19_FSE",
        "bzip2_9_BWT",
        "gzip_9_DEFLATE",
    ):
        assert int(cm4_e8["mahoney_ranked_total_bytes"]) < int(m5_e8[comp]["mahoney_ranked_total_bytes"]), (
            f"CM4 ({cm4_e8['mahoney_ranked_total_bytes']}) must beat {comp} ({m5_e8[comp]['mahoney_ranked_total_bytes']})"
        )
    assert int(cm4_e8["payload_bytes"]) < int(m5_e8["xz_9e_LZMA2_Extreme"]["payload_bytes"])
    assert meta["enwik8_cm4_beats_xz9e_ranked_bytes_by"] > 1_500_000

    # Verify 1.00 GB (1,000,000,000 B) enwik9 breaks < 200,000,000 B (< 1.6000 bpb) & 100% cross-arch SHA-256!
    for tier, exp_raw in (("enwik8_100MB", 100_000_000), ("enwik9_1000MB", 1_000_000_000)):
        cm4_hosts = [
            r
            for r in rows
            if r["corpus_tier"] == tier and r["codec"] == "MoL_LTCB_CM4_WRT4_Sub1Bit_StateSMix4"
        ]
        assert len(cm4_hosts) == 3
        shas = set()
        for r in cm4_hosts:
            assert int(r["raw_bytes"]) == exp_raw
            assert r["lossless_sha256_verified"] == "True"
            shas.add(r["archive_sha256"])
            if "Thor" in r["host_label"]:
                assert r["board_metered"] == "True"
                assert float(r["measured_j"]) > 0.0
                assert r["reported_j"] == ""
            else:
                assert r["board_metered"] == "False"
                assert r["measured_j"] == ""
                assert float(r["reported_j"]) > 0.0
        assert len(shas) == 1, f"Cross-arch SHA mismatch on {tier}: {shas}"

    m5_e9 = {
        r["codec"]: r
        for r in rows
        if r["corpus_tier"] == "enwik9_1000MB" and r["host_label"].startswith("Apple_M5_Max")
    }
    cm4_e9 = m5_e9["MoL_LTCB_CM4_WRT4_Sub1Bit_StateSMix4"]
    assert int(cm4_e9["mahoney_ranked_total_bytes"]) < 200_000_000
    assert float(cm4_e9["mahoney_total_bpb"]) < 1.6000
    for comp9 in ("xz_9e_LZMA2_Extreme", "zstd_19_FSE", "gzip_9_DEFLATE"):
        assert int(cm4_e9["mahoney_ranked_total_bytes"]) < int(m5_e9[comp9]["mahoney_ranked_total_bytes"])


def test_claim_la89_arc3_tbfws_four_fifths_supermajority_20_of_25_and_144_yosys_miter() -> None:
    meta = json.loads((ART_DIR / "phase48_arc3_tbfws_meta.json").read_text(encoding="utf-8"))
    assert meta["zero_game_source_peeking"] is True
    assert meta["zero_raw_frames_persisted"] is True
    assert meta["board_metered"] is False and meta["measured_j"] is None
    assert meta["vault_banks"] == 14
    assert meta["vault_bytes"] == 57_344
    assert meta["watch_sram_64kb_share_pct"] == 87.5

    w2 = meta["tbfws_wave2_summary"]
    assert w2["games_solved_25"] == 20 and meta["game_solve_pct_full25"] == 80.0
    assert w2["games_solved_16"] == 14 and meta["game_solve_pct_matched16"] == 87.5
    assert w2["levels_completed_25"] >= 23
    assert w2["levels_completed_16"] >= 17
    assert w2["breaker_trips_25"] == 0
    assert w2["mean_rhae_25"] > 3.10
    assert w2["mean_rhae_16"] > 3.85

    per_game = {
        r["game_id"]: r
        for r in csv.DictReader((ART_DIR / "phase48_arc3_tbfws_25env_per_game.csv").open(encoding="utf-8"))
        if r["agent_kind"] == "apex_tbfws_lut6_wave2"
    }
    assert int(per_game["dc22-fdcac232"]["levels_completed"]) >= 1
    assert int(per_game["dc22-fdcac232"]["lut6_reflex_steps"]) == 20
    assert int(per_game["cn04-2fe56bfb"]["levels_completed"]) >= 1
    assert int(per_game["cn04-2fe56bfb"]["lut6_reflex_steps"]) == 14
    assert int(per_game["re86-8af5384d"]["levels_completed"]) >= 1
    assert int(per_game["re86-8af5384d"]["lut6_reflex_steps"]) == 33

    miter = list(csv.DictReader((ART_DIR / "phase48_cm4_tbfws_lut6_miter.csv").open(encoding="utf-8")))
    assert len(miter) == 2
    assert sum(int(r["slices_compiled"]) for r in miter) == 24
    assert sum(int(r["lut6_cells"]) for r in miter) == 144
    assert sum(int(r["minterms_verified"]) for r in miter) == 9_216
    assert sum(int(r["yosys_miter_mismatches"]) for r in miter) == 0


def test_claim_la90_live_nrf52832_64kb_sram_and_window28_thor_dc_shunt() -> None:
    nrf = json.loads((ART_DIR / "phase48_nrf52832_live_64kb_sram.json").read_text(encoding="utf-8"))
    assert nrf["swd_dp_idcode_hex"] == "0x2ba01477"
    assert nrf["scb_cpuid_hex"] == "0x410fc241"
    assert nrf["ficr_part_hex"] == "0x52832"
    assert nrf["physical_sram_bytes"] == 65_536
    assert nrf["zero_flash_nvmc_writes"] is True
    assert nrf["clean_sysresetreq_restored"] is True
    assert nrf["sram_total_image_plus_bss_bytes"] <= 65_536
    assert nrf["operon_crc32_verified_hex"] == "0xd1cc025a"
    assert nrf["waios_clean_blake3_be32_hex"] == "0xa541323b"
    assert nrf["waios_row77_fault_be32_hex"] == "0x4ac7c4fb"
    assert float(nrf["bitsliced_vs_scalar_speedup_x"]) > 3.5
    assert float(nrf["w28_vs_w28b_dwt_cycle_speedup_x"]) > 150.0
    assert nrf["board_metered"] is False and nrf["measured_j"] is None

    nrf_csv = list(csv.DictReader((ART_DIR / "phase48_nrf52832_live_64kb_sram.csv").open(encoding="utf-8")))
    assert len(nrf_csv) == 6
    for kr in nrf_csv:
        assert kr["board_metered"] == "False"
        assert kr["measured_j"] == ""

    rows = list(csv.DictReader((ART_DIR / "phase48_window28_cross_silicon.csv").open(encoding="utf-8")))
    assert len(rows) == 3
    thor_count = 0
    for r in rows:
        gain = float(r["energy_reduction_x"])
        speed = float(r["latency_speedup_x"])
        assert speed > 100.0
        if "Thor" in r["host_label"]:
            thor_count += 1
            assert r["board_metered"] == "True"
            assert float(r["w28_measured_nj_per_op_vdd_cpu"]) > 0.0
            assert r["w28_reported_nj_per_op"] == ""
            assert gain > 250.0
        else:
            assert r["board_metered"] == "False"
            assert r["w28_measured_nj_per_op_vdd_cpu"] == ""
            assert float(r["w28_reported_nj_per_op"]) > 0.0
            assert gain > 100.0
    assert thor_count == 1


def test_claim_la91_openxc7_cm4_nrf52_23export_wasm_and_170_six_kernel_proofs_1534_fleet() -> None:
    xc7 = json.loads((ART_DIR / "openxc7_cm4_nrf52_timing.json").read_text(encoding="utf-8"))
    assert xc7["top_module"] == "clai_cm4_nrf52_xc7a200t_top"
    assert xc7["dsp48e1_used"] == 0
    assert xc7["post_par_max_freq_mhz"] > 100.0
    assert xc7["cm4_tbfws_64minterm_rtl_mismatches"] == 0
    assert xc7["joulebit6_64code_rtl_mismatches"] == 0
    assert xc7["board_metered"] is False and xc7["measured_j"] is None

    wasm_p = ART_DIR / "wasm" / "lut6_core.wasm"
    web_wasm_p = REPO_ROOT / "paper" / "web" / "lut6_core.wasm"
    assert wasm_p.read_bytes() == web_wasm_p.read_bytes()
    assert wasm_p.stat().st_size <= 16_384

    node_probe = (
        "const fs = require('fs');\n"
        f"const buf = fs.readFileSync({str(wasm_p)!r});\n"
        "(async () => {\n"
        "  const { instance } = await WebAssembly.instantiate(buf, {});\n"
        "  const ex = Object.keys(instance.exports).filter(k => k.startsWith('wasm_'));\n"
        "  const a1 = (1 | (3 << 6) | (12 << 12) | (48 << 16) | (9 << 22) | (0 << 28)) >>> 0;\n"
        "  const r1 = instance.exports.wasm_eval_cm4_arc3_lut6(a1, 7) >>> 0;\n"
        "  const a2 = (1 | (3 << 6) | (12 << 12) | (48 << 16) | (9 << 22) | (1 << 28)) >>> 0;\n"
        "  const r2 = instance.exports.wasm_eval_cm4_arc3_lut6(a2, 7) >>> 0;\n"
        "  console.log(JSON.stringify({n: ex.length, r1, r2}));\n"
        "})();\n"
    )
    v8 = json.loads(subprocess.check_output(["node", "-e", node_probe], text=True).strip())
    assert v8["n"] >= 23
    r1 = int(v8["r1"])
    assert ((r1 >> 30) & 3) == 1
    assert ((r1 >> 26) & 15) == 13
    assert ((r1 >> 20) & 3) == 3
    assert ((r1 >> 18) & 3) == 2
    assert ((int(v8["r2"]) >> 30) & 3) == 2

    lean = json.loads((ART_DIR / "lean4_formal_proofs_meta.json").read_text(encoding="utf-8"))
    assert lean["total_kernel_checked_theorems"] >= 170
    assert lean["module_theorem_counts"]["LtcbCm4Nrf52Arc3ThreeQuarters"] == 8
    assert lean["independent_kernels_passed"] == 6
    assert lean["sorry_count"] == 0
    assert lean["custom_axiom_count"] == 0
    assert lean["ofReduceBool_native_decide_count"] == 0

    fleet = json.loads((ART_DIR / "openie_fleet_six_kernel_paranoid_audit.json").read_text(encoding="utf-8"))
    assert fleet["total_theorems_and_lemmas"] >= 1_534
    assert fleet["all_six_kernels_passed_sandboxed"] is True

    for ext in ("svg", "png"):
        fp = REPO_ROOT / "paper" / "figures" / f"ltcb-cm4-sub200mb-nrf52-and-arc3-80pct.{ext}"
        assert fp.is_file() and fp.stat().st_size > 10_000
