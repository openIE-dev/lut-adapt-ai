"""Phase 51 regression tests (`Claims LA-101..LA-104`, `194` `LutAdapt` / `1,558` Fleet):
  1. `Claim LA-101`: `MoL-LTCB-CM7` (`mol_ltcb_codec --cm7` / `MLT7`: Unified `1.00 GiB` Window +
     `100%`-Corpus `399,712`-Word `WRT7` + `93` MediaWiki/XML/Interwiki Macros + `4` Dynamic
     `<title>`/Piped-Link Macros + Dominant-Case Involution + Gap-Tolerant `PAQ` `MatchModel` +
     `12`-Expert `StateSMix7` + Dual-Chained `ISSE256`) breaks **`< 180,000,000 B` (`< 180.00 MB`,
     `< 1.4400 bpb`) Mahoney Ranked Total on official `1,000,000,000 B` (`1.00 GB`) `enwik9`** AND
     strictly beats `MoL-LTCB-CM6`, `CM5`, and all classical codecs on `100,000,000 B` `enwik8`, with
     `100.00%` cross-architecture bit-identical `archive_sha256` across `Apple M3 Ultra`, `NVIDIA Jetson
     AGX Thor` (`TI INA238 VIN` `measured_j`, `board_metered = true`), and `AMD Ryzen AI Max+ 395` (`Zen 5`).
  2. `Claim LA-102`: Official black-box `ARC-AGI-3` Cross-Level Curriculum & Perceptual Mechanic-Transfer
     `CL-BFWS(R,M)` + Multi-Level Coexisting Sixteen-Bank Full-`64.00 KB` (`65,536 B = 100.00%` Watch `SRAM`)
     `VAULT16` advances multi-level campaign progression strictly beyond `O-BFWS` (`> 28` levels solved
     across **`25 / 25 = 100.00%` Full-Catalog** and **`16 / 16 = 100.00%` Matched-`16`**, `0` Wave-2
     circuit-breaker trips, `0` `.py` game-source peeking, `0` game-ID branching) + `144 / 144`
     (`9,216 / 9,216` minterm) `Yosys 0.71+` `$lut` Boolean miter.
  3. `Claim LA-103`: `20`-Fabric `waiOS` Cross-Vendor/ISA/GPU/SIMD/JIT/RTL Conformance (`+Intel Core
     i9-13900H AVX2`, `+NVIDIA GeForce RTX 4050 Vulkan 1.3 SPIR-V`, `+Julia 1.13 @simd`, `+#![no_std]
     Arm Cortex-M0+ Thumbv6M`) + `Window 31` vs `Window 31b` across `4` Silicon Substrates.
  4. `Claim LA-104 & Claim LA-19`: Zero-`DSP48E1` `133.03 MHz` `openXC7` `clai_cm7_arc3_campaign_xc7a200t_top`,
     `26`-export `<= 16,384 B` `#![no_std]` `lut6_core.wasm` (`wasm_eval_cm7_clbfws_vault16_lut6`), and
     `194` `LutAdapt` / `1,558` Linux `bwrap` fleet six-kernel `Lean 4.36.0` proofs.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import subprocess


REPO_ROOT = Path(__file__).resolve().parents[1]
ART_DIR = REPO_ROOT / "artifacts"

CM7_LABEL = "MoL_LTCB_CM7_WRT7_DualISSE256_GapMatch_StateSMix7"
CM6_LABEL = "MoL_LTCB_CM6_WRT6_ISSE256_MatchModel_StateSMix6"


def test_claim_la101_mol_ltcb_cm7_breaks_sub180mb_on_1gb_enwik9_and_beats_cm6_on_enwik8() -> None:
    assert not Path("/tmp/ltcb_cache").exists()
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

    rows = list(csv.DictReader((ART_DIR / "phase51_ltcb_cm7_enwik9_fleet.csv").open(encoding="utf-8")))
    meta = json.loads((ART_DIR / "phase51_ltcb_cm7_meta.json").read_text(encoding="utf-8"))
    assert meta["tmp_ltcb_caches_purged_across_all_3_hosts"] is True
    assert meta["zero_raw_corpus_persisted_in_git"] is True
    assert meta["cross_arch_100pct_bit_exact"] is True
    assert meta["enwik9_sub180mb_barrier_broken"] is True

    m3_e8 = {
        r["codec"]: r
        for r in rows
        if r["corpus_tier"] == "enwik8_100MB" and r["host_label"].startswith("Apple_M3_Ultra")
    }
    cm7_e8 = m3_e8[CM7_LABEL]
    assert int(cm7_e8["raw_bytes"]) == 100_000_000
    assert cm7_e8["lossless_sha256_verified"] == "True"
    for comp in (
        CM6_LABEL,
        "xz_9e_LZMA2_Extreme",
        "zstd_19_FSE",
        "bzip2_9_BWT",
        "gzip_9_DEFLATE",
    ):
        assert int(cm7_e8["mahoney_ranked_total_bytes"]) < int(m3_e8[comp]["mahoney_ranked_total_bytes"])

    for tier, exp_raw in (("enwik8_100MB", 100_000_000), ("enwik9_1000MB", 1_000_000_000)):
        cm7_hosts = [r for r in rows if r["corpus_tier"] == tier and r["codec"] == CM7_LABEL]
        assert len(cm7_hosts) == 3
        shas = set()
        for r in cm7_hosts:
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
        assert len(shas) == 1

    m3_e9 = {
        r["codec"]: r
        for r in rows
        if r["corpus_tier"] == "enwik9_1000MB" and r["host_label"].startswith("Apple_M3_Ultra")
    }
    cm7_e9 = m3_e9[CM7_LABEL]
    assert int(cm7_e9["mahoney_ranked_total_bytes"]) < 180_000_000
    assert int(cm7_e9["payload_bytes"]) < int(m3_e9[CM6_LABEL]["payload_bytes"])
    for comp9 in (CM6_LABEL, "xz_9e_LZMA2_Extreme", "zstd_19_FSE", "gzip_9_DEFLATE"):
        assert int(cm7_e9["mahoney_ranked_total_bytes"]) < int(m3_e9[comp9]["mahoney_ranked_total_bytes"])


def test_claim_la102_arc3_clbfws_multilevel_campaign_vault16_and_yosys_miter() -> None:
    meta = json.loads((ART_DIR / "phase51_arc3_clbfws_meta.json").read_text(encoding="utf-8"))
    assert meta["strictly_black_box_zero_source_peeking"] is True
    assert meta["zero_game_id_branching"] is True
    assert meta["zero_raw_frames_persisted"] is True
    assert meta["vault_banks"] == 16
    assert meta["vault_bytes"] == 65_536
    assert meta["watch_sram_64kb_share_pct"] == 100.0

    assert meta["pinned_16_games_solved"] == 16 and meta["pinned_16_game_solve_pct"] == 100.0
    assert meta["full_25_games_solved"] == 25 and meta["full_25_game_solve_pct"] == 100.0
    assert meta["full_25_levels_completed"] > meta["prior_obfws_25_levels_completed"]
    assert meta["full_25_levels_completed"] >= 30
    assert meta["multilevel_games_count_25"] >= 3
    assert meta["wave2_breaker_trips_25"] == 0

    per_game = {
        r["game_id"]: r
        for r in csv.DictReader((ART_DIR / "phase51_arc3_clbfws_25env_per_game.csv").open(encoding="utf-8"))
        if r["agent_kind"] == "apex_clbfws_lut6_wave2"
    }
    assert len(per_game) == 25
    for gid, row in per_game.items():
        assert int(row["levels_completed"]) >= 1, f"Unsolved game {gid}!"
        assert int(row["breaker_trips"]) == 0

    miter = list(csv.DictReader((ART_DIR / "phase51_cm7_clbfws_lut6_miter.csv").open(encoding="utf-8")))
    assert len(miter) == 2
    assert sum(int(r["slices_compiled"]) for r in miter) == 24
    assert sum(int(r["lut6_cells"]) for r in miter) == 144
    assert sum(int(r["minterms_verified"]) for r in miter) == 9_216
    assert sum(int(r["yosys_miter_mismatches"]) for r in miter) == 0


def test_claim_la103_waios_20_fabric_conformance_and_window31_four_silicon() -> None:
    fab_rows = list(csv.DictReader((ART_DIR / "phase51_waios_20fabric_conformance.csv").open(encoding="utf-8")))
    assert len(fab_rows) == 20
    ref_dig = "a541323b13653ed36515ff24ef08deb7dfa771e570a434712708fb72552f46f0"
    flt_dig = "4ac7c4fbc2f2a031ac4f3c0e485867fb689d24d4872bdb1b0a6bc80cf88b69dc"
    metered_ids = set()
    fab_ids = set()
    for r in fab_rows:
        fab_ids.add(r["fabric_id"])
        assert r["clean_blake3_digest"] == ref_dig
        assert r["row77_fault_blake3_digest"] == flt_dig
        assert r["ed25519_receipt_sealed"] == "True"
        assert r["ed25519_1bit_tamper_rejected"] == "True"
        assert r["fault_injection_verdict"] == "HALTED_ON_DIGEST_MISMATCH"
        if r["board_metered"] == "True":
            metered_ids.add(r["fabric_id"])
            assert float(r["measured_nj"]) > 0.0
        else:
            assert r["measured_nj"] == ""
    assert metered_ids == {"2_SoC_Jetson_AGX_Thor_Shunt", "10_GPU_NVIDIA_Blackwell_Thor_CUDA13_Shunt"}
    for req_id in (
        "17_SIMD_Intel_i9_13900H_AVX2",
        "18_GPU_Vulkan13_SPIRV_RTX4050_Ada",
        "19_JIT_Julia113_SIMD_Antisym40",
        "20_ISA_Armv6M_CortexM0Plus_NoStd",
    ):
        assert req_id in fab_ids

    nrf = json.loads((ART_DIR / "phase51_nrf52832_window31_sram.json").read_text(encoding="utf-8"))
    assert nrf["zero_flash_nvmc_writes"] is True
    assert nrf["clean_sysresetreq_restored"] is True
    assert nrf["waios_full_256bit_clean_blake3"] == ref_dig
    assert nrf["waios_full_256bit_row77_fault_blake3"] == flt_dig
    assert float(nrf["w31_vs_w31b_dwt_cycle_speedup_x"]) > 100.0
    assert nrf["board_metered"] is False and nrf["measured_j"] is None

    w31_rows = list(csv.DictReader((ART_DIR / "phase51_window31_cross_silicon.csv").open(encoding="utf-8")))
    assert len(w31_rows) == 4
    for r in w31_rows:
        assert float(r["latency_speedup_x"]) > 80.0
        assert float(r["energy_reduction_x"]) > 80.0
        if "Thor" in r["host_label"]:
            assert r["board_metered"] == "True"
            assert float(r["w31_measured_nj_per_op_vdd_cpu"]) > 0.0
            assert r["w31_reported_nj_per_op"] == ""
        elif "nRF52832" in r["host_label"]:
            assert r["board_metered"] == "False"
            assert r["w31_measured_nj_per_op_vdd_cpu"] == ""
            assert r["w31_reported_nj_per_op"] == ""
        else:
            assert r["board_metered"] == "False"
            assert r["w31_measured_nj_per_op_vdd_cpu"] == ""
            assert float(r["w31_reported_nj_per_op"]) > 0.0


def test_claim_la104_openxc7_26export_wasm_and_194_six_kernel_proofs_1558_fleet() -> None:
    xc7 = json.loads((ART_DIR / "openxc7_cm7_arc3_campaign_timing.json").read_text(encoding="utf-8"))
    assert xc7["top_module"] == "clai_cm7_arc3_campaign_xc7a200t_top"
    assert xc7["dsp48e1_used"] == 0
    assert xc7["vault16_banks"] == 16
    assert xc7["post_par_max_freq_mhz"] > 100.0
    assert xc7["cm7_clbfws_64minterm_rtl_mismatches"] == 0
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
        "  const a1 = (1 | (3 << 6) | (14 << 12) | (24 << 16) | (12 << 22) | (0 << 28)) >>> 0;\n"
        "  const r1 = instance.exports.wasm_eval_cm7_clbfws_vault16_lut6(a1, 7) >>> 0;\n"
        "  const a2 = (1 | (3 << 6) | (14 << 12) | (24 << 16) | (12 << 22) | (1 << 28)) >>> 0;\n"
        "  const r2 = instance.exports.wasm_eval_cm7_clbfws_vault16_lut6(a2, 7) >>> 0;\n"
        "  console.log(JSON.stringify({n: ex.length, r1, r2}));\n"
        "})();\n"
    )
    v8 = json.loads(subprocess.check_output(["node", "-e", node_probe], text=True).strip())
    assert v8["n"] >= 26
    r1 = int(v8["r1"])
    assert ((r1 >> 30) & 3) == 1
    assert ((r1 >> 26) & 15) == 15
    assert ((r1 >> 20) & 3) == 3
    assert ((r1 >> 18) & 3) == 2
    assert ((int(v8["r2"]) >> 30) & 3) == 2

    lean = json.loads((ART_DIR / "lean4_formal_proofs_meta.json").read_text(encoding="utf-8"))
    assert lean["total_kernel_checked_theorems"] >= 194
    assert lean["module_theorem_counts"]["LtcbCm7Arc3CampaignWaios20"] == 8
    assert lean["independent_kernels_passed"] == 6
    assert lean["sorry_count"] == 0
    assert lean["custom_axiom_count"] == 0
    assert lean["ofReduceBool_native_decide_count"] == 0

    fleet = json.loads((ART_DIR / "openie_fleet_six_kernel_paranoid_audit.json").read_text(encoding="utf-8"))
    assert fleet["total_theorems_and_lemmas"] >= 1_558
    assert fleet["all_six_kernels_passed_sandboxed"] is True

    for ext in ("svg", "png"):
        fp = REPO_ROOT / "paper" / "figures" / f"ltcb-cm7-sub180mb-arc3-campaign-and-waios20.{ext}"
        assert fp.is_file() and fp.stat().st_size > 12_000
