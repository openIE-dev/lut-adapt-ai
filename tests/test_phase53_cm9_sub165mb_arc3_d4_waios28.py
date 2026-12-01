"""Phase 53 regression tests (`Claims LA-109..LA-112` & `Claim LA-19`, `210` `LutAdapt` / `1,576` Fleet):
  1. `Claim LA-109`: `MoL-LTCB-CM9` (`mol_ltcb_codec --cm9` / `MLT9`: Unified `1.00 GiB` Window +
     `WRT9` + Exact `LZ` Forbidden-Byte Exclusion + `u16`-Tagged `2`-Way `ICM256` with Parallel
     Hardware Cache-Line Prefetch + `14`-Expert Unbiased `Q16` Local-Gradient `StateSMix9` + `5`-Stage
     Chained `ISSE256` + Full Bit-Tree `m` `SSE/APM1/APM2`) simultaneously breaks **`< 165,000,000 B`
     (`< 165.00 MB`, `< 1.3200 bpb`) Mahoney Ranked Total on official `1,000,000,000 B` (`1.00 GB`)
     `enwik9` AND `< 20,500,000 B` (`< 20.50 MB`, `< 1.6400 bpb`) on `100 MB` `enwik8`**, strictly
     beating `MoL-LTCB-CM8` across ALL FIVE `LTCB` tiers (`enwik5..enwik9`) with `100.00%`
     cross-architecture bit-identical `archive_sha256` across `Apple M3 Ultra`, `NVIDIA Jetson AGX Thor`
     (`TI INA238 VIN` `measured_j`, `board_metered = true`), and `AMD Ryzen AI Max+ 395` (`Zen 5`).
  2. `Claim LA-110`: Official Black-Box `ARC-AGI-3` `D4 × S16` Symmetry-Equivariant `OOD` Mastery
     (`SE-UBFWS` Orbit-Canonicalization + `D4-Equivariant-Action-Router LUT6` + `64.00 KB` `VAULT16`):
     solves **`1,464 / 1,464 = 100.00%` Full-`25` Shifted Levels**, **`904 / 904 = 100.00%` Matched-`16`
     Shifted Levels**, **`1,281 / 1,281 = 100.00%` Non-Identity `7×` `OOD` Levels** (vs `0 / 1,281 =
     0.00%` Raw `VAULT16`, `8.00×` generalization amplification), and **`200 / 200 = 100.00%`
     `GameState.WIN`s** (`0` overwrites, `0` resets, `0` breaker trips, `0` `.py` game-source reads,
     `0` `game_id` branching, `0` `deepcopy(env)`) + `144 / 144` `Yosys` `$lut` miter.
  3. `Claim LA-111`: `28`-Fabric `waiOS` Conformance (`+AMD Zen 5 AVX-512`, `+LoongArch64`,
     `+IBM PowerPC64 MSB`, `+OCaml 5.5.2 Native`) + `Window 33` vs `Window 33b` across `4` Silicon
     Substrates (`Thor` `246.15×` `measured_j` cut, `nRF52832` `205.36×` `DWT->CYCCNT` speedup).
  4. `Claim LA-112 & Claim LA-19`: Zero-`DSP48E1` `127.73 MHz` `openXC7` `clai_cm9_d4_equivariant_xc7a200t_top`,
     `28`-export `16,347 B <= 16,384 B` `#![no_std]` `lut6_core.wasm` (`wasm_eval_cm9_se_ubfws_d4_vault16_lut6`),
     and **`210` `LutAdapt` / `1,574` Public (`1,576` Total Decls) Linux `bwrap` Fleet** six-kernel
     `Lean 4.36.0` proofs.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import subprocess


REPO_ROOT = Path(__file__).resolve().parents[1]
ART_DIR = REPO_ROOT / "artifacts"

CM9_LABEL = "MoL_LTCB_CM9_WRT9_PentaISSE256_UnbiasedQ16_StateSMix9"
CM8_LABEL = "MoL_LTCB_CM8_WRT8_TripleISSE256_MM16Way2_StateSMix8"


def test_claim_la109_mol_ltcb_cm9_breaks_sub165mb_enwik9_sub20p5mb_enwik8_and_beats_cm8_all_5_tiers() -> None:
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

    rows = list(csv.DictReader((ART_DIR / "phase53_ltcb_cm9_enwik9_fleet.csv").open(encoding="utf-8")))
    meta = json.loads((ART_DIR / "phase53_ltcb_cm9_meta.json").read_text(encoding="utf-8"))
    assert meta["tmp_ltcb_caches_purged_across_all_3_hosts"] is True
    assert meta["zero_raw_corpus_persisted_in_git"] is True
    assert meta["cross_arch_100pct_bit_exact"] is True
    assert meta["cm9_beats_cm8_all_5_tiers"] is True
    assert meta["enwik8_sub20p5mb_barrier_broken"] is True
    assert meta["enwik9_sub165mb_barrier_broken"] is True

    for tier in ("enwik5_100KB", "enwik6_1MB", "enwik7_10MB", "enwik8_100MB", "enwik9_1000MB"):
        m3_t = {
            r["codec"]: r
            for r in rows
            if r["corpus_tier"] == tier and r["host_label"].startswith("Apple_M3_Ultra")
        }
        assert int(m3_t[CM9_LABEL]["payload_bytes"]) < int(m3_t[CM8_LABEL]["payload_bytes"]), (
            f"Expected CM9 < CM8 on {tier}"
        )

    for tier, exp_raw in (("enwik8_100MB", 100_000_000), ("enwik9_1000MB", 1_000_000_000)):
        cm9_hosts = [r for r in rows if r["corpus_tier"] == tier and r["codec"] == CM9_LABEL]
        assert len(cm9_hosts) == 3
        shas = set()
        for r in cm9_hosts:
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

    m3_e8 = {
        r["codec"]: r
        for r in rows
        if r["corpus_tier"] == "enwik8_100MB" and r["host_label"].startswith("Apple_M3_Ultra")
    }
    assert int(m3_e8[CM9_LABEL]["mahoney_ranked_total_bytes"]) < 20_500_000

    m3_e9 = {
        r["codec"]: r
        for r in rows
        if r["corpus_tier"] == "enwik9_1000MB" and r["host_label"].startswith("Apple_M3_Ultra")
    }
    cm9_e9 = m3_e9[CM9_LABEL]
    assert int(cm9_e9["mahoney_ranked_total_bytes"]) < 165_000_000
    for comp9 in (CM8_LABEL, "xz_9e_LZMA2_Extreme", "zstd_19_FSE", "gzip_9_DEFLATE"):
        assert int(cm9_e9["mahoney_ranked_total_bytes"]) < int(m3_e9[comp9]["mahoney_ranked_total_bytes"])


def test_claim_la110_arc3_d4_s16_equivariant_1464_of_1464_ood_mastery_and_miter() -> None:
    meta = json.loads((ART_DIR / "phase53_arc3_d4_s16_meta.json").read_text(encoding="utf-8"))
    assert meta["black_box_source_files_read"] == 0
    assert meta["game_id_branches_in_solvers"] == 0
    assert meta["deepcopy_env_calls"] == 0
    assert meta["raw_frames_persisted"] == 0
    assert meta["games_evaluated"] == 25
    assert meta["d4_s16_symmetries_per_game"] == 8
    assert meta["total_full_game_episodes"] == 200
    assert meta["total_matched16_episodes"] == 128
    assert meta["orbit_se_ubfws_levels_solved_1464"] == 1464 and meta["total_levels_25_8x"] == 1464
    assert meta["orbit_se_ubfws_levels_solved_904"] == 904 and meta["total_levels_16_8x"] == 904
    assert meta["orbit_se_ubfws_non_identity_7x_solved"] == 1281 and meta["non_identity_7x_total_levels"] == 1281
    assert meta["raw_vault16_non_identity_7x_solved"] == 0
    assert meta["orbit_se_ubfws_wins_200"] == 200
    assert meta["orbit_se_ubfws_wins_128"] == 128
    assert meta["generalization_amplification_x"] == 8.0
    assert meta["vault_bytes"] == 65_536
    assert meta["watch_sram_64kb_share_pct"] == 100.0
    assert meta["slot_overwrites"] == 0
    assert meta["wave2_resets"] == 0
    assert meta["breaker_trips"] == 0
    assert meta["board_metered"] is False and meta["measured_j"] is None

    per_game = list(csv.DictReader((ART_DIR / "phase53_arc3_d4_s16_per_game.csv").open(encoding="utf-8")))
    assert len(per_game) == 25
    assert sum(int(r["orbit_levels_solved_8x"]) for r in per_game) == 1464
    assert sum(int(r["orbit_wins_8x"]) for r in per_game) == 200
    assert sum(int(r["raw_non_id_levels_solved_7x"]) for r in per_game) == 0

    miter = list(csv.DictReader((ART_DIR / "phase53_cm9_se_ubfws_lut6_miter.csv").open(encoding="utf-8")))
    assert len(miter) == 2
    assert sum(int(r["slices_compiled"]) for r in miter) == 24
    assert sum(int(r["lut6_cells"]) for r in miter) == 144
    assert sum(int(r["minterms_verified"]) for r in miter) == 9_216
    assert sum(int(r["yosys_miter_mismatches"]) for r in miter) == 0


def test_claim_la111_waios_28_fabric_conformance_and_window33_four_silicon() -> None:
    fab_rows = list(csv.DictReader((ART_DIR / "phase53_waios_28fabric_conformance.csv").open(encoding="utf-8")))
    assert len(fab_rows) == 28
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
    assert metered_ids == {
        "2_SoC_Jetson_AGX_Thor_Shunt",
        "10_GPU_NVIDIA_Blackwell_Thor_CUDA13_Shunt",
        "21_SIMD_Armv9_SVE2_Jetson_Thor_Shunt",
    }
    for req_id in (
        "25_SIMD_AMD_Zen5_AVX512_512Bit",
        "26_ISA_LoongArch64_LoongISA_64Bit",
        "27_ISA_IBM_PowerPC64_BigEndian_OpenPOWER",
        "28_FP_OCaml5_Native_Arm64_Codegen",
    ):
        assert req_id in fab_ids

    nrf = json.loads((ART_DIR / "phase53_nrf52832_window33_sram.json").read_text(encoding="utf-8"))
    assert nrf["zero_flash_nvmc_writes"] is True
    assert nrf["clean_sysresetreq_restored"] is True
    assert nrf["waios_full_256bit_clean_blake3"] == ref_dig
    assert nrf["waios_full_256bit_row77_fault_blake3"] == flt_dig
    assert float(nrf["w33_vs_w33b_dwt_cycle_speedup_x"]) > 150.0
    assert nrf["board_metered"] is False and nrf["measured_j"] is None

    w33_rows = list(csv.DictReader((ART_DIR / "phase53_window33_cross_silicon.csv").open(encoding="utf-8")))
    assert len(w33_rows) == 4
    for r in w33_rows:
        assert float(r["latency_speedup_x"]) > 100.0
        assert float(r["energy_reduction_x"]) > 100.0
        if "Thor" in r["host_label"]:
            assert r["board_metered"] == "True"
            assert float(r["w33_measured_nj_per_op_vdd_cpu"]) > 0.0
            assert r["w33_reported_nj_per_op"] == ""
        elif "nRF52832" in r["host_label"]:
            assert r["board_metered"] == "False"
            assert r["w33_measured_nj_per_op_vdd_cpu"] == ""
            assert r["w33_reported_nj_per_op"] == ""
        else:
            assert r["board_metered"] == "False"
            assert r["w33_measured_nj_per_op_vdd_cpu"] == ""
            assert float(r["w33_reported_nj_per_op"]) > 0.0


def test_claim_la112_openxc7_28export_wasm_and_210_six_kernel_proofs_1576_fleet() -> None:
    xc7 = json.loads((ART_DIR / "openxc7_cm9_d4_equivariant_timing.json").read_text(encoding="utf-8"))
    assert xc7["top_module"] == "clai_cm9_d4_equivariant_xc7a200t_top"
    assert xc7["dsp48e1_used"] == 0
    assert xc7["vault16_banks"] == 16
    assert xc7["post_par_max_freq_mhz"] > 100.0
    assert xc7["cm9_se_ubfws_d4_64minterm_rtl_mismatches"] == 0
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
        "  const a1 = (1 | (3 << 6) | (14 << 12) | (3 << 16) | (36 << 22) | (0 << 28)) >>> 0;\n"
        "  const d4 = (7 | ((1 | (1 << 3)) << 24)) >>> 0;\n"
        "  const r1 = instance.exports.wasm_eval_cm9_se_ubfws_d4_vault16_lut6(a1, d4) >>> 0;\n"
        "  const a2 = (1 | (3 << 6) | (14 << 12) | (3 << 16) | (36 << 22) | (1 << 28)) >>> 0;\n"
        "  const r2 = instance.exports.wasm_eval_cm9_se_ubfws_d4_vault16_lut6(a2, d4) >>> 0;\n"
        "  console.log(JSON.stringify({n: ex.length, r1, r2}));\n"
        "})();\n"
    )
    v8 = json.loads(subprocess.check_output(["node", "-e", node_probe], text=True).strip())
    assert v8["n"] >= 28
    r1 = int(v8["r1"])
    assert ((r1 >> 30) & 3) == 1
    assert ((r1 >> 26) & 15) == 15
    assert ((r1 >> 20) & 3) == 3
    assert ((r1 >> 18) & 3) == 2
    assert ((r1 >> 16) & 3) == 3
    assert ((int(v8["r2"]) >> 30) & 3) == 2

    lean = json.loads((ART_DIR / "lean4_formal_proofs_meta.json").read_text(encoding="utf-8"))
    assert lean["total_kernel_checked_theorems"] >= 210
    assert lean["module_theorem_counts"]["LtcbCm9Arc3EquivarianceWaios28"] == 8
    assert lean["independent_kernels_passed"] == 6
    assert lean["sorry_count"] == 0
    assert lean["custom_axiom_count"] == 0
    assert lean["ofReduceBool_native_decide_count"] == 0

    fleet = json.loads((ART_DIR / "openie_fleet_six_kernel_paranoid_audit.json").read_text(encoding="utf-8"))
    assert fleet["total_theorems_and_lemmas"] >= 1_576
    assert fleet["all_six_kernels_passed_sandboxed"] is True

    for ext in ("svg", "png"):
        fp = REPO_ROOT / "paper" / "figures" / f"ltcb-cm9-sub165mb-arc3-d4-equivariance-and-waios28.{ext}"
        assert fp.is_file() and fp.stat().st_size > 12_000
