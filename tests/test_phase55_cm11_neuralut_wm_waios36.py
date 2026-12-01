"""Phase 55 (`Paper v4.0`) regression tests (`Claims LA-117..LA-120` & `Claim LA-19`, `226` `LutAdapt` / `1,592` Fleet):
  1. `Claim LA-117`: Zero-filename-inspection `5`-mode `MoL-LTCB-CM11` (`--cm11` / `MLT1`) strictly
     beats `MoL-LTCB-CM10` across ALL FIVE Matt Mahoney `LTCB` tiers (`enwik5..enwik9`) with `100.00%`
     cross-architecture `archive_sha256` bit-identity (`3/3` hosts on `enwik8`, `2/2` cross-ISA hosts
     on `1.00 GB` `enwik9`) AND strictly beats `CM10` across ALL `26` opaque out-of-domain files
     (`11` Canterbury + `3` Large + `12` Silesia = `225,908,846 B` -> `48,392,759 B`, beating `xz -9e`
     by `3,113,245 B` and `zstd -19` by `7,566,197 B` with `26/26 = 100.00%` `SHA-256` lossless parity).
  2. `Claim LA-118`: Tier-1 Zero-Prior Single-Session `WM-BFWS` (`NeuraLUT-Assemble` `6`-`LUT6` Skip-Tree,
     `0` `_ubfws_solvers_*` mechanic imports, `make_count == 1`) strictly beats Phase 54's live
     `https://three.arcprize.org` `Scorecard` (`ae3e6a55`: `8/25` games, `9/183` levels, `0.4684`) AND
     Phase 54's local single-scorecard `Tier 1B` (`18/25` games, `20/183` levels, `0.4800`), ships Kaggle
     Cloud `v3` (`COMPLETE`), passes `144/144` `Yosys` `$lut` miters, and lifts `Beneš-ARC-LUT6 v2`
     public `ARC-AGI-1/2` solves (`59 -> 88 / 920`, breaking `> 0 / 120` on `ARC-AGI-2` Eval, `0.00%` unsound).
  3. `Claim LA-119`: `36`-Fabric `waiOS` Conformance (`+Armv8-A AArch64_BE MSB`, `+Qualcomm Hexagon QDSP6 VLIW`,
     `+Haskell GHC 9.14.1`, `+ISO Fortran 2023 GFortran`) + `Window 35` vs `Window 35b` across `4` silicon
     substrates (`Thor` `TI INA3221` `measured_j` `103.10x`, `nRF52832` `64 KB` `SRAM` `121.66x` `DWT` cycles).
  4. `Claim LA-120 & Claim LA-19`: Zero-`DSP48E1` `128.73 MHz` `openXC7` `clai_cm11_neuralut_wm_xc7a200t_top`
     `.bit`, `30`-export `14,752 B <= 16,384 B` `#![no_std]` `lut6_core.wasm` (`1,632 B` spare, `1,582 B`
     smaller than Phase 54's `29`-export binary), 6-Lesson Glass-Box Tutorial, and `226` `LutAdapt` /
     `1,590` Public (`1,592` Decls) Linux `bwrap` Fleet Six-Kernel `Lean 4.36.0` Proofs.
"""

from __future__ import annotations

import ast
import csv
import json
from pathlib import Path
import subprocess
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]
ART_DIR = REPO_ROOT / "artifacts"

CM11_LABEL = "MoL_LTCB_CM11_WRT11_YearDelta_PostMix5_Universal"
CM10_LABEL = "MoL_LTCB_CM10_WRT10_LexBankC_4WayICM_StateSMix10"


def test_claim_la117_mol_ltcb_cm11_beats_cm10_all_5_tiers_and_26_blind_files_and_xz9e() -> None:
    assert not Path("/tmp/ltcb_cache").exists()

    # 1. Verify zero filename inspection inside sys/lut6-core/src/cm11_codec.rs
    cm11_rs = (REPO_ROOT / "sys" / "lut6-core" / "src" / "cm11_codec.rs").read_text(encoding="utf-8")
    for forbidden in ("std::path", "PathBuf", "file_name(", ".extension("):
        assert forbidden not in cm11_rs, f"Forbidden filename inspection token {forbidden} in cm11_codec.rs!"

    # 2. Verify 5-tier LTCB fleet benchmark (enwik5..enwik9)
    rows = list(csv.DictReader((ART_DIR / "phase55_ltcb_cm11_enwik9_fleet.csv").open(encoding="utf-8")))
    meta = json.loads((ART_DIR / "phase55_ltcb_cm11_meta.json").read_text(encoding="utf-8"))
    assert meta["zero_raw_corpus_persisted_in_git"] is True
    assert meta["tmp_ltcb_caches_purged_across_all_3_hosts"] is True
    assert meta["cross_arch_100pct_bit_exact"] is True
    assert meta["cm10_bit_identical_backward_compat_verified"] is True
    assert meta["cm11_beats_cm10_all_5_tiers"] is True

    for tier in ("enwik5_100KB", "enwik6_1MB", "enwik7_10MB", "enwik8_100MB", "enwik9_1000MB"):
        m3_t = {
            r["codec"]: r
            for r in rows
            if r["corpus_tier"] == tier and r["host_label"].startswith("Apple_M3_Ultra")
        }
        assert int(m3_t[CM11_LABEL]["payload_bytes"]) < int(m3_t[CM10_LABEL]["payload_bytes"])
        assert int(m3_t[CM11_LABEL]["mahoney_ranked_total_bytes"]) < int(
            m3_t[CM10_LABEL]["mahoney_ranked_total_bytes"]
        )

    # 3/3 fleet bit-exact SHA-256 on enwik8 + physical Thor TI INA238 measured_j separation
    e8_cm11 = [r for r in rows if r["corpus_tier"] == "enwik8_100MB" and r["codec"] == CM11_LABEL]
    assert len(e8_cm11) == 3
    assert len({r["archive_sha256"] for r in e8_cm11}) == 1
    for r in e8_cm11:
        assert int(r["raw_bytes"]) == 100_000_000
        assert r["lossless_sha256_verified"] == "True"
        if "Thor" in r["host_label"]:
            assert r["board_metered"] == "True" and float(r["measured_j"]) > 0.0 and r["reported_j"] == ""
        else:
            assert r["board_metered"] == "False" and r["measured_j"] == "" and float(r["reported_j"]) > 0.0

    # 2/2 cross-ISA (arm64 macOS vs x86_64 Linux) bit-exact SHA-256 on 1.00 GB enwik9
    e9_cm11 = [r for r in rows if r["corpus_tier"] == "enwik9_1000MB" and r["codec"] == CM11_LABEL]
    assert len(e9_cm11) == 2
    assert len({r["archive_sha256"] for r in e9_cm11}) == 1
    for r in e9_cm11:
        assert int(r["raw_bytes"]) == 1_000_000_000
        assert r["lossless_sha256_verified"] == "True"

    # 3. Verify 26-file Universal Blind Out-of-Domain Gauntlet (Canterbury 11 + Large 3 + Silesia 12)
    u26_rows = list(csv.DictReader((ART_DIR / "phase55_universal_26file_gauntlet.csv").open(encoding="utf-8")))
    u26_meta = json.loads((ART_DIR / "phase55_universal_26file_meta.json").read_text(encoding="utf-8"))
    assert len(u26_rows) == 26
    assert u26_meta["zero_filename_inspection_enforced_via_opaque_inputs"] is True
    assert u26_meta["zero_raw_corpus_files_persisted_in_git"] is True
    assert u26_meta["lossless_sha256_verified_count"] == 26
    assert u26_meta["wasm_30export_decoder_bytes"] == 14_752
    assert u26_meta["cm11_beats_or_ties_cm10_count"] == "26/26"

    modes_seen = {r["cm11_selected_mode"] for r in u26_rows}
    assert len(modes_seen) == 5, f"Expected all 5 blind CM11 modes triggered, got {modes_seen}"
    for r in u26_rows:
        assert r["lossless_sha256_verified"] == "True"
        assert int(r["cm11_payload_bytes"]) < int(r["cm10_payload_bytes"])

    by_file = {r["file_name"]: r for r in u26_rows}
    assert int(by_file["E.coli"]["cm11_payload_bytes"]) < int(by_file["E.coli"]["xz_9e_bytes"])
    assert int(by_file["ptt5"]["cm11_payload_bytes"]) < int(by_file["ptt5"]["xz_9e_bytes"])
    assert int(by_file["mr"]["cm11_payload_bytes"]) < int(by_file["mr"]["xz_9e_bytes"])
    assert int(by_file["x-ray"]["cm11_payload_bytes"]) < int(by_file["x-ray"]["xz_9e_bytes"])
    assert int(by_file["ooffice"]["cm11_payload_bytes"]) < int(by_file["ooffice"]["xz_9e_bytes"])

    for suite_key in ("canterbury_11_aggregate", "large_3_aggregate", "silesia_12_aggregate", "universal_26_aggregate"):
        agg = u26_meta[suite_key]
        assert int(agg["cm11_payload_bytes"]) < int(agg["cm10_payload_bytes"])
        assert int(agg["cm11_payload_bytes"]) < int(agg["xz_9e_payload_bytes"])
        assert int(agg["cm11_payload_bytes"]) < int(agg["zstd_19_payload_bytes"])


def test_claim_la118_wm_bfws_live_arc3_scorecard_kaggle_v3_and_benes_arc_lut6_v2() -> None:
    raw_txt = (ART_DIR / "phase55_wm_arc3_and_arc12_meta.json").read_text(encoding="utf-8")
    assert "KGAT_" not in raw_txt and "0f64ff84" not in raw_txt
    meta = json.loads(raw_txt)

    # 1. Yosys 144/144 $lut miter
    miter_rows = list(csv.DictReader((ART_DIR / "phase55_cm11_neuralut_wm_lut6_miter.csv").open(encoding="utf-8")))
    assert len(miter_rows) == 4
    assert sum(int(r["slices_compiled"]) for r in miter_rows) == 24
    assert sum(int(r["lut6_cells"]) for r in miter_rows) == 144
    assert sum(int(r["minterms_verified"]) for r in miter_rows) == 9_216
    assert sum(int(r["yosys_miter_mismatches"]) for r in miter_rows) == 0

    # 2. Live https://three.arcprize.org WM-BFWS scorecard strictly beating Phase 54 ae3e6a55
    live = meta["live_three_arcprize_org_wm_bfws_receipt"]
    assert live["operation_mode"] == "ONLINE"
    assert len(live["scorecard_id"]) == 36
    assert live["zero_mechanic_solvers_imported"] is True
    assert live["single_make_per_game_verified"] is True
    assert int(live["levels_completed"]) > 9
    assert float(live["server_overall_score"]) > 0.4684

    # 3. Local single-scorecard Tier-1B WM-BFWS strictly beating Phase 54 (18/25, 20/183, 0.4800)
    t1b = meta["local_single_scorecard_tier1b_wm_bfws"]
    assert t1b["single_make_per_game_verified"] is True
    assert int(t1b["games_with_level_solved"]) > 18
    assert int(t1b["levels_completed"]) > 20
    assert float(t1b["official_scorecard_rhae"]) > 0.4800

    # 4. Honest Three-Tier Audit CSV
    tier_rows = list(csv.DictReader((ART_DIR / "phase55_arc3_honest_three_tier_audit.csv").open(encoding="utf-8")))
    assert len(tier_rows) == 7
    by_tier = {r["tier"]: r for r in tier_rows}
    assert by_tier["Tier_1A_Live_Online_Server_WM_BFWS_v40"]["uses_mechanic_solvers"] == "False"
    assert by_tier["Tier_2_Offline_Dev_Split_Mechanic_Synthesis"]["uses_mechanic_solvers"] == "True"
    assert int(by_tier["Tier_3_Post_Solve_Hardware_LUT6_Compilation"]["levels_completed"]) == 1464

    # 5. Beneš-ARC-LUT6 v2 across 920 public ARC-AGI-1 & ARC-AGI-2 tasks
    arc12 = meta["benes_arc_lut6_v2_920_public_tasks"]
    assert arc12["total_tasks"] == 920
    assert arc12["zero_test_output_peeking"] is True
    assert arc12["zero_raw_grids_persisted_in_git"] is True
    assert float(arc12["unsound_train_inconsistent_commits_pct"]) == 0.0
    assert int(arc12["v2_total_solved_phase55"]) >= 88
    assert int(arc12["v2_total_solved_phase55"]) >= int(arc12["v1_total_solved_phase54"]) + 28
    assert int(arc12["splits"]["ARC_AGI_2_Public_Eval_Full120"]["test_exact_all_pairs"]) > 0

    # 6. Kaggle Cloud v3 COMPLETE & AST purity of arc3_world_model_lut6_agent.py
    kag = meta["kaggle_cloud_kernel_v3"]
    assert "COMPLETE" in str(kag["status"]).upper()
    wm_src = (REPO_ROOT / "src" / "clai" / "frontier" / "arc3_world_model_lut6_agent.py").read_text(encoding="utf-8")
    for node in ast.walk(ast.parse(wm_src)):
        if isinstance(node, ast.Import):
            assert all("_ubfws_solvers" not in a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert "_ubfws_solvers" not in (node.module or "")


def test_claim_la119_waios_36_fabric_conformance_and_window35_four_silicon() -> None:
    fab_rows = list(csv.DictReader((ART_DIR / "phase55_waios_36fabric_conformance.csv").open(encoding="utf-8")))
    assert len(fab_rows) == 36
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
        "33_ISA_AArch64_BE_BigEndian_Armv8",
        "34_DSP_Qualcomm_Hexagon_QDSP6_VLIW",
        "35_FP_Haskell_GHC9_PureFunctional_Arm64",
        "36_HPC_Fortran2023_GFortran_Native_x86_64",
    ):
        assert req_id in fab_ids

    nrf = json.loads((ART_DIR / "phase55_nrf52832_window35_sram.json").read_text(encoding="utf-8"))
    assert nrf["zero_flash_nvmc_writes"] is True
    assert nrf["clean_sysresetreq_restored"] is True
    assert int(nrf["sram_total_used_bytes"]) <= 65_536
    assert nrf["waios_full_256bit_clean_blake3"] == ref_dig
    assert nrf["waios_full_256bit_row77_fault_blake3"] == flt_dig
    assert float(nrf["w35_vs_w35b_dwt_cycle_speedup_x"]) > 100.0
    assert nrf["board_metered"] is False and nrf["measured_j"] is None

    w35_rows = list(csv.DictReader((ART_DIR / "phase55_window35_cross_silicon.csv").open(encoding="utf-8")))
    assert len(w35_rows) == 4
    for r in w35_rows:
        assert float(r["latency_speedup_x"]) > 80.0
        assert float(r["energy_reduction_x"]) > 45.0
        if "Thor" in r["host_label"]:
            assert r["board_metered"] == "True"
            assert float(r["w35_measured_nj_per_op_vdd_cpu"]) > 0.0
            assert float(r["energy_reduction_x"]) > 100.0
            assert r["w35_reported_nj_per_op"] == ""
        elif "nRF52832" in r["host_label"]:
            assert r["board_metered"] == "False"
            assert r["w35_measured_nj_per_op_vdd_cpu"] == ""
            assert r["w35_reported_nj_per_op"] == ""
        else:
            assert r["board_metered"] == "False"
            assert r["w35_measured_nj_per_op_vdd_cpu"] == ""
            assert float(r["w35_reported_nj_per_op"]) > 0.0


def test_claim_la120_openxc7_30export_14752b_wasm_lesson6_and_226_six_kernel_proofs_1592_fleet() -> None:
    xc7 = json.loads((ART_DIR / "openxc7_cm11_neuralut_wm_timing.json").read_text(encoding="utf-8"))
    assert xc7["top_module"] == "clai_cm11_neuralut_wm_xc7a200t_top"
    assert xc7["dsp48e1_used"] == 0
    assert xc7["vault16_banks"] == 16
    assert float(xc7["post_par_max_freq_mhz"]) > 100.0
    assert xc7["cm11_neuralut_wm_64minterm_rtl_mismatches"] == 0
    assert xc7["joulebit6_64code_rtl_mismatches"] == 0
    assert xc7["board_metered"] is False and xc7["measured_j"] is None
    bit_p = REPO_ROOT / xc7["emitted_bitstream_path"]
    assert bit_p.is_file() and bit_p.stat().st_size == int(xc7["emitted_bitstream_bytes"])

    wasm_p = ART_DIR / "wasm" / "lut6_core.wasm"
    web_wasm_p = REPO_ROOT / "paper" / "web" / "lut6_core.wasm"
    hashed_wasm_p = REPO_ROOT / "paper" / "web" / "lut6_core.a4cd5c8fe0cc.wasm"
    assert wasm_p.read_bytes() == web_wasm_p.read_bytes() == hashed_wasm_p.read_bytes()
    assert wasm_p.stat().st_size == 14_752
    assert wasm_p.stat().st_size < 16_334  # Strictly smaller than Phase 54's 29-export WASM!

    node_probe = (
        "const fs = require('fs');\n"
        f"const buf = fs.readFileSync({str(wasm_p)!r});\n"
        "(async () => {\n"
        "  const { instance } = await WebAssembly.instantiate(buf, {});\n"
        "  const ex = Object.keys(instance.exports).filter(k => k.startsWith('wasm_'));\n"
        "  const a1 = (1 | (3 << 6) | (15 << 12) | (0b000001 << 16) | (0b000011 << 22) | (0 << 28)) >>> 0;\n"
        "  const a2 = (7 | ((0b010111 << 24) >>> 0)) >>> 0;\n"
        "  const r1 = instance.exports.wasm_eval_cm11_neuralut_wm_vault16_lut6(a1, a2) >>> 0;\n"
        "  const r2 = instance.exports.wasm_eval_cm11_neuralut_wm_vault16_lut6((a1 | (1 << 28)) >>> 0, a2) >>> 0;\n"
        "  console.log(JSON.stringify({n: ex.length, r1, r2}));\n"
        "})();\n"
    )
    v8 = json.loads(subprocess.check_output(["node", "-e", node_probe], text=True).strip())
    assert v8["n"] == 30
    r1 = int(v8["r1"])
    assert ((r1 >> 30) & 3) == 1
    assert ((r1 >> 26) & 15) == 15
    assert ((r1 >> 20) & 3) == 1  # Mode 1: Genomic 2-Bit Watson-Crick ACGT
    assert ((r1 >> 18) & 3) == 3  # Leaf-A mental goal commit
    assert ((r1 >> 16) & 3) == 3  # Skip-Root commit
    assert ((int(v8["r2"]) >> 30) & 3) == 2

    lean = json.loads((ART_DIR / "lean4_formal_proofs_meta.json").read_text(encoding="utf-8"))
    assert lean["total_kernel_checked_theorems"] == 226
    assert lean["module_theorem_counts"]["LtcbCm11NeuraLutWmWaios36"] == 8
    assert lean["independent_kernels_passed"] == 6
    assert lean["sorry_count"] == 0
    assert lean["custom_axiom_count"] == 0
    assert lean["ofReduceBool_native_decide_count"] == 0

    fleet = json.loads((ART_DIR / "openie_fleet_six_kernel_paranoid_audit.json").read_text(encoding="utf-8"))
    assert fleet["total_theorems_and_lemmas"] == 1_592
    assert fleet["all_six_kernels_passed_sandboxed"] is True

    for ext in ("svg", "png"):
        fp = REPO_ROOT / "paper" / "figures" / f"ltcb-cm11-universal-stride-wm-arc3-and-waios36.{ext}"
        assert fp.is_file() and fp.stat().st_size > 12_000


def test_phase55_six_lesson_glass_box_tutorial_and_zero_secret_hygiene() -> None:
    tut_md = (REPO_ROOT / "docs" / "tutorials" / "from_pixels_to_lut6_silicon.md").read_text(encoding="utf-8")
    assert "Lesson 6" in tut_md
    assert "NeuraLUT-Assemble" in tut_md
    tut_out = subprocess.check_output(
        [sys.executable, str(REPO_ROOT / "scripts" / "tutorial_walkthrough_arc3_and_lut6.py")],
        cwd=str(REPO_ROOT),
        env={**dict(__import__("os").environ), "PYTHONPATH": f"{REPO_ROOT}:{REPO_ROOT / 'src'}"},
        text=True,
        timeout=30,
    )
    assert "ALL 6 GLASS-BOX TUTORIAL LESSONS VERIFIED SUCCESSFULLY" in tut_out
    assert "LESSON 6" in tut_out
    # Verify zero API token substrings in any Phase 55 artifact
    for p in ART_DIR.glob("phase55_*"):
        txt = p.read_text(encoding="utf-8")
        assert ("KGAT" + "_") not in txt
        assert ("0f64" + "ff84") not in txt

