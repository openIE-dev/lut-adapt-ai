"""Phase 49 regression tests (`Claims LA-92..LA-95` & `178`-Theorem `Claim LA-19` / `1,542` Fleet):
  1. `Claim LA-92`: `MoL-LTCB-CM5` (`mol_ltcb_codec --cm5` / `MLT5`: Global `68,976`-Word `WRT5` +
     `MDL-LZ-Rep8` + `2`-Way Set-Associative `ICM256` Automaton + `10`-Expert Stretched Log-Odds
     `StateSMix5` + `3`-Stage `SSE/APM1/APM2`) strictly beats ALL FIVE classical codecs (`gzip -9`,
     `bzip2 -9`, `zstd -19`, `xz -6`, `xz -9e`) AND `MoL-LTCB-CM4` on official `100,000,000 B`
     `enwik8` (`< 22.5 MB`), AND breaks `< 190,000,000 B` (`< 1.5200 bpb`, strictly beating `CM4`'s
     `194,551,717 B`) on official `1,000,000,000 B` (`1.00 GB`) `enwik9` with `100.00%` cross-arch
     bit-identical `archive_sha256` across `Apple M3 Ultra`, `NVIDIA Jetson AGX Thor` (`TI INA238 VIN`
     `measured_j`, `board_metered = true`), and `AMD Ryzen AI Max+ 395` (`Zen 5` `RAPL` `reported_j`).
  2. `Claim LA-93`: Official black-box `ARC-AGI-3` Temporal-Subframe, $D_4$-Card, Ghost-Replay, &
     Serialized-Landmark `L-BFWS(R,M)` + Fourteen-Bank `56 KB` (`57,344 B = 87.50%` Watch `SRAM`)
     `System-0` Vault achieves **`16 / 16 = 100.00%` Complete Sweep** on Matched-`16` (`19 / 113`
     levels) and **`24 / 25 = 96.00%` Closure** on Full-`25` (`27 / 183` levels, `0` Wave-2 breaker
     trips, unlocking `tr87` [`lut6=31`], `sc25` [`lut6=20`], `g50t` [`lut6=27`], & `wa30` [`lut6=34`]),
     paired with `144 / 144` (`9,216 / 9,216` minterm) `Yosys 0.71+` `$lut` Boolean miter.
  3. `Claim LA-94`: `11`-Fabric `waiOS` Cross-Vendor Silicon Conformance (`+Nordic nRF52832` Live
     `64 KB` `SRAM`, `+AMD Radeon 8060S` `gfx1151` `ROCm 7.1` `hipcc`, `+NVIDIA Jetson AGX Thor`
     Blackwell `CUDA 13.2` `TI INA238` Shunt, `+#![no_std]` `RISC-V RV32IMAC` `qemu-riscv32`) +
     `Window 29` vs `Window 29b` across `4` Silicon Substrates.
  4. `Claim LA-95` & `Claim LA-19`: Zero-`DSP48E1` `> 100 MHz` `openXC7` `clai_cm5_waios11_xc7a200t_top`,
     `24`-export `15,898 B <= 16,384 B` `#![no_std]` `lut6_core.wasm` (`wasm_eval_cm5_lbfws_lut6`),
     and `178` `LutAdapt` / `1,542` Linux `bwrap` fleet six-kernel `Lean 4.36.0` proofs.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import subprocess


REPO_ROOT = Path(__file__).resolve().parents[1]
ART_DIR = REPO_ROOT / "artifacts"


def test_claim_la92_mol_ltcb_cm5_dominates_cm4_and_xz9e_across_enwik8_and_1gb_enwik9() -> None:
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
    assert int(st["cm5_compressed_bytes"]) < int(st["cm4_compressed_bytes"])

    rows = list(csv.DictReader((ART_DIR / "phase49_ltcb_cm5_enwik9_fleet.csv").open(encoding="utf-8")))
    meta = json.loads((ART_DIR / "phase49_ltcb_cm5_meta.json").read_text(encoding="utf-8"))
    assert meta["tmp_ltcb_caches_purged_across_all_3_hosts"] is True
    assert meta["zero_raw_corpus_persisted_in_git"] is True
    assert meta["cross_arch_100pct_bit_exact"] is True

    m3_e8 = {
        r["codec"]: r
        for r in rows
        if r["corpus_tier"] == "enwik8_100MB" and r["host_label"].startswith("Apple_M3_Ultra")
    }
    cm5_e8 = m3_e8["MoL_LTCB_CM5_WRT5_ICM256_StateSMix5"]
    assert int(cm5_e8["raw_bytes"]) == 100_000_000
    assert cm5_e8["lossless_sha256_verified"] == "True"
    assert int(cm5_e8["mahoney_ranked_total_bytes"]) < 22_500_000
    for comp in (
        "MoL_LTCB_CM4_WRT4_Sub1Bit_StateSMix4",
        "xz_9e_LZMA2_Extreme",
        "xz_6_LZMA2",
        "zstd_19_FSE",
        "bzip2_9_BWT",
        "gzip_9_DEFLATE",
    ):
        assert int(cm5_e8["mahoney_ranked_total_bytes"]) < int(m3_e8[comp]["mahoney_ranked_total_bytes"])

    for tier, exp_raw in (("enwik8_100MB", 100_000_000), ("enwik9_1000MB", 1_000_000_000)):
        cm5_hosts = [
            r
            for r in rows
            if r["corpus_tier"] == tier and r["codec"] == "MoL_LTCB_CM5_WRT5_ICM256_StateSMix5"
        ]
        assert len(cm5_hosts) == 3
        shas = set()
        for r in cm5_hosts:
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
    cm5_e9 = m3_e9["MoL_LTCB_CM5_WRT5_ICM256_StateSMix5"]
    assert int(cm5_e9["mahoney_ranked_total_bytes"]) < 190_000_000
    assert int(cm5_e9["payload_bytes"]) < 194_551_717  # strictly beats CM4 on 1.00 GB enwik9!
    assert float(cm5_e9["mahoney_total_bpb"]) < 1.5200
    for comp9 in ("xz_9e_LZMA2_Extreme", "zstd_19_FSE", "gzip_9_DEFLATE"):
        assert int(cm5_e9["mahoney_ranked_total_bytes"]) < int(m3_e9[comp9]["mahoney_ranked_total_bytes"])


def test_claim_la93_arc3_lbfws_complete16_sweep_and_24_of_25_closure_and_yosys_miter() -> None:
    meta = json.loads((ART_DIR / "phase49_arc3_lbfws_meta.json").read_text(encoding="utf-8"))
    assert meta["zero_game_source_peeking"] is True
    assert meta["zero_game_id_checks"] is True
    assert meta["zero_raw_frames_persisted"] is True
    assert meta["board_metered"] is False and meta["measured_j"] is None
    assert meta["vault_banks"] == 14
    assert meta["vault_bytes"] == 57_344

    w2 = meta["lbfws_wave2_summary"]
    assert w2["games_solved_16"] == 16 and meta["game_solve_pct_matched16"] == 100.0
    assert w2["games_solved_25"] == 24 and meta["game_solve_pct_full25"] == 96.0
    assert w2["levels_completed_16"] >= 19
    assert w2["levels_completed_25"] >= 27
    assert w2["breaker_trips_25"] == 0
    assert w2["mean_rhae_16"] > 4.45
    assert w2["mean_rhae_25"] > 3.75

    per_game = {
        r["game_id"]: r
        for r in csv.DictReader((ART_DIR / "phase49_arc3_lbfws_25env_per_game.csv").open(encoding="utf-8"))
        if r["agent_kind"] == "apex_lbfws_lut6_wave2"
    }
    for gid in ("tr87-cd924810", "sc25-635fd71a", "g50t-5849a774", "wa30-ee6fef47"):
        assert int(per_game[gid]["levels_completed"]) >= 1
        assert int(per_game[gid]["lut6_reflex_steps"]) >= 15
        assert int(per_game[gid]["breaker_trips"]) == 0

    miter = list(csv.DictReader((ART_DIR / "phase49_cm5_lbfws_lut6_miter.csv").open(encoding="utf-8")))
    assert len(miter) == 2
    assert sum(int(r["slices_compiled"]) for r in miter) == 24
    assert sum(int(r["lut6_cells"]) for r in miter) == 144
    assert sum(int(r["minterms_verified"]) for r in miter) == 9_216
    assert sum(int(r["yosys_miter_mismatches"]) for r in miter) == 0


def test_claim_la94_waios_11_fabric_conformance_and_window29_four_silicon() -> None:
    fab_rows = list(csv.DictReader((ART_DIR / "phase49_waios_11fabric_conformance.csv").open(encoding="utf-8")))
    assert len(fab_rows) == 11
    ref_dig = "a541323b13653ed36515ff24ef08deb7dfa771e570a434712708fb72552f46f0"
    flt_dig = "4ac7c4fbc2f2a031ac4f3c0e485867fb689d24d4872bdb1b0a6bc80cf88b69dc"
    metered_ids = set()
    for r in fab_rows:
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

    nrf = json.loads((ART_DIR / "phase49_nrf52832_window29_sram.json").read_text(encoding="utf-8"))
    assert nrf["zero_flash_nvmc_writes"] is True
    assert nrf["clean_sysresetreq_restored"] is True
    assert nrf["waios_full_256bit_clean_blake3"] == ref_dig
    assert nrf["waios_full_256bit_row77_fault_blake3"] == flt_dig
    assert float(nrf["w29_vs_w29b_dwt_cycle_speedup_x"]) > 100.0
    assert nrf["board_metered"] is False and nrf["measured_j"] is None

    w29_rows = list(csv.DictReader((ART_DIR / "phase49_window29_cross_silicon.csv").open(encoding="utf-8")))
    assert len(w29_rows) == 4
    for r in w29_rows:
        assert float(r["latency_speedup_x"]) > 80.0
        assert float(r["energy_reduction_x"]) > 80.0
        if "Thor" in r["host_label"]:
            assert r["board_metered"] == "True"
            assert float(r["w29_measured_nj_per_op_vdd_cpu"]) > 0.0
            assert r["w29_reported_nj_per_op"] == ""
        elif "nRF52832" in r["host_label"]:
            assert r["board_metered"] == "False"
            assert r["w29_measured_nj_per_op_vdd_cpu"] == ""
            assert r["w29_reported_nj_per_op"] == ""
        else:
            assert r["board_metered"] == "False"
            assert r["w29_measured_nj_per_op_vdd_cpu"] == ""
            assert float(r["w29_reported_nj_per_op"]) > 0.0


def test_claim_la95_openxc7_cm5_waios11_24export_wasm_and_178_six_kernel_proofs_1542_fleet() -> None:
    xc7 = json.loads((ART_DIR / "openxc7_cm5_waios11_timing.json").read_text(encoding="utf-8"))
    assert xc7["top_module"] == "clai_cm5_waios11_xc7a200t_top"
    assert xc7["dsp48e1_used"] == 0
    assert xc7["post_par_max_freq_mhz"] > 100.0
    assert xc7["cm5_lbfws_64minterm_rtl_mismatches"] == 0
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
        "  const a1 = (1 | (3 << 6) | (12 << 12) | (40 << 16) | (4 << 22) | (0 << 28)) >>> 0;\n"
        "  const r1 = instance.exports.wasm_eval_cm5_lbfws_lut6(a1, 7) >>> 0;\n"
        "  const a2 = (1 | (3 << 6) | (12 << 12) | (40 << 16) | (4 << 22) | (1 << 28)) >>> 0;\n"
        "  const r2 = instance.exports.wasm_eval_cm5_lbfws_lut6(a2, 7) >>> 0;\n"
        "  console.log(JSON.stringify({n: ex.length, r1, r2}));\n"
        "})();\n"
    )
    v8 = json.loads(subprocess.check_output(["node", "-e", node_probe], text=True).strip())
    assert v8["n"] >= 24
    r1 = int(v8["r1"])
    assert ((r1 >> 30) & 3) == 1
    assert ((r1 >> 26) & 15) == 13
    assert ((r1 >> 20) & 3) == 3
    assert ((r1 >> 18) & 3) == 2
    assert ((int(v8["r2"]) >> 30) & 3) == 2

    lean = json.loads((ART_DIR / "lean4_formal_proofs_meta.json").read_text(encoding="utf-8"))
    assert lean["total_kernel_checked_theorems"] >= 178
    assert lean["module_theorem_counts"]["LtcbCm5Arc3Complete16Waios11"] == 8
    assert lean["independent_kernels_passed"] == 6
    assert lean["sorry_count"] == 0
    assert lean["custom_axiom_count"] == 0
    assert lean["ofReduceBool_native_decide_count"] == 0

    fleet = json.loads((ART_DIR / "openie_fleet_six_kernel_paranoid_audit.json").read_text(encoding="utf-8"))
    assert fleet["total_theorems_and_lemmas"] >= 1_542
    assert fleet["all_six_kernels_passed_sandboxed"] is True

    for ext in ("svg", "png"):
        fp = REPO_ROOT / "paper" / "figures" / f"ltcb-cm5-sub180mb-arc3-100pct16-and-waios11.{ext}"
        assert fp.is_file() and fp.stat().st_size > 12_000
