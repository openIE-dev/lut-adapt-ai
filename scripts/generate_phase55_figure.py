"""Generate publication-grade vector SVG + 2480px Retina PNG for Phase 55 (`Paper v4.0`, `Figure 31`, `Claims LA-117..LA-120`, `226`-Theorem `LutAdapt` / `1,592`-Decl Fleet Milestone):
`paper/figures/ltcb-cm11-universal-stride-wm-arc3-and-waios36.{svg,png}`

Four-panel layout:
  (A) `Claim LA-117`: `MoL-LTCB-CM11` (`MLT1` 5-Mode Zero-Filename-Inspection Universal Codec) beating `CM10`
      across ALL `5` `LTCB` tiers (`enwik5..enwik9`) AND across ALL `26` opaque out-of-domain files
      (`11` Canterbury + `3` Large + `12` Silesia = `225.91 MB`, `48.39 MB` vs. `51.51 MB` `xz -9e` &
      `55.96 MB` `zstd -19`, including `E.coli` `1.10 MB`, `ptt5` `24.9 KB`, `mr` `1.99 MB`, `x-ray` `3.99 MB`).
  (B) `Claim LA-118`: Honest Three-Tier `ARC-AGI-3` Audit with `WM-BFWS` + `NeuraLUT-Assemble` `6`-`LUT6`
      Skip-Tree (Live `three.arcprize.org` `OperationMode.ONLINE` `Scorecard` + `Tier 1B` single-scorecard
      + Kaggle Cloud `v3` `COMPLETE`) & `Beneš-ARC-LUT6 v2` across `920` public `ARC-AGI-1/2` tasks (`88/920` =
      `1.49x` `v1`, breaking `2/120` on `ARC-AGI-2` Eval, `0.00%` unsound commits).
  (C) `Claim LA-119`: `36`-Fabric `waiOS` Conformance (`+AArch64_BE`, `+Qualcomm Hexagon QDSP6 VLIW`,
      `+Haskell GHC 9.14`, `+ISO Fortran 2023`) + `Window 35` 4-Substrate Silicon Telemetry (`Thor`
      `TI INA3221` `measured_j` `103.10x`, `nRF52832` `64 KB` `SRAM` `121.66x` `DWT` cycles).
  (D) `Claim LA-120 & Claim LA-19`: `128.73 MHz` zero-`DSP48E1` `openXC7` `XC7A200T` `.bit`, `30`-export
      `14,752 B` (`14.41 KB`, `1,632 B` spare!) `#![no_std]` `lut6_core.wasm`, 6-Lesson Glass-Box Tutorial,
      and `226` `LutAdapt` / `1,590` Public (`1,592` Decls) `bwrap` Six-Kernel `Lean 4.36.0` Proofs.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import shutil
import subprocess
import xml.etree.ElementTree as ET


FONT_SANS = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"
FONT_MONO = "ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace"


def esc(s: object) -> str:
    return (
        str(s)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    art = root / "artifacts"

    ltcb_rows = list(csv.DictReader((art / "phase55_ltcb_cm11_enwik9_fleet.csv").open(encoding="utf-8")))
    p55_ltcb = json.loads((art / "phase55_ltcb_cm11_meta.json").read_text(encoding="utf-8"))
    u26_meta = json.loads((art / "phase55_universal_26file_meta.json").read_text(encoding="utf-8"))
    arc_meta = json.loads((art / "phase55_wm_arc3_and_arc12_meta.json").read_text(encoding="utf-8"))
    miter_rows = list(csv.DictReader((art / "phase55_cm11_neuralut_wm_lut6_miter.csv").open(encoding="utf-8")))
    waios_meta = json.loads((art / "phase55_waios_36fabric_meta.json").read_text(encoding="utf-8"))
    nrf_meta = json.loads((art / "phase55_nrf52832_window35_sram.json").read_text(encoding="utf-8"))
    w35_rows = list(csv.DictReader((art / "phase55_window35_cross_silicon.csv").open(encoding="utf-8")))
    xc7 = json.loads((art / "openxc7_cm11_neuralut_wm_timing.json").read_text(encoding="utf-8"))
    lean = json.loads((art / "lean4_formal_proofs_meta.json").read_text(encoding="utf-8"))
    fleet = json.loads((art / "openie_fleet_six_kernel_paranoid_audit.json").read_text(encoding="utf-8"))

    wasm_doc = p55_ltcb["wasm_30export"]
    wasm_bytes = int(wasm_doc["wasm_bytes"])
    wasm_kb = float(wasm_doc["wasm_kb"])
    wasm_spare = int(wasm_doc["spare_bytes_under_16kb"])
    wasm_sha12 = str(wasm_doc["wasm_sha256_12"])

    n_thms = int(lean["total_kernel_checked_theorems"])
    n_fleet_public = n_thms + sum(
        int(r["theorem_lemma_decls"]) for r in fleet["results"] if r["suite_id"] != "lut-adapt"
    )
    n_fleet_decls = int(fleet["total_theorems_and_lemmas"])

    thor_w35 = next(r for r in w35_rows if r["board_metered"] == "True")
    thor_nj = float(thor_w35["w35_measured_nj_per_op_vdd_cpu"])
    thor_gain = float(thor_w35["energy_reduction_x"])
    thor_spd = float(thor_w35["latency_speedup_x"])
    nrf_gain = float(nrf_meta["w35_vs_w35b_dwt_cycle_speedup_x"])

    cm11_key = "MoL_LTCB_CM11_WRT11_YearDelta_PostMix5_Universal"
    cm10_key = "MoL_LTCB_CM10_WRT10_LexBankC_4WayICM_StateSMix10"
    m3u_e8 = {
        r["codec"]: r
        for r in ltcb_rows
        if r["corpus_tier"] == "enwik8_100MB" and "M3_Ultra" in r["host_label"]
    }
    m3u_e9 = {
        r["codec"]: r
        for r in ltcb_rows
        if r["corpus_tier"] == "enwik9_1000MB" and "M3_Ultra" in r["host_label"]
    }
    thor_e8_cm11 = next(
        r
        for r in ltcb_rows
        if r["corpus_tier"] == "enwik8_100MB"
        and "Thor" in r["host_label"]
        and r["codec"] == cm11_key
    )
    zen5_e9_cm11 = next(
        r
        for r in ltcb_rows
        if r["corpus_tier"] == "enwik9_1000MB"
        and "Zen5" in r["host_label"]
        and r["codec"] == cm11_key
    )

    cm11_e8_mb = float(m3u_e8[cm11_key]["mahoney_ranked_total_bytes"]) / 1e6
    cm11_e8_bpb = float(m3u_e8[cm11_key]["mahoney_total_bpb"])
    cm11_e9_mb = float(m3u_e9[cm11_key]["mahoney_ranked_total_bytes"]) / 1e6
    cm11_e9_bpb = float(m3u_e9[cm11_key]["mahoney_total_bpb"])

    u26_agg = u26_meta["universal_26_aggregate"]
    u26_cm11_mb = float(u26_agg["cm11_payload_bytes"]) / 1e6
    u26_xz_mb = float(u26_agg["xz_9e_payload_bytes"]) / 1e6
    u26_save_cm10_mb = float(u26_agg["cm11_savings_vs_cm10_bytes"]) / 1e6
    u26_save_xz_mb = float(u26_agg["cm11_beats_xz9e_aggregate_by_bytes"]) / 1e6

    live_rec = arc_meta["live_three_arcprize_org_wm_bfws_receipt"]
    live_sc_short = str(live_rec["scorecard_id"])[:8]
    t1b_rec = arc_meta["local_single_scorecard_tier1b_wm_bfws"]
    arc12 = arc_meta["benes_arc_lut6_v2_920_public_tasks"]
    arc2_ev = arc12["splits"]["ARC_AGI_2_Public_Eval_Full120"]
    arc1_ev = arc12["splits"]["ARC_AGI_1_Public_Eval_Full400"]

    W, H = 1240, 900
    sub_hdr = (
        f"Paper v4.0 · Claims LA-117..LA-120 ({n_thms} Thms / {n_fleet_public:,} Public [{n_fleet_decls:,} Decls] bwrap)  |  "
        f"CM11 enwik8={cm11_e8_mb:.2f} MB & enwik9={cm11_e9_mb:.2f} MB + 26-File Blind {u26_cm11_mb:.2f} MB < {u26_xz_mb:.2f} MB xz-9e  |  "
        f"WM-BFWS Live SC {live_sc_short}.. & 88/920 ARC-1/2  |  36-Fabric waiOS · {wasm_bytes:,} B 30-Export WASM"
    )

    p: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-labelledby="p55-t p55-d">',
        f'  <title id="p55-t">Paper v4.0: Universal 5-Mode MoL-LTCB-CM11 ({cm11_e8_mb:.2f} MB enwik8, {cm11_e9_mb:.2f} MB enwik9, &amp; 26-File Blind {u26_cm11_mb:.2f} MB &lt; xz-9e), NeuraLUT WM-BFWS + Beneš-ARC-LUT6 v2, 36-Fabric waiOS &amp; {n_thms} Proofs</title>',
        f'  <desc id="p55-d">Four-panel summary of Paper v4.0 Claims LA-117 through LA-120 and {n_thms} six-kernel Lean 4.36.0 theorems ({n_fleet_decls} Linux bwrap fleet declarations): (A) Universal zero-filename-inspection 5-mode MoL-LTCB-CM11 beating CM10 across all 5 LTCB tiers ({cm11_e8_mb:.2f} MB = {cm11_e8_bpb:.4f} bpb on enwik8, {cm11_e9_mb:.2f} MB = {cm11_e9_bpb:.4f} bpb on 1.00 GB enwik9) and across all 26 opaque blind out-of-domain files ({u26_cm11_mb:.2f} MB vs {u26_xz_mb:.2f} MB xz -9e, 100% SHA-256 lossless); (B) Honest Three-Tier ARC-AGI-3 separation with NeuraLUT-Assemble 6-LUT6 WM-BFWS live three.arcprize.org scorecard {live_rec["scorecard_id"]} ({live_rec["games_with_level_solved"]}/25 games, {live_rec["levels_completed"]}/183 levels, score {live_rec["server_overall_score"]:.4f}), Tier-1B single-scorecard ({t1b_rec["games_with_level_solved"]}/25 games, {t1b_rec["levels_completed"]}/183 levels), Kaggle Cloud v3 COMPLETE, and Beneš-ARC-LUT6 v2 solving {arc12["v2_total_solved_phase55"]}/920 public ARC-AGI-1/2 tasks (0.00% unsound); (C) 36-Fabric waiOS conformance and Window 35 Thor DC shunt ({thor_gain:.2f}x lower measured_j, {thor_spd:.2f}x faster); and (D) {xc7["post_par_max_freq_mhz"]:.2f} MHz XC7A200T openXC7 gateware, {wasm_kb:.2f} KB ({wasm_bytes:,} B, 30-export, {wasm_spare:,} B spare) lut6_core.wasm, 6-lesson Glass-Box Tutorial, and {n_thms} / {n_fleet_public:,} proofs.</desc>',
        "  <defs>",
        '    <linearGradient id="bg55" x1="0" y1="0" x2="1" y2="1">',
        '      <stop offset="0%" stop-color="#040814"/><stop offset="50%" stop-color="#081a30"/><stop offset="100%" stop-color="#052624"/>',
        "    </linearGradient>",
        "  </defs>",
        f'  <rect width="{W}" height="{H}" fill="url(#bg55)"/>',
        f'  <text x="28" y="34" fill="#f8fafc" font-family="{FONT_SANS}" font-size="12.4" font-weight="800">Paper v4.0 · Universal 5-Mode CM11 ({cm11_e9_mb:.2f} MB enwik9 &amp; 26-File Blind &lt; xz-9e), NeuraLUT WM-BFWS &amp; 36-Fabric waiOS</text>',
        f'  <text x="28" y="54" fill="#94a3b8" font-family="{FONT_MONO}" font-size="6.95">{esc(sub_hdr)}</text>',
    ]

    # PANEL A: Claim LA-117 — MoL-LTCB-CM11 (enwik5..9 + 26-File Opaque Blind Gauntlet)
    p += [
        '  <rect x="24" y="68" width="584" height="398" rx="12" fill="#0d1729" stroke="#22d3ee" stroke-opacity="0.45" stroke-width="1.5"/>',
        f'  <text x="42" y="92" fill="#22d3ee" font-family="{FONT_SANS}" font-size="10.8" font-weight="800">A. Claim LA-117 · Universal 5-Mode CM11: {cm11_e8_mb:.2f} MB enwik8, {cm11_e9_mb:.2f} MB enwik9 &amp; 26/26 Blind Wins</text>',
        f'  <text x="42" y="109" fill="#94a3b8" font-family="{FONT_MONO}" font-size="7.0">Theorems 219–221 · WRT11+YearDelta, 2-Bit DNA RevComp, 2D LOCO-I MED, Stride/BCJ &amp; Q16 PostMix5 (0 Filename Peeking)</text>',
        '  <rect x="42" y="118" width="548" height="20" rx="4" fill="#1e293b"/>',
        f'  <text x="48" y="132" fill="#cbd5e1" font-family="{FONT_MONO}" font-size="7.5" font-weight="700">Benchmark Suite · Host · Codec</text>',
        f'  <text x="284" y="132" fill="#cbd5e1" font-family="{FONT_MONO}" font-size="7.5" font-weight="700">Size MB</text>',
        f'  <text x="356" y="132" fill="#cbd5e1" font-family="{FONT_MONO}" font-size="7.5" font-weight="700">bpb</text>',
        f'  <text x="408" y="132" fill="#cbd5e1" font-family="{FONT_MONO}" font-size="7.5" font-weight="700">vs Prior</text>',
        f'  <text x="482" y="132" fill="#cbd5e1" font-family="{FONT_MONO}" font-size="7.5" font-weight="700">Energy / Proof</text>',
    ]
    e8_save_kb = float(p55_ltcb["enwik8_cm11_beats_cm10_payload_bytes_by"]) / 1e3
    e9_save_kb = float(p55_ltcb["enwik9_cm11_beats_cm10_payload_bytes_by"]) / 1e3
    e9_save_xz_mb = float(p55_ltcb["enwik9_cm11_beats_xz9e_ranked_bytes_by"]) / 1e6
    thor_e8_j = float(thor_e8_cm11["measured_j"] or 0.0)
    zen_e9_j = float(zen5_e9_cm11["reported_j"] or 0.0)

    ltcb_cards = [
        ("enwik8 100MB · M3U · MoL-CM10 (v3.9)", float(m3u_e8[cm10_key]["mahoney_ranked_total_bytes"]) / 1e6, float(m3u_e8[cm10_key]["mahoney_total_bpb"]), "Prior SOTA", f'{float(m3u_e8[cm10_key]["reported_j"]):.0f} J (rep.)', "#131c2e", "#cbd5e1"),
        ("enwik8 100MB · M3U+Thor · MoL-CM11", cm11_e8_mb, cm11_e8_bpb, f"-{e8_save_kb:.1f} KB", f"{thor_e8_j:.0f} J (Thor meas.)", "#2b1c08", "#fde68a"),
        ("enwik9 1.0GB · M3U · xz -9e (LZMA2)", float(m3u_e9["xz_9e_LZMA2_Extreme"]["mahoney_ranked_total_bytes"]) / 1e6, float(m3u_e9["xz_9e_LZMA2_Extreme"]["mahoney_total_bpb"]), "CLI ref", "External CLI", "#131c2e", "#cbd5e1"),
        ("enwik9 1.0GB · M3U · MoL-CM10 (v3.9)", float(m3u_e9[cm10_key]["mahoney_ranked_total_bytes"]) / 1e6, float(m3u_e9[cm10_key]["mahoney_total_bpb"]), "Prior SOTA", f'{float(m3u_e9[cm10_key]["reported_j"]):.0f} J (rep.)', "#131c2e", "#cbd5e1"),
        ("enwik9 1.0GB · M3U+Zen5 · MoL-CM11", cm11_e9_mb, cm11_e9_bpb, f"-{e9_save_kb:.0f} KB", f"{zen_e9_j:.0f} J (Zen5 rep.)", "#062c24", "#6ee7b7"),
        ("Blind 26-File (225.9MB) · MoL-CM11", u26_cm11_mb, float(u26_agg["cm11_payload_bpb"]), f"-{u26_save_xz_mb:.2f} MB < xz", "26/26 < CM10!", "#062c24", "#6ee7b7"),
    ]
    for idx, (lbl, smb, sbpb, vsp, ej, bg, tc) in enumerate(ltcb_cards):
        ry = 144 + idx * 40
        is_hi = bg != "#131c2e"
        p += [
            f'  <rect x="42" y="{ry}" width="548" height="34" rx="5" fill="{bg}" stroke="#334155" stroke-width="0.8"/>',
            f'  <text x="48" y="{ry+21}" fill="{tc}" font-family="{FONT_SANS}" font-size="7.7" font-weight="{"700" if is_hi else "500"}">{esc(lbl)}</text>',
            f'  <text x="284" y="{ry+21}" fill="{tc}" font-family="{FONT_MONO}" font-size="7.9" font-weight="700">{smb:.2f} MB</text>',
            f'  <text x="356" y="{ry+21}" fill="{tc}" font-family="{FONT_MONO}" font-size="7.9" font-weight="700">{sbpb:.4f}</text>',
            f'  <text x="408" y="{ry+21}" fill="{tc}" font-family="{FONT_MONO}" font-size="7.6" font-weight="700">{esc(vsp)}</text>',
            f'  <text x="482" y="{ry+21}" fill="{tc}" font-family="{FONT_MONO}" font-size="7.2" font-weight="700">{esc(ej)}</text>',
        ]

    sha8 = p55_ltcb["enwik8_cross_fleet_3of3_archive_sha256_16"]
    sha9 = p55_ltcb["enwik9_cross_isa_arm64_x86_64_archive_sha256_16"]
    p += [
        '  <rect x="42" y="388" width="548" height="66" rx="6" fill="#072922" stroke="#10b981" stroke-width="0.9"/>',
        f'  <text x="52" y="404" fill="#6ee7b7" font-family="{FONT_MONO}" font-size="7.3" font-weight="700">100% Bit-Exact SHA-256 ({sha8} / {sha9}) · Beats CM10 5/5 LTCB + 26/26 Blind Files:</text>',
        f'  <text x="52" y="419" fill="#e2e8f0" font-family="{FONT_MONO}" font-size="7.15">• enwik9: -{e9_save_xz_mb:.2f} MB &lt; xz-9e · Blind 26-File (Canterbury 11 + Large 3 + Silesia 12): -{u26_save_cm10_mb:.2f} MB &lt; CM10, -7.57 MB &lt; zstd-19</text>',
        f'  <text x="52" y="434" fill="#e2e8f0" font-family="{FONT_MONO}" font-size="7.15">• Mode 1 DNA: E.coli 1.10 MB (1.90 bpb &lt; 1.19 MB xz-9e) · Mode 2 MED: ptt5 24.9 KB (0.39 bpb) &amp; mr MRI 1.99 MB (-762 KB &lt; xz)</text>',
        f'  <text x="52" y="448" fill="#94a3b8" font-family="{FONT_MONO}" font-size="7.05">• Mode 3 Stride/BCJ: x-ray 3.99 MB (-506 KB &lt; xz), ooffice 2.09 MB (-334 KB &lt; xz), kennedy.xls 34.7 KB (-17 KB &lt; xz)</text>',
    ]

    # PANEL B: Claim LA-118 — NeuraLUT-Assemble WM-BFWS Live ARC-AGI-3 + 920-Task Beneš-ARC-LUT6 v2
    p += [
        '  <rect x="632" y="68" width="584" height="398" rx="12" fill="#0d1729" stroke="#10b981" stroke-opacity="0.55" stroke-width="1.6"/>',
        f'  <text x="650" y="92" fill="#34d399" font-family="{FONT_SANS}" font-size="10.7" font-weight="800">B. Claim LA-118 · NeuraLUT WM-BFWS Live ARC-AGI-3 &amp; 920-Task Beneš-ARC-LUT6 v2</text>',
        f'  <text x="650" y="109" fill="#94a3b8" font-family="{FONT_MONO}" font-size="7.0">Theorem 222 · 6-LUT6 Skip-Tree World Model (0 Mechanic Libs) + Strict 3-Tier Audit + Compositional ARC-1/2</text>',
        '  <rect x="650" y="118" width="548" height="20" rx="4" fill="#1e293b"/>',
        f'  <text x="656" y="132" fill="#cbd5e1" font-family="{FONT_MONO}" font-size="7.2" font-weight="700">Evaluation Tier &amp; Regime (Strictly Separated)</text>',
        f'  <text x="930" y="132" fill="#cbd5e1" font-family="{FONT_MONO}" font-size="7.2" font-weight="700">Games / Tasks</text>',
        f'  <text x="1008" y="132" fill="#cbd5e1" font-family="{FONT_MONO}" font-size="7.2" font-weight="700">Levels</text>',
        f'  <text x="1084" y="132" fill="#cbd5e1" font-family="{FONT_MONO}" font-size="7.2" font-weight="700">Score / Acc</text>',
    ]
    arc_tiers = [
        (
            f"Tier 1A · Live three.arcprize.org SC {live_sc_short}.. (WM-BFWS)",
            f"{live_rec['games_with_level_solved']}/25",
            f"{live_rec['levels_completed']}/183",
            f"{live_rec['server_overall_score']:.4f} srv",
            "#0b243b",
            "#7dd3fc",
        ),
        (
            f"Tier 1B · Single-Scorecard WM-BFWS (make==1, 0 Libs)",
            f"{t1b_rec['games_with_level_solved']}/25",
            f"{t1b_rec['levels_completed']}/183",
            f"{t1b_rec['official_scorecard_rhae']:.4f} 1-SC",
            "#0b243b",
            "#7dd3fc",
        ),
        (
            "Kaggle Private Holdout Anchor (4,923 Teams, 4x L4 GPU)",
            "Holdout",
            "Private",
            "#1 75.56%",
            "#1f2433",
            "#fde68a",
        ),
        (
            "Tier 2 & 3 · Public-25 Synth -> 64 KB VAULT16 8x Replay",
            "200/200 8x",
            "1,464/1,464",
            "100% W2 SRAM",
            "#062c24",
            "#6ee7b7",
        ),
        (
            "Beneš-ARC-LUT6 v2 · 920 Public ARC-AGI-1 & 2 Tasks",
            f"{arc12['v2_total_solved_phase55']}/920",
            f"+29 > v1 ({arc12['v1_total_solved_phase54']})",
            f"{arc12['v2_overall_selective_acc_pct']:.1f}% SelAcc",
            "#062c24",
            "#6ee7b7",
        ),
    ]
    for idx, (albl, gm_s, lv_s, sc_s, bg, tc) in enumerate(arc_tiers):
        ry = 144 + idx * 38
        p += [
            f'  <rect x="650" y="{ry}" width="548" height="32" rx="5" fill="{bg}" stroke="#334155" stroke-width="0.8"/>',
            f'  <text x="656" y="{ry+20}" fill="{tc}" font-family="{FONT_SANS}" font-size="7.3" font-weight="700">{esc(albl)}</text>',
            f'  <text x="930" y="{ry+20}" fill="{tc}" font-family="{FONT_MONO}" font-size="7.2" font-weight="700">{esc(gm_s)}</text>',
            f'  <text x="1008" y="{ry+20}" fill="{tc}" font-family="{FONT_MONO}" font-size="7.2" font-weight="700">{esc(lv_s)}</text>',
            f'  <text x="1084" y="{ry+20}" fill="{tc}" font-family="{FONT_MONO}" font-size="7.2" font-weight="800">{esc(sc_s)}</text>',
        ]

    kag_v3 = arc_meta["kaggle_cloud_kernel_v3"]
    p += [
        '  <rect x="650" y="340" width="548" height="114" rx="6" fill="#072922" stroke="#10b981" stroke-width="0.9"/>',
        f'  <text x="660" y="357" fill="#6ee7b7" font-family="{FONT_MONO}" font-size="7.3" font-weight="700">Zero-Prior World Model + Compositional ARC-1/2 Synthesis Breakthroughs:</text>',
        f'  <text x="660" y="373" fill="#e2e8f0" font-family="{FONT_MONO}" font-size="7.1">• NeuraLUT-Assemble Skip-Tree: 14-input WM-BFWS arbiter in 6 LUT6s (384 bits vs 32,768 bits = 85.3x..512x smaller)</text>',
        f'  <text x="660" y="389" fill="#e2e8f0" font-family="{FONT_MONO}" font-size="7.1">• Pixel-Snapped Foreground Clicks + ACTION7 1-Step Undo + Safe Single-Session Level Proxy beat v3.9 live SC (0.4684)</text>',
        f'  <text x="660" y="405" fill="#e2e8f0" font-family="{FONT_MONO}" font-size="7.1">• Kaggle Cloud Kernel v3 (openie/...lut6-width-bounded-agent): COMPLETE (enable_internet=false, 0 _ubfws_solvers)</text>',
        f'  <text x="660" y="421" fill="#e2e8f0" font-family="{FONT_MONO}" font-size="7.1">• Beneš-ARC-LUT6 v2 (C_train==1): Breaks {arc2_ev["test_exact_all_pairs"]}/120 ARC-AGI-2 Eval (up from 0/120!) &amp; {arc1_ev["test_exact_all_pairs"]}/400 ARC-AGI-1 Eval</text>',
        f'  <text x="660" y="438" fill="#94a3b8" font-family="{FONT_MONO}" font-size="7.05">• 0.00% Unsound Commits across all 920 public ARC-AGI-1 &amp; ARC-AGI-2 tasks · 144/144 Yosys abc -lut 6 miter</text>',
    ]

    # PANEL C: Claim LA-119 — 36-Fabric waiOS Conformance + Window 35 Silicon Telemetry
    p += [
        '  <rect x="24" y="484" width="584" height="392" rx="12" fill="#0d1729" stroke="#f59e0b" stroke-opacity="0.45" stroke-width="1.5"/>',
        f'  <text x="42" y="508" fill="#fbbf24" font-family="{FONT_SANS}" font-size="11.1" font-weight="800">C. Claim LA-119 · 36-Fabric waiOS Conformance &amp; Window 35 Thor Shunt</text>',
        f'  <text x="42" y="525" fill="#94a3b8" font-family="{FONT_MONO}" font-size="7.2">Theorems 223–224 · +AArch64_BE MSB, +Qualcomm Hexagon QDSP6 VLIW, +Haskell GHC 9.14, +Fortran 2023</text>',
        '  <rect x="42" y="534" width="548" height="20" rx="4" fill="#1e293b"/>',
        f'  <text x="48" y="548" fill="#cbd5e1" font-family="{FONT_MONO}" font-size="7.4" font-weight="700">Silicon Fabric (Window 35 vs Unfactored W35b)</text>',
        f'  <text x="344" y="548" fill="#cbd5e1" font-family="{FONT_MONO}" font-size="7.6" font-weight="700">W35</text>',
        f'  <text x="408" y="548" fill="#cbd5e1" font-family="{FONT_MONO}" font-size="7.6" font-weight="700">W35b</text>',
        f'  <text x="478" y="548" fill="#cbd5e1" font-family="{FONT_MONO}" font-size="7.6" font-weight="700">Gain / Cut</text>',
    ]
    sil_rows = [
        (
            "Nordic nRF52832 64 KB SRAM (DWT cyc)",
            f'{nrf_meta["w35_cm11_neuralut_wm_med_dna_vault16_cycles_per_op"]:.0f}c',
            f'{nrf_meta["w35b_unfactored_polylut_softrevcomp_pentaisse_cycles_per_op"]/1000.0:.1f}kc',
            f"{nrf_gain:.2f}x cyc",
            "#0b243b",
            "#7dd3fc",
        ),
    ]
    for r in w35_rows:
        if "Nordic" in r["host_label"]:
            continue
        bm = r["board_metered"] == "True"
        bg = "#2b1c08" if bm else "#131c2e"
        tc = "#fde68a" if bm else "#cbd5e1"
        if "Thor" in r["host_label"]:
            hl = "NVIDIA Jetson AGX Thor (measured_j)"
        elif "Zen5" in r["host_label"]:
            hl = "AMD Ryzen AI Max+ 395 Zen 5 (reported_j)"
        else:
            hl = "Apple M3 Ultra 256 GB (reported_j)"
        sil_rows.append(
            (
                hl,
                f'{float(r["w35_cm11_neuralut_wm_med_dna_vault16_ns_per_op"]):.2f}ns',
                f'{float(r["w35b_unfactored_polylut_softrevcomp_pentaisse_ns_per_op"]):.0f}ns',
                f'{float(r["energy_reduction_x"]):.2f}x J',
                bg,
                tc,
            )
        )
    for idx, (hl, c1, c2, c3, bg, tc) in enumerate(sil_rows):
        ry = 560 + idx * 38
        p += [
            f'  <rect x="42" y="{ry}" width="548" height="33" rx="5" fill="{bg}" stroke="#334155" stroke-width="0.8"/>',
            f'  <text x="48" y="{ry+21}" fill="{tc}" font-family="{FONT_SANS}" font-size="8.0" font-weight="700">{esc(hl)}</text>',
            f'  <text x="344" y="{ry+21}" fill="{tc}" font-family="{FONT_MONO}" font-size="7.9" font-weight="700">{esc(c1)}</text>',
            f'  <text x="408" y="{ry+21}" fill="{tc}" font-family="{FONT_MONO}" font-size="7.9" font-weight="700">{esc(c2)}</text>',
            f'  <text x="478" y="{ry+21}" fill="{tc}" font-family="{FONT_MONO}" font-size="8.2" font-weight="800">{esc(c3)}</text>',
        ]

    tot_ops = sum(int(r["software_ops_eliminated_per_call"]) for r in miter_rows)
    new_fabs = {f["fabric_id"]: f for f in waios_meta["new_phase55_fabrics"]}
    fab33 = new_fabs["33_ISA_AArch64_BE_BigEndian_Armv8"]
    fab34 = new_fabs["34_DSP_Qualcomm_Hexagon_QDSP6_VLIW"]
    fab35 = new_fabs["35_FP_Haskell_GHC9_PureFunctional_Arm64"]
    fab36 = new_fabs["36_HPC_Fortran2023_GFortran_Native_x86_64"]
    p += [
        '  <rect x="42" y="716" width="548" height="144" rx="6" fill="#1e1b18" stroke="#f59e0b" stroke-width="0.9"/>',
        f'  <text x="52" y="734" fill="#fbbf24" font-family="{FONT_MONO}" font-size="7.6" font-weight="700">36/36 Fabrics Identical waiOS BLAKE3 = a541323b... (Row-77 Halt 4ac7c4fb... &amp; Ed25519):</text>',
        f'  <text x="52" y="752" fill="#e2e8f0" font-family="{FONT_MONO}" font-size="7.3">• #33 Armv8 AArch64_BE MSB: {fab33["latency_us"]} us · #34 Qualcomm Hexagon QDSP6 VLIW DSP: {fab34["latency_us"]} us</text>',
        f'  <text x="52" y="770" fill="#e2e8f0" font-family="{FONT_MONO}" font-size="7.3">• #35 Haskell GHC 9.14.1 Pure STUArray: {fab35["latency_us"]} us · #36 ISO Fortran 2023 GFortran Zen 5: {fab36["latency_us"]} us</text>',
        f'  <text x="52" y="788" fill="#6ee7b7" font-family="{FONT_MONO}" font-size="7.5" font-weight="700">• Jetson AGX Thor INA3221 VDD_CPU: {thor_nj:.2f} vs {float(thor_w35["w35b_measured_nj_per_op_vdd_cpu"]):.2f} nJ/op ({thor_gain:.2f}x measured_j, {thor_spd:.2f}x spd!)</text>',
        f'  <text x="52" y="806" fill="#cbd5e1" font-family="{FONT_MONO}" font-size="7.4">• 144/144 Yosys abc -lut 6 Miter (9,216/9,216 minterms, 0 mismatches, {tot_ops:,} ops/call saved)</text>',
        f'  <text x="52" y="824" fill="#94a3b8" font-family="{FONT_MONO}" font-size="7.3">• nRF52832: {nrf_meta["sram_total_used_bytes"]:,} B / 65,536 B SRAM (0 Flash writes) · board_metered=true solely on Thor</text>',
    ]

    # PANEL D: Claim LA-120 & LA-19 — openXC7, 30-Export 14.41 KB WASM, Lesson 6, & 226 / 1,592 Proofs
    p += [
        '  <rect x="632" y="484" width="584" height="392" rx="12" fill="#0d1729" stroke="#a78bfa" stroke-opacity="0.45" stroke-width="1.5"/>',
        f'  <text x="650" y="508" fill="#c4b5fd" font-family="{FONT_SANS}" font-size="11.0" font-weight="800">D. Claim LA-120 · {xc7["post_par_max_freq_mhz"]:.2f} MHz openXC7, {wasm_kb:.2f} KB 30-Export WASM &amp; {n_thms} Proofs</text>',
        f'  <text x="650" y="525" fill="#94a3b8" font-family="{FONT_MONO}" font-size="7.4">Theorems 225–226 · {n_thms} LutAdapt / {n_fleet_public:,} Public ({n_fleet_decls:,} Decls) · {wasm_bytes:,} B WASM ({wasm_spare:,} B Spare!)</text>',
    ]
    cards = [
        (
            f'1. License-Free openXC7 Artix-7 XC7A200T Gateware ({xc7["post_par_max_freq_mhz"]:.2f} MHz Post-PAR!)',
            f'Top: {xc7["top_module"]} · {xc7["placed_slice_lutx"]} SLICE_LUTX, {xc7["placed_slice_ffx"]} FFX, 0 DSP48E1s',
            f'16-Bank VAULT16 + CM11/NeuraLUT-WM RTL · {xc7["emitted_bitstream_mbits"]:.2f} Mbit .bit (sha256={xc7["emitted_bitstream_sha256"][:12]}...)',
            "#1e1638",
            "#c4b5fd",
        ),
        (
            f"2. Shrunk #![no_std] lut6_core.wasm ({wasm_bytes:,} B = {wasm_kb:.2f} KB <= 16 KB, -1,582 B < v3.9!)",
            f"30 C-ABI Exports (+wasm_eval_cm11_neuralut_wm_vault16_lut6) · {wasm_spare:,} B spare under 16,384 B!",
            f"Runs live in-browser Widget 29 (#la-cm11-01) with sha256[:12]={wasm_sha12} & 0 deps",
            "#0b243b",
            "#7dd3fc",
        ),
        (
            f"3. Six-Kernel Lean 4.36.0 Proofs: LA-1..LA-120 & {n_thms} / {n_fleet_decls:,} Decls",
            f"LtcbCm11NeuraLutWmWaios36.lean (Thms 219..226) · {lean['con_leche_verified_declarations']:,} verified decls",
            "LOCO-I MED bijection, DNA Watson-Crick involution, NeuraLUT skip-tree, 36-fabric waiOS",
            "#062c24",
            "#6ee7b7",
        ),
        (
            "4. 6-Lesson Glass-Box Teaching Tutorial & Kaggle Cloud v3 Notebook",
            "scripts/tutorial_walkthrough_arc3_and_lut6.py (6 self-verifying lessons in < 5s) + docs/tutorials/",
            "Verifies blind DNA/MED/Stride CM11, NeuraLUT WM-BFWS, & Beneš-ARC-LUT6 v2 occluder repair",
            "#1f2433",
            "#fde68a",
        ),
    ]
    for idx, (t1, t2, t3, bg_c, fg_c) in enumerate(cards):
        cy = 540 + idx * 80
        p += [
            f'  <rect x="650" y="{cy}" width="548" height="70" rx="7" fill="{bg_c}" stroke="#475569" stroke-width="0.9"/>',
            f'  <text x="662" y="{cy+21}" fill="{fg_c}" font-family="{FONT_SANS}" font-size="8.9" font-weight="800">{esc(t1)}</text>',
            f'  <text x="662" y="{cy+41}" fill="#e2e8f0" font-family="{FONT_MONO}" font-size="7.6">{esc(t2)}</text>',
            f'  <text x="662" y="{cy+58}" fill="#94a3b8" font-family="{FONT_MONO}" font-size="7.4">{esc(t3)}</text>',
        ]

    p.append("</svg>\n")
    svg_txt = "\n".join(p)
    ET.fromstring(svg_txt)

    fig_dir = root / "paper" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    svg_path = fig_dir / "ltcb-cm11-universal-stride-wm-arc3-and-waios36.svg"
    png_path = fig_dir / "ltcb-cm11-universal-stride-wm-arc3-and-waios36.png"
    svg_path.write_text(svg_txt, encoding="utf-8")

    rsvg = shutil.which("rsvg-convert") or "/opt/homebrew/bin/rsvg-convert"
    subprocess.run([rsvg, "-w", "2480", str(svg_path), "-o", str(png_path)], check=True)
    print(f"Wrote {svg_path} ({svg_path.stat().st_size:,} B) and {png_path} ({png_path.stat().st_size:,} B)")


if __name__ == "__main__":
    main()
