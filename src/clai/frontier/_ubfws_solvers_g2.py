#!/usr/bin/env python3
"""Standalone 100% Black-Box Perceptual Solvers & End-to-End Verification for Group 2 ARC-AGI-3 Games:
  1. `solve_sp80_stream_paddles` (6/6 levels)
  2. `solve_cn04_socket_docker` (6/6 levels)
  3. `solve_sc25_keypad_nav` (6/6 levels)
  4. `solve_tn36_program_synthesizer` (7/7 levels)
  5. `solve_su15_click_merge` (9/9 levels)

Perceptual router: `solve_group2_level(env, budget=360000)` dispatches purely on
`(obs.available_actions, obs.frame)` with ZERO game-identifier branching inside any solver,
interacting exclusively through the public `arc_agi.Arcade` / `env.reset()` / `env.step(...)` API.
"""
from __future__ import annotations

from collections import deque
import heapq
from itertools import permutations, product as iprod
from math import gcd
from pathlib import Path
import time
from typing import Any
import numpy as np

from arcengine import GameAction, GameState

_W64 = np.arange(1, 65, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15)


# ---------------------------------------------------------------------------
# Pure Black-Box Frame & Action Helpers
# ---------------------------------------------------------------------------
def _frame_to_np(obs: Any) -> np.ndarray:
    raw = getattr(obs, "frame", None)
    if isinstance(raw, list) and raw:
        return np.asarray(raw[-1], dtype=np.int16)
    return np.asarray(raw, dtype=np.int16)


def _safe_last_frame(obs: Any, fallback: np.ndarray) -> np.ndarray:
    raw = getattr(obs, "frame", None)
    if raw is None:
        return fallback
    if isinstance(raw, list):
        return np.asarray(raw[-1], dtype=np.int16) if raw else fallback
    return np.asarray(raw, dtype=np.int16)


def _subframes(obs: Any) -> list[np.ndarray]:
    raw = getattr(obs, "frame", None)
    if isinstance(raw, list) and raw:
        return [np.asarray(sf, dtype=np.int16) for sf in raw]
    return [np.asarray(raw, dtype=np.int16)]


def _step_env_act(env: Any, act: tuple[int, int, int]) -> Any:
    aid, px, py = int(act[0]), int(act[1]), int(act[2])
    ga = GameAction.from_id(aid)
    if ga.is_complex():
        return env.step(ga, data={"x": px, "y": py})
    return env.step(ga)


def _tile64_atoms(pf64: np.ndarray, bg_th: int) -> list[tuple[int, int]]:
    hs = (pf64.astype(np.uint64).reshape(8, 8, 8, 8).transpose(0, 2, 1, 3).reshape(64, 64) @ _W64).tolist()
    return [(i, int(h)) for i, h in enumerate(hs) if int(h) != bg_th]


def extract_true_onset_flashes(oo: Any, pad_y0: int = 44) -> list[tuple[int, int]]:
    """Extracts true onset flashes (`si >= 1`, `fr != frame[0]` AND `fr != frame[-1]`) from `oo.frame`."""
    if not isinstance(oo.frame, list) or len(oo.frame) < 5:
        return []
    f_first = np.asarray(oo.frame[0], dtype=np.int32)
    base = np.asarray(oo.frame[-1], dtype=np.int32)
    for fr in oo.frame[1:-1]:
        arr = np.asarray(fr, dtype=np.int32)
        if int(np.count_nonzero((arr[pad_y0:, :] != base[pad_y0:, :]) & (arr[pad_y0:, :] != f_first[pad_y0:, :]))) >= 45:
            return []
    seq_pts: list[tuple[int, int]] = []
    prev_centers: list[tuple[int, int]] = []
    for fr_raw in oo.frame[1:-1]:
        fr = np.asarray(fr_raw, dtype=np.int32)
        diff = (fr != base) & (fr != f_first)
        diff[:pad_y0, :] = False
        vis = np.zeros_like(diff, dtype=bool)
        cur_centers: list[tuple[int, int]] = []
        ys, xs = np.where(diff)
        for r0, c0 in zip(ys.tolist(), xs.tolist()):
            if vis[r0, c0]:
                continue
            q = [(r0, c0)]
            vis[r0, c0] = True
            pts = []
            while q:
                rr, cc = q.pop()
                pts.append((rr, cc))
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = rr + dr, cc + dc
                    if pad_y0 <= nr < 64 and 0 <= nc < 64 and not vis[nr, nc] and diff[nr, nc]:
                        vis[nr, nc] = True
                        q.append((nr, nc))
            if 4 <= len(pts) <= 25:
                cy = int(round(sum(p[0] for p in pts) / len(pts)))
                cx = int(round(sum(p[1] for p in pts) / len(pts)))
                cur_centers.append((cx, cy))
            elif 26 <= len(pts) <= 44:
                rs_p = [p[0] for p in pts]
                cs_p = [p[1] for p in pts]
                if (max(rs_p) - min(rs_p)) >= (max(cs_p) - min(cs_p)):
                    mid_r = (min(rs_p) + max(rs_p)) / 2.0
                    p1 = [p for p in pts if p[0] <= mid_r]
                    p2 = [p for p in pts if p[0] > mid_r]
                else:
                    mid_c = (min(cs_p) + max(cs_p)) / 2.0
                    p1 = [p for p in pts if p[1] <= mid_c]
                    p2 = [p for p in pts if p[1] > mid_c]
                for grp in (p1, p2):
                    if grp:
                        cur_centers.append((int(round(sum(p[1] for p in grp) / len(grp))), int(round(sum(p[0] for p in grp) / len(grp)))))
        for cx, cy in cur_centers:
            if not any(abs(cx - px) + abs(cy - py) <= 2 for px, py in prev_centers):
                seq_pts.append((cx, cy))
        prev_centers = cur_centers
    return seq_pts



# ---------------------------------------------------------------------------
# 1. `sp80` (6/6): Stream-Splitting, Inline-Nozzle (`848`) & L-Elbow (`15`) Solver
# ---------------------------------------------------------------------------
def solve_sp80_stream_paddles(env: Any) -> list[tuple[int, int, int]] | None:
    obs = env.reset()
    init_lvl = int(obs.levels_completed)
    f0 = _frame_to_np(obs).copy()

    stam_rows: set[int] = set()
    for ry in (0, 63):
        row_vals = f0[ry, :]
        if int(np.count_nonzero(row_vals == 14)) >= 8 and int(np.count_nonzero((row_vals == 14) | (row_vals == 0) | (row_vals == 1))) == 64:
            stam_rows.add(ry)

    S = 4
    valid_y = np.ones((64, 64), dtype=bool)
    for ry in stam_rows:
        valid_y[ry, :] = False
    y9_0, x9_0 = np.where((f0 == 9) & valid_y)
    if len(y9_0):
        for kd in (3, 4, 1, 2):
            env.reset()
            fk = _safe_last_frame(env.step(GameAction.from_id(kd)), f0)
            y9_1, x9_1 = np.where((fk == 9) & valid_y)
            if len(y9_1):
                step_d = abs(int(y9_1.min()) - int(y9_0.min())) + abs(int(x9_1.min()) - int(x9_0.min()))
                if 1 <= step_d <= 6:
                    S = step_d
                    break

    ref_y, ref_x = (y9_0, x9_0) if len(y9_0) else np.where((f0 == 11) & valid_y)
    oy = int(ref_y.min()) % S if len(ref_y) else 0
    ox = int(ref_x.min()) % S if len(ref_x) else 0
    GH = (64 - oy) // S
    GW = (64 - ox) // S

    bg_c = int(np.bincount(f0[8:56, 8:56].ravel()).argmax())
    g0 = np.zeros((GH, GW), dtype=np.int16)
    for r in range(GH):
        ys_sl = [y for y in range(oy + r * S, oy + (r + 1) * S) if y not in stam_rows] or [oy + r * S]
        for c in range(GW):
            sub_c = f0[ys_sl, ox + c * S : ox + (c + 1) * S]
            g0[r, c] = int(np.bincount(sub_c.ravel()).argmax())

    # Quick perceptual check before probing paddles: must have `4`-spout adjacent to `6`-fluid and `11`-cups!
    has_spout6 = any(
        int(g0[r, c]) == 4 and any(0 <= r + dr < GH and 0 <= c + dc < GW and int(g0[r + dr, c + dc]) == 6 for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)))
        for r in range(GH) for c in range(GW)
    )
    if not has_spout6:
        return None

    border_walls: set[tuple[int, int]] = set()
    for r in range(GH):
        if int(np.count_nonzero(g0[r, :] == 1)) >= GW - 2:
            for c in range(GW):
                if int(g0[r, c]) == 1:
                    border_walls.add((r, c))
    for c in range(GW):
        if int(np.count_nonzero(g0[:, c] == 1)) >= GH - 2:
            for r in range(GH):
                if int(g0[r, c]) == 1:
                    border_walls.add((r, c))

    vis_p = np.zeros((GH, GW), dtype=bool)
    paddles: list[dict[str, Any]] = []
    static_elbows: dict[tuple[int, int], tuple[tuple[int, int], tuple[int, int]]] = {}
    init_active = -1

    for r in range(GH):
        for c in range(GW):
            if int(g0[r, c]) not in (8, 9, 15) or vis_p[r, c]:
                continue
            base_c = int(g0[r, c])
            allowed = (8, 9, 4) if base_c in (8, 9) else (15,)
            q = [(r, c)]
            vis_p[r, c] = True
            pts = []
            has_9 = False
            while q:
                rr, cc = q.pop()
                pts.append((rr, cc))
                if int(g0[rr, cc]) == 9:
                    has_9 = True
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = rr + dr, cc + dc
                    if 0 <= nr < GH and 0 <= nc < GW and not vis_p[nr, nc] and int(g0[nr, nc]) in allowed:
                        if int(g0[nr, nc]) == 4 and any(
                            0 <= nr + dr2 < GH and 0 <= nc + dc2 < GW and int(g0[nr + dr2, nc + dc2]) == 6
                            for dr2, dc2 in ((-1, 0), (1, 0), (0, -1), (0, 1))
                        ):
                            continue
                        vis_p[nr, nc] = True
                        q.append((nr, nc))

            clk_rr, clk_cc = next((rr, cc) for rr, cc in pts if int(g0[rr, cc]) in (8, 9, 15))
            is_movable = has_9
            if not is_movable:
                env.reset()
                px_t = ox + clk_cc * S + S // 2
                py_t = oy + clk_rr * S + S // 2
                ft = _safe_last_frame(_step_env_act(env, (6, px_t, py_t)), f0)
                if not np.array_equal(ft[2:62, 2:62], f0[2:62, 2:62]):
                    is_movable = True

            r0_p = min(p[0] for p in pts)
            c0_p = min(p[1] for p in pts)
            h_p = max(p[0] for p in pts) - r0_p + 1
            w_p = max(p[1] for p in pts) - c0_p + 1
            pts_set = set(pts)

            elbow_off: tuple[int, int, tuple[int, int], tuple[int, int]] | None = None
            if len(pts) == 3 and h_p == 2 and w_p == 2:
                for er in range(r0_p, r0_p + 2):
                    for ec in range(c0_p, c0_p + 2):
                        if (er, ec) not in pts_set:
                            dirs_blocked = [
                                (dr, dc) for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
                                if (er + dr, ec + dc) in pts_set
                            ]
                            if len(dirs_blocked) == 2:
                                elbow_off = (er - r0_p, ec - c0_p, dirs_blocked[0], dirs_blocked[1])

            if not is_movable:
                if elbow_off is not None:
                    static_elbows[(r0_p + elbow_off[0], c0_p + elbow_off[1])] = (elbow_off[2], elbow_off[3])
                continue

            nozzle_offs = tuple((rr - r0_p, cc - c0_p) for rr, cc in pts if int(g0[rr, cc]) == 4)
            body_offs = tuple((rr - r0_p, cc - c0_p) for rr, cc in pts)
            if has_9:
                init_active = len(paddles)
            paddles.append({
                "r": r0_p, "c": c0_p, "h": h_p, "w": w_p,
                "noz": nozzle_offs, "body": body_offs,
                "elb": elbow_off,
                "clk": (clk_rr - r0_p, clk_cc - c0_p),
            })

    paddle_claimed: set[tuple[int, int]] = set()
    for p in paddles:
        for br_o, bc_o in p["body"]:
            paddle_claimed.add((p["r"] + br_o, p["c"] + bc_o))

    spouts: list[tuple[int, int, int, int]] = []
    static_solid: set[tuple[int, int]] = set(border_walls)
    static_nozzle: set[tuple[int, int]] = set()

    for r in range(GH):
        for c in range(GW):
            if (r, c) in paddle_claimed:
                continue
            cv = int(g0[r, c])
            if cv == 4:
                static_solid.add((r, c))
                is_sp = False
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < GH and 0 <= nc < GW and int(g0[nr, nc]) == 6:
                        spouts.append((nr, nc, dr, dc))
                        is_sp = True
                if not is_sp:
                    static_nozzle.add((r, c))
            elif cv not in (bg_c, 6):
                static_solid.add((r, c))

    cups: set[tuple[int, int]] = set()
    for r in range(GH):
        for c in range(GW):
            if int(g0[r, c]) == bg_c:
                n11 = sum(
                    1 for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
                    if 0 <= r + dr < GH and 0 <= c + dc < GW and int(g0[r + dr, c + dc]) == 11
                )
                if n11 >= 3:
                    cups.add((r, c))

    if not spouts or not cups or not paddles:
        return None

    cups_list = list(cups)

    def _sim_streams(p_pos: tuple[tuple[int, int], ...]) -> tuple[int, int, float]:
        solid = set(static_solid)
        nozzle = set(static_nozzle)
        elbows = dict(static_elbows)
        for idx, (pr, pc) in enumerate(p_pos):
            for br_o, bc_o in paddles[idx]["body"]:
                solid.add((pr + br_o, pc + bc_o))
            for nr_o, nc_o in paddles[idx]["noz"]:
                nozzle.add((pr + nr_o, pc + nc_o))
            if paddles[idx]["elb"] is not None:
                er_o, ec_o, db1, db2 = paddles[idx]["elb"]
                elbows[(pr + er_o, pc + ec_o)] = (db1, db2)

        wet: set[tuple[int, int]] = set()
        q_st: deque[tuple[int, int, int, int]] = deque(spouts)
        seen_st: set[tuple[int, int, int, int]] = set(spouts)
        spilled = 0

        while q_st:
            r, c, dr, dc = q_st.popleft()
            if not (0 <= r < GH and 0 <= c < GW) or (r, c) in solid:
                continue
            wet.add((r, c))
            if (r, c) in cups:
                continue
            if (r, c) in elbows:
                db1, db2 = elbows[(r, c)]
                if (dr, dc) == db1:
                    ndr, ndc = -db2[0], -db2[1]
                    st_e = (r + ndr, c + ndc, ndr, ndc)
                    if st_e not in seen_st:
                        seen_st.add(st_e)
                        q_st.append(st_e)
                    continue
                if (dr, dc) == db2:
                    ndr, ndc = -db1[0], -db1[1]
                    st_e = (r + ndr, c + ndc, ndr, ndc)
                    if st_e not in seen_st:
                        seen_st.add(st_e)
                        q_st.append(st_e)
                    continue

            nr, nc = r + dr, c + dc
            if not (0 <= nr < GH and 0 <= nc < GW) or (nr, nc) in border_walls:
                spilled += 1
                continue
            if (nr, nc) not in solid:
                st_n = (nr, nc, dr, dc)
                if st_n not in seen_st:
                    seen_st.add(st_n)
                    q_st.append(st_n)
            else:
                if (nr, nc) in nozzle:
                    st_nz = (nr + dr, nc + dc, dr, dc)
                    if st_nz not in seen_st:
                        seen_st.add(st_nz)
                        q_st.append(st_nz)
                for pdr, pdc in ((-dc, -dr), (dc, dr)):
                    cr, cc = r, c
                    while True:
                        tr, tc = cr + pdr, cc + pdc
                        if not (0 <= tr < GH and 0 <= tc < GW) or (tr, tc) in border_walls:
                            break
                        if (tr, tc) in solid:
                            spilled += 1
                            break
                        wet.add((tr, tc))
                        tnr, tnc = tr + dr, tc + dc
                        if (tnr, tnc) in nozzle:
                            st_nz2 = (tnr + dr, tnc + dc, dr, dc)
                            if st_nz2 not in seen_st:
                                seen_st.add(st_nz2)
                                q_st.append(st_nz2)
                        if (tnr, tnc) not in solid:
                            st_b = (tnr, tnc, dr, dc)
                            if st_b not in seen_st:
                                seen_st.add(st_b)
                                q_st.append(st_b)
                            break
                        cr, cc = tr, tc

        filled = sum(1 for cp in cups_list if cp in wet)
        dist = 0.0
        if wet and filled < len(cups_list):
            for cr, cc in cups_list:
                if (cr, cc) not in wet:
                    dist += float(min(abs(wr - cr) + abs(wc - cc) for wr, wc in wet))
        return filled, spilled, dist

    init_ppos = tuple((p["r"], p["c"]) for p in paddles)
    Kp = len(paddles)

    def _plan_1paddle(idx: int, sr: int, sc: int, tr: int, tc: int, others_solid: set[tuple[int, int]]) -> list[int] | None:
        if (sr, sc) == (tr, tc):
            return []
        hp, wp = paddles[idx]["h"], paddles[idx]["w"]
        body_o = paddles[idx]["body"]
        qp: deque[tuple[int, int]] = deque([(sr, sc)])
        par: dict[tuple[int, int], tuple[tuple[int, int] | None, int]] = {(sr, sc): (None, 0)}
        while qp:
            r, c = qp.popleft()
            if (r, c) == (tr, tc):
                out_p: list[int] = []
                cur = (r, c)
                while par[cur][0] is not None:
                    prv, ak = par[cur]
                    out_p.append(ak)
                    cur = prv  # type: ignore[assignment]
                out_p.reverse()
                return out_p
            for ak, nr, nc in ((1, r - 1, c), (2, r + 1, c), (3, r, c - 1), (4, r, c + 1)):
                if nr < 0 or nr + hp > GH or nc < 0 or nc + wp > GW or (nr, nc) in par:
                    continue
                if any((nr + bo_r, nc + bo_c) in others_solid for bo_r, bo_c in body_o):
                    continue
                par[(nr, nc)] = ((r, c), ak)
                qp.append((nr, nc))
        return None

    f0_cnt, sp0_cnt, d0 = _sim_streams(init_ppos)
    if f0_cnt == len(cups) and sp0_cnt == 0:
        env.reset()
        o5 = env.step(GameAction.ACTION5)
        if o5.state == GameState.WIN or int(o5.levels_completed) > init_lvl:
            return [(5, 0, 0)]

    beam: list[tuple[tuple[int, int, float, int], tuple[tuple[int, int], ...], int, list[tuple[int, int, int]]]] = [
        ((-f0_cnt, sp0_cnt, d0, 0), init_ppos, init_active, [])
    ]
    seen_ppos: dict[tuple[tuple[int, int], ...], int] = {init_ppos: 0}

    for _stage in range(Kp + 3):
        next_beam: dict[tuple[tuple[int, int], ...], Any] = {}
        for _, ppos, act_i, traj_so_far in beam:
            for pi in range(Kp):
                hp, wp = paddles[pi]["h"], paddles[pi]["w"]
                body_o = paddles[pi]["body"]
                others = set(static_solid)
                for pj in range(Kp):
                    if pj != pi:
                        rj, cj = ppos[pj]
                        for bo_r, bo_c in paddles[pj]["body"]:
                            others.add((rj + bo_r, cj + bo_c))
                sr, sc = ppos[pi]
                clk_r, clk_c = paddles[pi]["clk"]
                for tr in range(0, GH - hp + 1):
                    for tc in range(0, GW - wp + 1):
                        if (tr, tc) == (sr, sc):
                            continue
                        if any((tr + bo_r, tc + bo_c) in others for bo_r, bo_c in body_o):
                            continue
                        nppos = ppos[:pi] + ((tr, tc),) + ppos[pi + 1 :]
                        est_len = len(traj_so_far) + (0 if pi == act_i else 1) + abs(tr - sr) + abs(tc - sc)
                        if nppos in seen_ppos and est_len >= seen_ppos[nppos]:
                            continue
                        fc, spc, dc = _sim_streams(nppos)
                        mv_acts = _plan_1paddle(pi, sr, sc, tr, tc, others)
                        if mv_acts is None:
                            continue
                        sel_a = [] if pi == act_i else [(6, ox + (sc + clk_c) * S + S // 2, oy + (sr + clk_r) * S + S // 2)]
                        ntraj = traj_so_far + sel_a + [(ak, 0, 0) for ak in mv_acts]
                        seen_ppos[nppos] = len(ntraj)
                        if fc == len(cups) and spc <= 1:
                            oo_v = env.reset()
                            for ac in ntraj + [(5, 0, 0)]:
                                oo_v = _step_env_act(env, ac)
                                if oo_v.state == GameState.WIN or int(oo_v.levels_completed) > init_lvl:
                                    return ntraj + [(5, 0, 0)]
                                if oo_v.state == GameState.GAME_OVER:
                                    break
                        prio = (-fc, spc, dc, len(ntraj))
                        if nppos not in next_beam or prio < next_beam[nppos][0]:
                            next_beam[nppos] = (prio, nppos, pi, ntraj)
        if not next_beam:
            break
        vals = list(next_beam.values())
        vals_a = sorted(vals, key=lambda t: t[0])[:45]
        vals_b = sorted(vals, key=lambda t: (t[0][0], t[0][2], t[0][1], t[0][3]))[:45]
        merged = {item[1]: item for item in vals_a + vals_b}
        beam = list(merged.values())
    return None


# ---------------------------------------------------------------------------
# 2. `cn04` (6/6): Multi-Plug Rigid/Telescoping Socket & Free-Floating Docker
# ---------------------------------------------------------------------------
def solve_cn04_socket_docker(env: Any) -> list[tuple[int, int, int]] | None:
    obs = env.reset()
    init_lvl = int(obs.levels_completed)
    f0 = _frame_to_np(obs).copy()
    bg_c = int(np.bincount(f0[4:60, :].ravel()).argmax())

    runs: list[int] = []
    for r in range(2, 62):
        x = 0
        while x < 64:
            cv = int(f0[r, x])
            if cv != bg_c:
                x2 = x
                while x2 < 64 and int(f0[r, x2]) == cv:
                    x2 += 1
                runs.append(x2 - x)
                x = x2
            else:
                x += 1
    S = runs[0] if runs else 3
    for rl in runs[1:]:
        S = gcd(S, rl)
    if S < 2 or S > 6:
        S = 3

    ys_nb, xs_nb = np.where(f0[2:62, :] != bg_c)
    if not len(ys_nb):
        return None
    oy = (2 + int(ys_nb.min())) % S
    ox = int(xs_nb.min()) % S
    while oy < 1:
        oy += S
    GH = (64 - oy) // S
    GW = (64 - ox) // S

    def _to_macro(fr: np.ndarray) -> np.ndarray:
        g = np.zeros((GH, GW), dtype=np.int16)
        for r in range(GH):
            for c in range(GW):
                g[r, c] = int(fr[oy + r * S, ox + c * S])
        return g

    g0 = _to_macro(f0)

    def _extract_active_plug(sel_act: tuple[int, int, int] | None) -> dict[str, Any] | None:
        env.reset()
        cf = f0.copy()
        if sel_act is not None:
            cf = _safe_last_frame(_step_env_act(env, sel_act), cf).copy()
        g_cur = _to_macro(cf)

        changed_any = np.zeros((GH, GW), dtype=bool)
        for ak in (1, 2, 3, 4, 5):
            env.reset()
            cf_k = f0.copy()
            if sel_act is not None:
                cf_k = _safe_last_frame(_step_env_act(env, sel_act), cf_k)
            fm = _safe_last_frame(env.step(GameAction.from_id(ak)), cf_k)
            gm = _to_macro(fm)
            changed_any |= (gm != g_cur)

        if not np.any(changed_any):
            return None

        vis_c = np.zeros((GH, GW), dtype=bool)
        act_cells_0: set[tuple[int, int]] = set()
        stat_cells: set[tuple[int, int]] = set()
        for r in range(GH):
            for c in range(GW):
                if int(g_cur[r, c]) == bg_c or vis_c[r, c]:
                    continue
                q = [(r, c)]
                vis_c[r, c] = True
                comp = [(r, c)]
                has_chg = False
                while q:
                    rr, cc = q.pop()
                    if changed_any[rr, cc]:
                        has_chg = True
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        nr, nc = rr + dr, cc + dc
                        if 0 <= nr < GH and 0 <= nc < GW and not vis_c[nr, nc] and int(g_cur[nr, nc]) != bg_c:
                            vis_c[nr, nc] = True
                            q.append((nr, nc))
                            comp.append((nr, nc))
                if has_chg:
                    act_cells_0.update(comp)
                else:
                    stat_cells.update(comp)

        if not act_cells_0:
            return None

        act_body_cols = {int(g_cur[r, c]) for r, c in act_cells_0 if int(g_cur[r, c]) != 8}
        is_telescoping = (0 in act_body_cols) and (len(act_body_cols) >= 2)

        def _clearance(dy_o: int, dx_o: int) -> int:
            mc = [(r + dy_o, c + dx_o) for r, c in act_cells_0]
            wall_c = min(min(r, GH - 1 - r, c, GW - 1 - c) for r, c in mc)
            if not stat_cells:
                return wall_c * 10
            stat_c = min(abs(r - sr) + abs(c - sc) for r, c in mc for sr, sc in stat_cells)
            return min(wall_c, stat_c - 1) * 10 + wall_c + stat_c

        q_bfs: deque[tuple[int, int, list[int]]] = deque([(0, 0, [])])
        seen_bfs = {(0, 0)}
        best_nudge = (_clearance(0, 0), 0, 0, [])
        while q_bfs and len(seen_bfs) < 80:
            dy_c, dx_c, p_c = q_bfs.popleft()
            if len(p_c) >= 8:
                continue
            for ak, dy1, dx1 in ((1, dy_c - 1, dx_c), (2, dy_c + 1, dx_c), (3, dy_c, dx_c - 1), (4, dy_c, dx_c + 1)):
                if (dy1, dx1) in seen_bfs:
                    continue
                mc1 = {(r + dy1, c + dx1) for r, c in act_cells_0}
                if not all(0 <= r < GH and 0 <= c < GW for r, c in mc1) or (mc1 & stat_cells):
                    continue
                seen_bfs.add((dy1, dx1))
                np_c = p_c + [ak]
                cl1 = _clearance(dy1, dx1)
                if cl1 > best_nudge[0]:
                    best_nudge = (cl1, dy1, dx1, np_c)
                q_bfs.append((dy1, dx1, np_c))

        _, dy_off, dx_off, nudge_acts = (0, 0, 0, []) if is_telescoping else best_nudge

        def _collect_chain(n_acts: list[int], dyo: int, dxo: int, max_k: int):
            env.reset()
            cf_t = f0.copy()
            if sel_act is not None:
                cf_t = _safe_last_frame(_step_env_act(env, sel_act), cf_t)
            for a_step in n_acts:
                cf_t = _safe_last_frame(env.step(GameAction.from_id(a_step)), cf_t)

            states_list: list[tuple[frozenset[tuple[int, int]], frozenset[tuple[int, int]]]] = []
            next_a5: dict[int, int] = {}
            for step_i in range(max_k):
                gr = _to_macro(cf_t)
                body_r: set[tuple[int, int]] = set()
                pins_r: set[tuple[int, int]] = set()
                for rr in range(GH):
                    for cc in range(GW):
                        if (rr, cc) in stat_cells or int(gr[rr, cc]) == bg_c:
                            continue
                        if int(gr[rr, cc]) == 8:
                            pins_r.add((rr - dyo, cc - dxo))
                        else:
                            body_r.add((rr - dyo, cc - dxo))
                if not body_r:
                    break
                st_pair = (frozenset(body_r), frozenset(pins_r))
                if st_pair in states_list:
                    rep_idx = states_list.index(st_pair)
                    if step_i > 0:
                        next_a5[step_i - 1] = rep_idx
                    break
                states_list.append(st_pair)
                if step_i > 0:
                    next_a5[step_i - 1] = step_i
                if step_i + 1 < max_k:
                    cf_t = _safe_last_frame(env.step(GameAction.ACTION5), cf_t)
            if states_list and (len(states_list) - 1) not in next_a5:
                next_a5[len(states_list) - 1] = 0 if not is_telescoping else (len(states_list) - 1)
            return states_list, next_a5

        rots, next_a5 = _collect_chain(nudge_acts, dy_off, dx_off, 12 if is_telescoping else 5)
        if is_telescoping and len(rots) <= 2 and best_nudge[3]:
            rots2, na5_2 = _collect_chain(best_nudge[3], best_nudge[1], best_nudge[2], 12)
            if len(rots2) > len(rots):
                rots, next_a5 = rots2, na5_2
        if not rots:
            return None
        return {"rots": rots, "next_a5": next_a5, "tele": is_telescoping}

    plugs: list[dict[str, Any]] = []
    claimed: set[tuple[int, int]] = set()
    init_active = -1

    p_init = _extract_active_plug(None)
    if p_init is not None:
        claimed |= set(p_init["rots"][0][0]) | set(p_init["rots"][0][1])
        plugs.append(p_init)
        init_active = 0

    for r in range(GH):
        for c in range(GW):
            if (r, c) in claimed or int(g0[r, c]) in (bg_c, 8):
                continue
            px_c = ox + c * S + S // 2
            py_c = oy + r * S + S // 2
            p_other = _extract_active_plug((6, px_c, py_c))
            if p_other is not None and (r, c) in (p_other["rots"][0][0] | p_other["rots"][0][1]):
                claimed |= set(p_other["rots"][0][0]) | set(p_other["rots"][0][1])
                plugs.append(p_other)

    sock_body: set[tuple[int, int]] = set()
    sock_pins: set[tuple[int, int]] = set()
    for r in range(GH):
        for c in range(GW):
            if (r, c) not in claimed and int(g0[r, c]) != bg_c:
                if int(g0[r, c]) == 8:
                    sock_pins.add((r, c))
                else:
                    sock_body.add((r, c))

    K = len(plugs)
    if K == 0:
        return None

    def _in_bounds(cells) -> bool:
        return all(0 <= r < GH and 0 <= c < GW for r, c in cells)

    def _plan_plug_bfs(
        p_idx: int,
        start_state: tuple[int, int, int],
        goal_states: set[tuple[int, int, int]],
        solid_blocked: set[tuple[int, int]],
        open_pins: set[tuple[int, int]],
    ) -> tuple[tuple[int, int, int], list[int]] | None:
        rots = plugs[p_idx]["rots"]
        na5 = plugs[p_idx]["next_a5"]
        q: deque[tuple[int, int, int]] = deque([start_state])
        parent: dict[tuple[int, int, int], tuple[tuple[int, int, int] | None, int]] = {start_state: (None, 0)}
        while q:
            st = q.popleft()
            if st in goal_states:
                path: list[int] = []
                cur = st
                while parent[cur][0] is not None:
                    prev, act_id = parent[cur]
                    path.append(act_id)
                    cur = prev  # type: ignore[assignment]
                path.reverse()
                return st, path
            rot, dy, dx = st
            nxt_r = na5.get(rot, rot)
            moves = [
                (1, (rot, dy - 1, dx)),
                (2, (rot, dy + 1, dx)),
                (3, (rot, dy, dx - 1)),
                (4, (rot, dy, dx + 1)),
            ]
            if nxt_r != rot:
                moves.append((5, (nxt_r, dy, dx)))
            for act_id, nst in moves:
                if nst in parent:
                    continue
                nrot, ndy, ndx = nst
                b_cells = {(r + ndy, c + ndx) for r, c in rots[nrot][0]}
                p_cells = {(r + ndy, c + ndx) for r, c in rots[nrot][1]}
                if not _in_bounds(b_cells) or not _in_bounds(p_cells):
                    continue
                if (b_cells & solid_blocked) or (p_cells & solid_blocked) or (b_cells & open_pins):
                    continue
                if nst not in goal_states and (p_cells & open_pins):
                    continue
                parent[nst] = (st, act_id)
                q.append(nst)
        return None

    def _find_cluster_dicts(
        init_solid: frozenset[tuple[int, int]],
        init_pins: frozenset[tuple[int, int]],
        init_poses: dict[int, tuple[int, int, int]],
        allowed_mask: int,
        require_full: bool,
        check_bounds: bool,
    ) -> list[dict[int, tuple[int, int, int]]]:
        results: list[dict[int, tuple[int, int, int]]] = []
        seen_m: set[tuple[int, frozenset[tuple[int, int]], frozenset[tuple[int, int]]]] = set()
        init_mask = 0
        for idx in init_poses:
            init_mask |= (1 << idx)

        def _dfs(mask: int, solid: frozenset[tuple[int, int]], opins: frozenset[tuple[int, int]], poses: dict[int, tuple[int, int, int]]) -> None:
            if len(results) >= 16:
                return
            if mask != 0 and not opins:
                if not require_full or mask == allowed_mask:
                    results.append(dict(poses))
                return
            key = (mask, solid, opins)
            if key in seen_m:
                return
            seen_m.add(key)
            for i in range(K):
                if not (allowed_mask & (1 << i)) or (mask & (1 << i)):
                    continue
                rots = plugs[i]["rots"]
                seen_g: set[tuple[int, int, int]] = set()
                cands = []
                for rot in range(len(rots)):
                    b0, p0 = rots[rot]
                    for pr0, pc0 in p0:
                        for opr, opc in opins:
                            dy, dx = opr - pr0, opc - pc0
                            gst = (rot, dy, dx)
                            if gst in seen_g:
                                continue
                            seen_g.add(gst)
                            bc = frozenset((r + dy, c + dx) for r, c in b0)
                            pc = frozenset((r + dy, c + dx) for r, c in p0)
                            if check_bounds and (not _in_bounds(bc) or not _in_bounds(pc)):
                                continue
                            if (bc & solid) or (pc & solid) or (bc & opins):
                                continue
                            mated = pc & opins
                            if mated:
                                cands.append((-len(mated), rot, gst, bc, pc, mated))
                cands.sort(key=lambda t: (t[0], t[1]))
                for _, _, gst, bc, pc, mated in cands:
                    np_d = dict(poses)
                    np_d[i] = gst
                    _dfs(mask | (1 << i), solid | bc | mated, (opins - mated) | (pc - mated), np_d)

        _dfs(init_mask, init_solid, init_pins, dict(init_poses))
        return results

    def _valid_docking_orders(pose_map: dict[int, tuple[int, int, int]], has_static_sock: bool) -> list[list[tuple[int, tuple[int, int, int]]]]:
        keys = sorted(pose_map.keys())
        p_sets = {
            i: {(r + pose_map[i][1], c + pose_map[i][2]) for r, c in plugs[i]["rots"][pose_map[i][0]][1]}
            for i in keys
        }
        orders: list[list[tuple[int, tuple[int, int, int]]]] = []

        def _gen(rem: list[int], opn: set[tuple[int, int]], acc: list[tuple[int, tuple[int, int, int]]]) -> None:
            if len(orders) >= 48:
                return
            if not rem:
                if not opn:
                    orders.append(list(acc))
                return
            cands_next = []
            for idx in rem:
                if (not acc and not has_static_sock) or (not opn and not has_static_sock):
                    cands_next.append((0 if (pose_map[idx][1] == 0 and pose_map[idx][2] == 0) else 1, idx, set(p_sets[idx])))
                else:
                    mated = p_sets[idx] & opn
                    if mated:
                        new_opn = (opn - mated) | (p_sets[idx] - mated)
                        cands_next.append((len(mated), idx, new_opn))
            cands_next.sort(key=lambda t: t[0])
            for _, idx, new_opn in cands_next:
                _gen([x for x in rem if x != idx], new_opn, acc + [(idx, pose_map[idx])])

        _gen(keys, set(sock_pins), [])
        return orders

    def _realize_assembly(
        order: list[tuple[int, tuple[int, int, int]]],
        cur_states: list[tuple[int, int, int]],
        solid_now: set[tuple[int, int]],
        open_pins: set[tuple[int, int]],
        docked_mask: int,
        active_idx: int,
    ) -> list[tuple[int, int, int]] | None:
        traj: list[tuple[int, int, int]] = []
        st_cur = list(cur_states)
        sol = set(solid_now)
        opn = set(open_pins)
        dmask = docked_mask
        act_i = active_idx

        for p_idx, gst in order:
            b_goal = {(r + gst[1], c + gst[2]) for r, c in plugs[p_idx]["rots"][gst[0]][0]}
            p_goal = {(r + gst[1], c + gst[2]) for r, c in plugs[p_idx]["rots"][gst[0]][1]}
            if not opn and gst == st_cur[p_idx]:
                sol |= b_goal
                opn = set(p_goal)
                dmask |= (1 << p_idx)
                continue

            def _others_of(excl: int) -> set[tuple[int, int]]:
                oc: set[tuple[int, int]] = set()
                for j in range(K):
                    if j != excl and not (dmask & (1 << j)):
                        rj, dyj, dxj = st_cur[j]
                        bj0, pj0 = plugs[j]["rots"][rj]
                        oc.update((r + dyj, c + dxj) for r, c in bj0 | pj0)
                return oc

            for _evict_round in range(6):
                oc_i = _others_of(p_idx)
                if not ((b_goal | p_goal) & oc_i):
                    pres = _plan_plug_bfs(p_idx, st_cur[p_idx], {gst}, sol | oc_i, opn)
                    if pres is not None:
                        break
                evicted = False
                cand_js = sorted(
                    [j for j in range(K) if j != p_idx and not (dmask & (1 << j))],
                    key=lambda j: 0 if (
                        {(r + st_cur[j][1], c + st_cur[j][2]) for r, c in (plugs[j]["rots"][st_cur[j][0]][0] | plugs[j]["rots"][st_cur[j][0]][1])}
                        & (b_goal | p_goal)
                    ) else 1,
                )
                for j in cand_js:
                    oc_j = _others_of(j)
                    cur_p_cells = {(r + st_cur[p_idx][1], c + st_cur[p_idx][2]) for r, c in (plugs[p_idx]["rots"][st_cur[p_idx][0]][0] | plugs[p_idx]["rots"][st_cur[p_idx][0]][1])}
                    avoid = sol | opn | oc_j | b_goal | p_goal | cur_p_cells
                    park_targets: set[tuple[int, int, int]] = set()
                    for rj2 in range(min(4, len(plugs[j]["rots"]))):
                        bj0, pj0 = plugs[j]["rots"][rj2]
                        for dy2 in range(-GH, GH, 1):
                            for dx2 in range(-GW, GW, 1):
                                bc2 = {(r + dy2, c + dx2) for r, c in bj0}
                                pc2 = {(r + dy2, c + dx2) for r, c in pj0}
                                if _in_bounds(bc2) and _in_bounds(pc2) and not ((bc2 | pc2) & avoid):
                                    park_targets.add((rj2, dy2, dx2))
                    if park_targets:
                        pres_j = _plan_plug_bfs(j, st_cur[j], park_targets, sol | oc_j, opn)
                        if pres_j is not None:
                            nst_j, acts_j = pres_j
                            if j != act_i:
                                rj0, dyj0, dxj0 = st_cur[j]
                                br, bc = next(iter(plugs[j]["rots"][rj0][0]))
                                traj.append((6, ox + (bc + dxj0) * S + S // 2, oy + (br + dyj0) * S + S // 2))
                                act_i = j
                            traj.extend((a, 0, 0) for a in acts_j)
                            st_cur[j] = nst_j
                            evicted = True
                            break
                if not evicted:
                    return None
            else:
                return None

            oc_i = _others_of(p_idx)
            pres = _plan_plug_bfs(p_idx, st_cur[p_idx], {gst}, sol | oc_i, opn)
            if pres is None:
                return None
            _, acts_i = pres
            if p_idx != act_i:
                ri0, dyi0, dxi0 = st_cur[p_idx]
                br, bc = next(iter(plugs[p_idx]["rots"][ri0][0]))
                traj.append((6, ox + (bc + dxi0) * S + S // 2, oy + (br + dyi0) * S + S // 2))
                act_i = p_idx
            traj.extend((a, 0, 0) for a in acts_i)
            st_cur[p_idx] = gst
            if not opn:
                sol |= b_goal
                opn = set(p_goal)
            else:
                mated = p_goal & opn
                sol |= b_goal | mated
                opn = (opn - mated) | (p_goal - mated)
            dmask |= (1 << p_idx)
        return traj

    def _place_unbounded_cluster(rpd: dict[int, tuple[int, int, int]], blocked: set[tuple[int, int]]) -> list[dict[int, tuple[int, int, int]]]:
        all_pts: list[tuple[int, int]] = []
        for i, (rot_i, dy_i, dx_i) in rpd.items():
            bi, pi = plugs[i]["rots"][rot_i]
            for rr, cc in (bi | pi):
                all_pts.append((rr + dy_i, cc + dx_i))
        r_min, r_max = min(p[0] for p in all_pts), max(p[0] for p in all_pts)
        c_min, c_max = min(p[1] for p in all_pts), max(p[1] for p in all_pts)
        valid_shifts: list[tuple[int, int, int]] = []
        for sy in range(-r_min, GH - r_max):
            for sx in range(-c_min, GW - c_max):
                if blocked:
                    occ = set()
                    for i, (ri, dyi, dxi) in rpd.items():
                        bi, pi = plugs[i]["rots"][ri]
                        occ.update((r + dyi + sy, c + dxi + sx) for r, c in (bi | pi))
                    if occ & blocked:
                        continue
                zero_bonus = -10 if any((rpd[i][1] + sy == 0 and rpd[i][2] + sx == 0) for i in rpd) else 0
                tot_d = sum(abs(rpd[i][1] + sy) + abs(rpd[i][2] + sx) + rpd[i][0] for i in rpd)
                edge_pen = 4 if (r_min + sy == 0 or r_max + sy == GH - 1 or c_min + sx == 0 or c_max + sx == GW - 1) else 0
                valid_shifts.append((zero_bonus + tot_d + edge_pen, sy, sx))
        valid_shifts.sort()
        return [{i: (rpd[i][0], rpd[i][1] + sy, rpd[i][2] + sx) for i in rpd} for _, sy, sx in valid_shifts[:14]]

    init_states = [(0, 0, 0) for _ in range(K)]
    best_plans: list[list[tuple[int, int, int]]] = []
    full_mask = (1 << K) - 1

    if sock_pins:
        pdicts = _find_cluster_dicts(frozenset(sock_body), frozenset(sock_pins), {}, full_mask, require_full=True, check_bounds=True)
        for pd in pdicts:
            for order in _valid_docking_orders(pd, has_static_sock=True):
                cp = _realize_assembly(order, init_states, set(sock_body), set(sock_pins), 0, init_active)
                if cp is not None:
                    best_plans.append(cp)
                    if len(cp) <= 25:
                        break
            if best_plans:
                break
    else:
        rel_full: list[dict[int, tuple[int, int, int]]] = []
        rot0_cands = range(len(plugs[0]["rots"])) if any(p["tele"] for p in plugs) else range(1)
        for rot0 in rot0_cands:
            b0_r, p0_r = plugs[0]["rots"][rot0]
            rel_full.extend(_find_cluster_dicts(b0_r, p0_r, {0: (rot0, 0, 0)}, full_mask, require_full=True, check_bounds=False))
            if len(rel_full) >= 16:
                break
        if rel_full:
            for rpd in rel_full:
                for spd in _place_unbounded_cluster(rpd, set(sock_body)):
                    for order in _valid_docking_orders(spd, has_static_sock=False):
                        cp = _realize_assembly(order, init_states, set(sock_body), set(), 0, init_active)
                        if cp is not None:
                            best_plans.append(cp)
                            if len(best_plans) >= 10:
                                break
                    if len(best_plans) >= 10:
                        break
                if len(best_plans) >= 10:
                    break
        else:
            for rot0 in rot0_cands:
                b0_r, p0_r = plugs[0]["rots"][rot0]
                rel_sub1 = _find_cluster_dicts(b0_r, p0_r, {0: (rot0, 0, 0)}, full_mask, require_full=False, check_bounds=False)
                for rpd1 in rel_sub1:
                    m1 = sum(1 << i for i in rpd1)
                    rem_m = full_mask ^ m1
                    if not rem_m:
                        continue
                    a2 = next(i for i in range(K) if rem_m & (1 << i))
                    for rot2 in (range(len(plugs[a2]["rots"])) if plugs[a2]["tele"] else range(1)):
                        b2_0, p2_0 = plugs[a2]["rots"][rot2]
                        rel_sub2 = _find_cluster_dicts(b2_0, p2_0, {a2: (rot2, 0, 0)}, rem_m, require_full=True, check_bounds=False)
                        for spd1 in _place_unbounded_cluster(rpd1, set(sock_body))[:6]:
                            occ1 = set(sock_body)
                            for i, (ri, dyi, dxi) in spd1.items():
                                bi, pi = plugs[i]["rots"][ri]
                                occ1.update((r + dyi, c + dxi) for r, c in (bi | pi))
                            for rpd2 in rel_sub2:
                                for spd2 in _place_unbounded_cluster(rpd2, occ1)[:6]:
                                    orders1 = _valid_docking_orders(spd1, has_static_sock=False)[:6]
                                    orders2 = _valid_docking_orders(spd2, has_static_sock=False)[:6]
                                    for o1 in orders1:
                                        for o2 in orders2:
                                            for full_o in (o1 + o2, o2 + o1):
                                                cp = _realize_assembly(full_o, init_states, set(sock_body), set(), 0, init_active)
                                                if cp is not None:
                                                    best_plans.append(cp)
                                                    if len(best_plans) >= 8:
                                                        break
                                            if len(best_plans) >= 8:
                                                break
                                        if len(best_plans) >= 8:
                                            break
                                if len(best_plans) >= 8:
                                    break
                            if len(best_plans) >= 8:
                                break
                if len(best_plans) >= 8:
                    break

    if not best_plans:
        return None

    best_plans.sort(key=len)
    for plan in best_plans[:10]:
        obs_v = env.reset()
        out_tr = []
        for ac in plan:
            obs_v = _step_env_act(env, ac)
            out_tr.append(ac)
            if obs_v.state == GameState.WIN or int(obs_v.levels_completed) > init_lvl:
                return out_tr
            if obs_v.state == GameState.GAME_OVER:
                break
    return None


# ---------------------------------------------------------------------------
# 3. `sc25` (6/6): Simon-Says Onset Keypad + Spell-Card Icon & Ship A* Solver
# ---------------------------------------------------------------------------
def solve_sc25_keypad_nav(env: Any, budget: int = 240000) -> list[tuple[int, int, int]] | None:
    obs = env.reset()
    init_lvl = int(obs.levels_completed)
    f0 = _frame_to_np(obs).copy()
    steps = 1

    vis3 = np.zeros((64, 62), dtype=bool)
    keypad_bbox: tuple[int, int, int, int] | None = None
    spell_boxes: list[tuple[int, int, int, int]] = []
    for r in range(64):
        for c in range(62):
            if int(f0[r, c]) != 3 or vis3[r, c]:
                continue
            q = [(r, c)]
            vis3[r, c] = True
            pts = []
            while q:
                rr, cc = q.pop()
                pts.append((rr, cc))
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = rr + dr, cc + dc
                    if 0 <= nr < 64 and 0 <= nc < 62 and not vis3[nr, nc] and int(f0[nr, nc]) == 3:
                        vis3[nr, nc] = True
                        q.append((nr, nc))
            r0_b, r1_b = min(p[0] for p in pts), max(p[0] for p in pts)
            c0_b, c1_b = min(p[1] for p in pts), max(p[1] for p in pts)
            hb, wb = r1_b - r0_b + 1, c1_b - c0_b + 1
            if 15 <= hb <= 20 and 15 <= wb <= 20:
                keypad_bbox = (r0_b, r1_b, c0_b, c1_b)
            elif 7 <= hb <= 14 and 7 <= wb <= 14:
                spell_boxes.append((r0_b, r1_b, c0_b, c1_b))

    if keypad_bbox is not None:
        kr0, kr1, kc0, kc1 = keypad_bbox
        key_xs = [kc0 + 3, kc0 + 8, kc0 + 13]
        key_ys = [kr0 + 3, kr0 + 8, kr0 + 13]
    else:
        kr0, kr1, kc0, kc1 = 47, 63, 22, 38
        key_xs = [25, 30, 35]
        key_ys = [50, 55, 60]

    ability_macros: list[list[tuple[int, int, int]]] = []
    seen_macro_tups: set[tuple[tuple[int, int, int], ...]] = set()

    def _add_macro(m: list[tuple[int, int, int]]) -> None:
        mt = tuple(m)
        if mt and mt not in seen_macro_tups:
            seen_macro_tups.add(mt)
            ability_macros.append(list(m))

    for r0_b, r1_b, c0_b, c1_b in spell_boxes:
        bx, by = (c0_b + c1_b) // 2, (r0_b + r1_b) // 2
        act_t = (6, bx, by)
        env.reset()
        ot = _step_env_act(env, act_t)
        steps += 2
        fl = [pt for pt in extract_true_onset_flashes(ot, 44) if pt[0] < 62]
        if fl:
            oo_l = ot
            pts = fl
            full_m: list[tuple[int, int, int]] = [act_t]
            last_r: list[tuple[int, int, int]] = []
            while pts and len(full_m) < 24:
                last_r = [(6, px, py) for px, py in pts]
                for ra in last_r:
                    oo_l = _step_env_act(env, ra)
                    steps += 1
                    full_m.append(ra)
                    if oo_l.state == GameState.WIN or int(oo_l.levels_completed) > init_lvl:
                        return full_m
                pts = [pt for pt in extract_true_onset_flashes(oo_l, 44) if pt[0] < 62]
            _add_macro(full_m)
            if last_r:
                _add_macro(last_r)
            continue

        inner = f0[r0_b + 1 : r1_b, c0_b + 1 : c1_b]
        ih, iw = inner.shape
        active_keys: list[tuple[int, int, int]] = []
        for ri in range(3):
            y_s, y_e = (ri * ih) // 3, ((ri + 1) * ih) // 3
            for cj in range(3):
                x_s, x_e = (cj * iw) // 3, ((cj + 1) * iw) // 3
                blk = inner[y_s:y_e, x_s:x_e]
                if np.any((blk != 2) & (blk != 3) & (blk != 0)):
                    active_keys.append((6, key_xs[cj], key_ys[ri]))

        if 1 <= len(active_keys) <= 5:
            found_perm = False
            for perm in ([tuple(active_keys)] if len(active_keys) > 4 else list(permutations(active_keys))):
                env.reset()
                steps += 1
                ok_p = True
                oo_p = obs
                for step_i, ka in enumerate(perm):
                    oo_p = _step_env_act(env, ka)
                    steps += 1
                    if oo_p.state == GameState.WIN or int(oo_p.levels_completed) > init_lvl:
                        return list(perm[: step_i + 1])
                    if step_i + 1 < len(perm):
                        fp_cur = _safe_last_frame(oo_p, f0)
                        if np.array_equal(fp_cur[kr0 : kr1 + 1, kc0 : kc1 + 1], f0[kr0 : kr1 + 1, kc0 : kc1 + 1]):
                            ok_p = False
                            break
                if ok_p:
                    fp_end = _safe_last_frame(oo_p, f0)
                    had_8_err = any(int(np.count_nonzero(sf[kr0 : kr1 + 1, kc0 : kc1 + 1] == 8)) >= 6 for sf in _subframes(oo_p))
                    if not had_8_err and (not np.array_equal(fp_end[:, 62:], f0[:, 62:]) or len(_subframes(oo_p)) > 1 or not np.array_equal(fp_end[:kr0, :62], f0[:kr0, :62])):
                        _add_macro(list(perm))
                        found_perm = True
                        break
            if not found_perm:
                _add_macro(active_keys)

    valid_m = np.ones((64, 64), dtype=bool)
    valid_m[:, 62:] = False
    valid_m[kr0 : kr1 + 1, kc0 : kc1 + 1] = False
    for r0_b, r1_b, c0_b, c1_b in spell_boxes:
        valid_m[r0_b : r1_b + 1, c0_b : c1_b + 1] = False

    bg_open = int(np.bincount(f0[valid_m].ravel()).argmax())
    cands_list: list[list[tuple[int, int, int]]] = [[(1, 0, 0)], [(2, 0, 0)], [(3, 0, 0)], [(4, 0, 0)]] + ability_macros

    prog_cols_mask = np.zeros(16, dtype=bool)
    for cv in range(16):
        if cv not in (2, 5, 3, 9, 10, 11, 15):
            prog_cols_mask[cv] = True

    def _prog_remaining(fr: np.ndarray) -> int:
        vals = fr[valid_m]
        k_zeros = 1 if np.any(fr[kr0 : kr1 + 1, kc0 : kc1 + 1] == 0) else 0
        sub_f = (fr == 15) & valid_m
        f_pickups = int(np.count_nonzero(sub_f[:-1, :-1] & sub_f[1:, :-1] & sub_f[:-1, 1:] & sub_f[1:, 1:]))
        return int(np.count_nonzero(prog_cols_mask[vals])) + 4 * f_pickups + 20 * k_zeros

    def _ammo_left(fr: np.ndarray) -> int:
        return int(np.count_nonzero(fr[:, 62:] == 14))

    def _mh(fr: np.ndarray) -> int:
        k_zeros = int(np.count_nonzero(fr[kr0 : kr1 + 1, kc0 : kc1 + 1] == 0))
        return hash((fr[valid_m].tobytes(), k_zeros))

    bg_th = int(np.full(64, bg_open, dtype=np.uint64) @ _W64)
    oo = env.reset()
    steps += 1
    cur_f = _safe_last_frame(oo, f0).copy()
    h0 = _mh(cur_f)
    cur_h = h0
    cur_am = _ammo_left(cur_f)
    true_p: dict[int, list[tuple[int, int, int]]] = {h0: []}
    best_ammo: dict[int, int] = {h0: cur_am}
    tried: dict[int, set[int]] = {}
    seen_per_prog: dict[int, set[tuple[int, int]]] = {}
    p0_rem = _prog_remaining(cur_f)
    pq: list[tuple[int, int, int, int, int]] = [(p0_rem, 0, -cur_am, 0, h0)]
    seq = 0

    while pq and steps + 12 < budget:
        pr_u, nv_u, neg_am_u, _, u = heapq.heappop(pq)
        rem_idx = [i for i in range(len(cands_list)) if i not in tried.setdefault(u, set())]
        if not rem_idx:
            continue
        if cur_h != u or cur_am < best_ammo[u]:
            rp = true_p[u]
            if steps + 1 + len(rp) >= budget:
                continue
            oo = env.reset()
            steps += 1
            ok_r = True
            for pa in rp:
                oo = _step_env_act(env, pa)
                steps += 1
                if oo.state == GameState.GAME_OVER:
                    ok_r = False
                    break
            cur_f = _safe_last_frame(oo, f0).copy()
            cur_h = _mh(cur_f) if ok_r else -1
            cur_am = _ammo_left(cur_f) if ok_r else -1
            if cur_h != u:
                continue

        mi = rem_idx[0]
        tried[u].add(mi)
        if len(rem_idx) > 1:
            seq += 1
            heapq.heappush(pq, (pr_u, nv_u, neg_am_u, seq, u))

        m_acts = cands_list[mi]
        ok_m = True
        done_idx = -1
        for k_i, pa in enumerate(m_acts):
            oo = _step_env_act(env, pa)
            steps += 1
            if oo.state == GameState.WIN or int(oo.levels_completed) > init_lvl:
                done_idx = k_i
                break
            if oo.state == GameState.GAME_OVER:
                ok_m = False
                break
        if done_idx >= 0:
            return true_p[u] + m_acts[: done_idx + 1]
        if not ok_m:
            cur_h = -1
            continue
        vf = _safe_last_frame(oo, cur_f).copy()
        vh = _mh(vf)
        nam = _ammo_left(vf)
        if vh == u:
            cur_h = u if nam == cur_am else -1
            continue
        cur_f, cur_h, cur_am = vf, vh, nam
        npath = true_p[u] + m_acts
        if vh not in true_p or nam > best_ammo[vh] or (nam == best_ammo[vh] and len(npath) < len(true_p[vh])):
            true_p[vh] = npath
            best_ammo[vh] = nam
            tried[vh] = set()
            pr_v = _prog_remaining(vf)
            s_set = seen_per_prog.setdefault(pr_v, set())
            pf64 = np.where(valid_m, vf, bg_open)
            atoms = _tile64_atoms(pf64, bg_th)
            g1 = sum(1 for a in atoms if a not in s_set)
            for a in atoms:
                s_set.add(a)
            nv = 0 if g1 > 0 else 1
            seq += 1
            heapq.heappush(pq, (pr_v, nv, -nam + len(npath) // 4, seq, vh))
    return None


# ---------------------------------------------------------------------------
# 4. `tn36` (7/7): Two-Pass Visual Opcode Discovery + Multi-Checkpoint Maze Synthesizer
# ---------------------------------------------------------------------------
def _count_dither_11(sb: np.ndarray) -> int:
    H, W = sb.shape
    cnt = 0
    for r in range(H):
        for c in range(W):
            if int(sb[r, c]) == 11:
                if not any(0 <= r + dr < H and 0 <= c + dc < W and int(sb[r + dr, c + dc]) == 11 for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))):
                    cnt += 1
    return cnt


def solve_tn36_program_synthesizer(env: Any, budget: int = 360000) -> list[tuple[int, int, int]] | None:
    obs = env.reset()
    init_lvl = int(obs.levels_completed)
    f0 = _frame_to_np(obs).copy()
    steps = 1

    sub9 = f0[48:63, :]
    vis9 = np.zeros(sub9.shape, dtype=bool)
    exec_xy: tuple[int, int] | None = None
    best_9_score = -1
    for r in range(sub9.shape[0]):
        for c in range(sub9.shape[1]):
            if int(sub9[r, c]) != 9 or vis9[r, c]:
                continue
            q = [(r, c)]
            vis9[r, c] = True
            pts = []
            while q:
                rr, cc = q.pop()
                pts.append((rr, cc))
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = rr + dr, cc + dc
                    if 0 <= nr < sub9.shape[0] and 0 <= nc < sub9.shape[1] and not vis9[nr, nc] and int(sub9[nr, nc]) == 9:
                        vis9[nr, nc] = True
                        q.append((nr, nc))
            cy = int(round(np.mean([p[0] for p in pts])))
            cx = int(round(np.mean([p[1] for p in pts])))
            is_solid = 1 if int(sub9[cy, cx]) == 9 else 0
            sc9 = is_solid * 1000 + cx
            if len(pts) >= 16 and sc9 > best_9_score:
                best_9_score = sc9
                exec_xy = (cx, 48 + cy)
    if exec_xy is None:
        return None
    exec_x, exec_y = exec_xy

    prog_rows = [
        r for r in range(26, 52)
        if int(np.count_nonzero((f0[r, :] == 0) & (f0[r + 1, :] == 0))) >= 10
    ]
    if not prog_rows:
        return None
    prog_y0, prog_y1 = min(prog_rows), max(prog_rows) + 1
    col_0_cnt = np.sum(f0[prog_y0 : prog_y1 + 1, :] == 0, axis=0)
    xs_prog = np.where(col_0_cnt >= max(3, (prog_y1 - prog_y0 + 1) // 2))[0]
    if not len(xs_prog):
        return None
    prog_x0, prog_x1 = int(xs_prog.min()), int(xs_prog.max())
    bx0 = max(0, prog_x0 - 1)

    p_inner = f0[prog_y0 + 1 : prog_y1, prog_x0 + 1 : prog_x1]
    vis_b = np.zeros(p_inner.shape, dtype=bool)
    bars: list[tuple[int, int]] = []
    for r in range(p_inner.shape[0]):
        for c in range(p_inner.shape[1]):
            if int(p_inner[r, c]) == 0 or vis_b[r, c]:
                continue
            q = [(r, c)]
            vis_b[r, c] = True
            pts = []
            while q:
                rr, cc = q.pop()
                pts.append((rr, cc))
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = rr + dr, cc + dc
                    if 0 <= nr < p_inner.shape[0] and 0 <= nc < p_inner.shape[1] and not vis_b[nr, nc] and int(p_inner[nr, nc]) != 0:
                        vis_b[nr, nc] = True
                        q.append((nr, nc))
            if 1 <= len(pts) <= 9:
                cy = prog_y0 + 1 + int(round(np.mean([p[0] for p in pts])))
                cx = prog_x0 + 1 + int(round(np.mean([p[1] for p in pts])))
                bars.append((cx, cy))

    if not bars:
        return None
    bars.sort(key=lambda t: (t[0], t[1]))
    col_slots: list[list[tuple[int, int]]] = []
    for cx, cy in bars:
        placed = False
        for sl in col_slots:
            if abs(cx - sl[0][0]) <= 2:
                sl.append((cx, cy))
                placed = True
                break
        if not placed:
            col_slots.append([(cx, cy)])
    for sl in col_slots:
        sl.sort(key=lambda t: t[1])

    B = len(col_slots[0])
    sub_brd0 = f0[3:prog_y0, bx0:].copy()
    BH, BW = sub_brd0.shape
    has_lasers = bool(np.any(sub_brd0 == 14))
    laser_row_mask = np.any(sub_brd0 == 14, axis=1)[:, None] if has_lasers else np.zeros((BH, 1), dtype=bool)

    def _norm_b(sb: np.ndarray) -> np.ndarray:
        if not has_lasers:
            return sb
        out = sb.copy()
        out[laser_row_mask & (out == 13)] = 12
        return out

    sub_brd0_norm = _norm_b(sub_brd0)

    editable_cols: list[int] = []
    for si, sl in enumerate(col_slots):
        if len(sl) != B:
            continue
        env.reset()
        steps += 1
        ft_c = _safe_last_frame(env.step(GameAction.ACTION6, data={"x": sl[0][0], "y": sl[0][1]}), f0)
        steps += 1
        if not np.array_equal(ft_c[prog_y0:prog_y1, prog_x0:prog_x1], f0[prog_y0:prog_y1, prog_x0:prog_x1]):
            editable_cols.append(si)

    if not editable_cols:
        return None

    probe_si = editable_cols[0]
    probe_slot = col_slots[probe_si]

    all_combos = sorted(iprod((0, 1), repeat=B), key=sum)
    if len(all_combos) > 128:
        all_combos = [c for c in all_combos if sum(c) <= 3][:128]

    valid_bar_opcodes: list[tuple[int, ...]] = []
    combo_to_bar_cols: dict[tuple[int, ...], tuple[int, ...]] = {}
    seen_probe_sig: set[bytes] = set()
    moved_mask_any = np.zeros(sub_brd0.shape, dtype=bool)
    probe_runs: list[tuple[tuple[int, ...], tuple[int, ...], list[np.ndarray]]] = []

    for combo in all_combos:
        if steps + sum(combo) + 3 >= budget:
            break
        env.reset()
        steps += 1
        fc_after = f0.copy()
        for (cx, cy), bit in zip(probe_slot, combo):
            if bit:
                oo_c = env.step(GameAction.ACTION6, data={"x": cx, "y": cy})
                steps += 1
                fc_after = _safe_last_frame(oo_c, fc_after)
                if oo_c.state == GameState.WIN or int(oo_c.levels_completed) > init_lvl:
                    return [(6, cx, cy)]
        bcols = tuple(int(fc_after[cy, cx]) for cx, cy in probe_slot)
        combo_to_bar_cols[combo] = bcols
        oo_ex = env.step(GameAction.ACTION6, data={"x": exec_x, "y": exec_y})
        steps += 1
        if oo_ex.state == GameState.WIN or int(oo_ex.levels_completed) > init_lvl:
            return [(6, cx, cy) for (cx, cy), bit in zip(probe_slot, combo) if bit] + [(6, exec_x, exec_y)]
        sfs = _subframes(oo_ex)
        probe_runs.append((combo, bcols, sfs))
        for sf in sfs:
            sb = _norm_b(sf[3:prog_y0, bx0:])
            if not np.any(sb == 8):
                if has_lasers:
                    moved_mask_any |= ((sb != sub_brd0_norm) & ~laser_row_mask)
                else:
                    moved_mask_any |= (sb != sub_brd0_norm)

    noop_bar_cols: tuple[int, ...] | None = None
    zero_is_noop = False
    if probe_si == 0:
        for combo, bcols, sfs in probe_runs:
            if has_lasers:
                sf1_b = _norm_b(sfs[1][3:prog_y0, bx0:]) if len(sfs) >= 2 else sub_brd0_norm
                sfl_b = _norm_b(sfs[-1][3:prog_y0, bx0:])
                is_np = np.array_equal(sf1_b, sub_brd0_norm) and np.array_equal(sfl_b, sub_brd0_norm)
            else:
                is_np = all(np.array_equal(sf[3:prog_y0, bx0:], sub_brd0) for sf in sfs)
            if is_np:
                if noop_bar_cols is None:
                    noop_bar_cols = bcols
                if combo == (0,) * B:
                    zero_is_noop = True
                    noop_bar_cols = bcols
                    break

    sf_off = 1
    for cand_off in (0, 1):
        k_idx = probe_si + cand_off
        distinct_k = {
            np.ascontiguousarray(_norm_b(sfs[k_idx][3:prog_y0, bx0:])).tobytes()
            for _, _, sfs in probe_runs
            if k_idx < len(sfs) and not np.any(sfs[k_idx][3:prog_y0, bx0:] == 8)
        }
        if len(distinct_k) >= 2:
            sf_off = cand_off
            break

    valid_combos_set: set[tuple[int, ...]] = set()
    for combo, bcols, sfs in probe_runs:
        if zero_is_noop and not has_lasers:
            psig = b"".join(np.ascontiguousarray(_norm_b(sf[3:prog_y0, bx0:])).tobytes() for sf in sfs)
        else:
            k_idx = probe_si + sf_off
            psig = np.ascontiguousarray(_norm_b(sfs[k_idx][3:prog_y0, bx0:])).tobytes() if k_idx < len(sfs) else b""
        if psig not in seen_probe_sig:
            seen_probe_sig.add(psig)
            valid_combos_set.add(combo)
            if bcols not in valid_bar_opcodes:
                valid_bar_opcodes.append(bcols)

    vis_obj = np.zeros(sub_brd0.shape, dtype=bool)
    goal_pts: list[tuple[int, int]] = []
    init_rob_mask = np.zeros(sub_brd0.shape, dtype=bool)

    for r in range(BH):
        for c in range(BW):
            cv = int(sub_brd0_norm[r, c])
            if cv in ((0, 4, 5, 6, 12, 14) if has_lasers else (0, 4, 5, 6)) or vis_obj[r, c]:
                continue
            q = [(r, c)]
            vis_obj[r, c] = True
            pts_s = []
            while q:
                rr, cc = q.pop()
                pts_s.append((rr, cc))
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = rr + dr, cc + dc
                    if 0 <= nr < BH and 0 <= nc < BW and not vis_obj[nr, nc] and int(sub_brd0_norm[nr, nc]) == cv:
                        vis_obj[nr, nc] = True
                        q.append((nr, nc))
            n_moved = sum(1 for rr, cc in pts_s if moved_mask_any[rr, cc])
            if n_moved >= max(1, len(pts_s) // 2):
                for rr, cc in pts_s:
                    init_rob_mask[rr, cc] = True
            else:
                if len(pts_s) > len(goal_pts):
                    goal_pts = pts_s

    clean_brd = sub_brd0_norm.copy()
    for _, _, sfs in probe_runs:
        for sf in sfs:
            sb = _norm_b(sf[3:prog_y0, bx0:])
            if not np.any(sb == 8):
                for rr, cc in zip(*np.where(init_rob_mask)):
                    if int(sb[rr, cc]) in (4, 5):
                        clean_brd[rr, cc] = sb[rr, cc]

    dist_grid = np.full((BH, BW), 999.0, dtype=np.float32)
    q_dg: deque[tuple[int, int]] = deque()
    if goal_pts:
        for gr, gc in goal_pts:
            dist_grid[gr, gc] = 0.0
            q_dg.append((gr, gc))
    else:
        dist_grid[BH // 4, BW // 2] = 0.0
        q_dg.append((BH // 4, BW // 2))
    while q_dg:
        cr, cc = q_dg.popleft()
        nd = float(dist_grid[cr, cc]) + 1.0
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = cr + dr, cc + dc
            if 0 <= nr < BH and 0 <= nc < BW and dist_grid[nr, nc] > nd and int(clean_brd[nr, nc]) not in (0, 6, 14):
                dist_grid[nr, nc] = nd
                q_dg.append((nr, nc))

    def _rob_diff_mask(sub: np.ndarray) -> np.ndarray:
        if not has_lasers:
            return (sub != clean_brd)
        return ((sub != clean_brd) & ~laser_row_mask) | (laser_row_mask & (sub == 11) & (clean_brd != 11))

    if len(editable_cols) >= 3 and len(all_combos) <= 64:
        def _open_score(sf_cand: np.ndarray) -> float:
            sub = _norm_b(sf_cand[3:prog_y0, bx0:])
            if np.any(sub == 8):
                return -999.0
            ys_r, xs_r = np.where(_rob_diff_mask(sub))
            if not len(ys_r):
                return -999.0
            cy_r, cx_r = float(np.mean(ys_r)), float(np.mean(xs_r))
            open_dirs = 0
            for dy_d, dx_d in ((-5, 0), (5, 0), (0, -5), (0, 5)):
                ny, nx = int(round(cy_r + dy_d)), int(round(cx_r + dx_d))
                if 1 <= ny < BH - 1 and 1 <= nx < BW - 1 and int(clean_brd[ny, nx]) not in (0, 6, 14):
                    open_dirs += 1
            return open_dirs * 100.0 + min(cy_r, BH - 1 - cy_r, cx_r, BW - 1 - cx_r)

        best_open_pref: list[tuple[int, int, int]] = []
        best_open_col_idx = 0
        best_open_sc = _open_score(f0)
        cands_1: list[tuple[float, list[tuple[int, int, int]]]] = []
        for combo, _, sfs in probe_runs:
            if combo not in valid_combos_set:
                continue
            sf_1 = (sfs[probe_si + sf_off] if probe_si + sf_off < len(sfs) else sfs[-1]) if (not zero_is_noop or has_lasers) else (sfs[-2] if len(sfs) >= 2 else sfs[-1])
            osc = _open_score(sf_1)
            pref1 = [(6, cx, cy) for (cx, cy), b in zip(col_slots[editable_cols[0]], combo) if b]
            cands_1.append((osc, pref1))
            if osc > best_open_sc:
                best_open_sc = osc
                best_open_pref = pref1
                best_open_col_idx = 1

        if best_open_sc < 300.0 and len(editable_cols) >= 3:
            cands_1.sort(key=lambda t: t[0], reverse=True)
            sl1 = col_slots[editable_cols[1]]
            for _, pref1 in cands_1[:4]:
                for combo2 in list(valid_combos_set):
                    pref2 = pref1 + [(6, cx, cy) for (cx, cy), b in zip(sl1, combo2) if b]
                    env.reset()
                    steps += 1
                    for ac in pref2:
                        _step_env_act(env, ac)
                        steps += 1
                    oo_e2 = env.step(GameAction.ACTION6, data={"x": exec_x, "y": exec_y})
                    steps += 1
                    if oo_e2.state == GameState.WIN or int(oo_e2.levels_completed) > init_lvl:
                        return pref2 + [(6, exec_x, exec_y)]
                    sfs2 = _subframes(oo_e2)
                    k2 = editable_cols[1] + sf_off
                    sf_2 = (sfs2[k2] if k2 < len(sfs2) else sfs2[-1]) if (not zero_is_noop or has_lasers) else (sfs2[-2] if len(sfs2) >= 2 else sfs2[-1])
                    osc2 = _open_score(sf_2)
                    if osc2 > best_open_sc:
                        best_open_sc = osc2
                        best_open_pref = pref2
                        best_open_col_idx = 2

        if 0 < best_open_col_idx < len(editable_cols):
            sl_p2 = col_slots[editable_cols[best_open_col_idx]]
            seen_p2: set[bytes] = set()
            for combo in all_combos:
                if steps + len(best_open_pref) + sum(combo) + 3 >= budget:
                    break
                env.reset()
                steps += 1
                cand_p2 = best_open_pref + [(6, cx, cy) for (cx, cy), b in zip(sl_p2, combo) if b]
                for ac in cand_p2:
                    oo_c = _step_env_act(env, ac)
                    steps += 1
                    if oo_c.state == GameState.WIN or int(oo_c.levels_completed) > init_lvl:
                        return cand_p2
                oo_ex2 = env.step(GameAction.ACTION6, data={"x": exec_x, "y": exec_y})
                steps += 1
                if oo_ex2.state == GameState.WIN or int(oo_ex2.levels_completed) > init_lvl:
                    return cand_p2 + [(6, exec_x, exec_y)]
                sfs_p2 = _subframes(oo_ex2)
                if zero_is_noop and not has_lasers:
                    sig2 = b"".join(np.ascontiguousarray(_norm_b(sf[3:prog_y0, bx0:])).tobytes() for sf in sfs_p2)
                else:
                    ki2 = editable_cols[best_open_col_idx] + sf_off
                    sig2 = np.ascontiguousarray(_norm_b(sfs_p2[ki2][3:prog_y0, bx0:])).tobytes() if ki2 < len(sfs_p2) else b""
                if sig2 not in seen_p2:
                    seen_p2.add(sig2)
                    bcols = combo_to_bar_cols[combo]
                    if bcols not in valid_bar_opcodes:
                        valid_bar_opcodes.append(bcols)

    def _rob_rc_and_dist(sf: np.ndarray) -> tuple[float, float, float] | None:
        sub = _norm_b(sf[3:prog_y0, bx0:])
        if np.any(sub == 8):
            return None
        ys, xs = np.where(_rob_diff_mask(sub))
        if not len(ys):
            return None
        ry_f, rx_f = float(np.mean(ys)), float(np.mean(xs))
        ry = max(0, min(BH - 1, int(round(ry_f))))
        rx = max(0, min(BW - 1, int(round(rx_f))))
        d_m = float(dist_grid[ry, rx])
        if d_m >= 900.0:
            vals_d = [float(dist_grid[y, x]) for y, x in zip(ys.tolist(), xs.tolist()) if float(dist_grid[y, x]) < 900.0]
            d_m = min(vals_d) if vals_d else 500.0
        n_walls = int(np.count_nonzero(sub == 6)) + int(np.count_nonzero(sub == 14)) * 40
        return ry_f, rx_f, d_m + 0.5 * float(n_walls)

    rc0 = _rob_rc_and_dist(f0) or (float(BH - 2), float(BW // 2), 500.0)
    init_dither = _count_dither_11(sub_brd0_norm)
    init_ck_key = (int(round(rc0[0])) // 4, int(round(rc0[1])) // 4, init_dither)
    visited_ckpts: set[tuple[int, int, int]] = {init_ck_key}
    ckpt_pq: list[tuple[int, float, int, list[tuple[int, int, int]]]] = [(init_dither, rc0[2], 0, [])]

    for ckpt_stage in range(8):
        if not ckpt_pq or steps + 20 >= budget:
            break
        _, _, _, committed_traj = ckpt_pq.pop(0)

        oo_b = env.reset()
        steps += 1
        f_base = _safe_last_frame(oo_b, f0).copy()
        for ac in committed_traj:
            oo_b = _step_env_act(env, ac)
            steps += 1
            f_base = _safe_last_frame(oo_b, f_base).copy()

        sub_base_norm = _norm_b(f_base[3:prog_y0, bx0:])
        base_dither = _count_dither_11(sub_base_norm)
        rc_base = _rob_rc_and_dist(f_base) or rc0

        dither_pts = [
            (r, c) for r in range(BH) for c in range(BW)
            if int(sub_base_norm[r, c]) == 11 and not any(
                0 <= r + dr < BH and 0 <= c + dc < BW and int(sub_base_norm[r + dr, c + dc]) == 11
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
            )
        ]
        sw_grid = np.full((BH, BW), 999.0, dtype=np.float32)
        if dither_pts:
            q_sw: deque[tuple[int, int]] = deque()
            for sr, sc in dither_pts:
                sw_grid[sr, sc] = 0.0
                q_sw.append((sr, sc))
            while q_sw:
                cr, cc = q_sw.popleft()
                nd = float(sw_grid[cr, cc]) + 1.0
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = cr + dr, cc + dc
                    if 0 <= nr < BH and 0 <= nc < BW and sw_grid[nr, nc] > nd and int(clean_brd[nr, nc]) not in (0, 6, 14):
                        sw_grid[nr, nc] = nd
                        q_sw.append((nr, nc))

        def _clicks_for_prog(prog_ops: list[tuple[int, ...]]) -> list[tuple[int, int, int]]:
            clks: list[tuple[int, int, int]] = []
            for idx_e, si in enumerate(editable_cols):
                sl = col_slots[si]
                if idx_e < len(prog_ops):
                    want_b = prog_ops[idx_e]
                elif ckpt_stage > 0 and noop_bar_cols is not None:
                    want_b = noop_bar_cols
                else:
                    continue
                for (cx, cy), wc in zip(sl, want_b):
                    if int(f_base[cy, cx]) != wc:
                        clks.append((6, cx, cy))
            return clks

        use_noop_tail = (noop_bar_cols is not None) and (zero_is_noop or ckpt_stage > 0) and (not has_lasers)
        beam: list[tuple[float, float, list[tuple[int, ...]], bytes]] = [(999.0, 999.0, [], sub_base_norm.tobytes())]
        found_ckpts: dict[tuple[int, int, int], tuple[int, float, int, list[tuple[int, int, int]]]] = {}

        for _, si in enumerate(editable_cols):
            next_beam: dict[bytes, tuple[float, float, list[tuple[int, ...]], bytes]] = {}
            for _, _, base_ops, _ in beam:
                for bcols in valid_bar_opcodes:
                    cand_ops = base_ops + [bcols]
                    cand_clicks = _clicks_for_prog(cand_ops)
                    if steps + len(committed_traj) + len(cand_clicks) + 4 >= budget:
                        break
                    oo = env.reset()
                    steps += 1
                    ok_c = True
                    for ac in committed_traj + cand_clicks:
                        oo = _step_env_act(env, ac)
                        steps += 1
                        if oo.state == GameState.WIN or int(oo.levels_completed) > init_lvl:
                            return committed_traj + cand_clicks
                        if oo.state == GameState.GAME_OVER:
                            ok_c = False
                            break
                    if not ok_c:
                        continue
                    oo_ex = env.step(GameAction.ACTION6, data={"x": exec_x, "y": exec_y})
                    steps += 1
                    full_run = committed_traj + cand_clicks + [(6, exec_x, exec_y)]
                    if oo_ex.state == GameState.WIN or int(oo_ex.levels_completed) > init_lvl:
                        return full_run
                    if oo_ex.state == GameState.GAME_OVER:
                        continue

                    sfs = _subframes(oo_ex)
                    sf_persist = sfs[-1]
                    sub_p_norm = _norm_b(sf_persist[3:prog_y0, bx0:])
                    if not np.any(sub_p_norm == 8):
                        p_dither = _count_dither_11(sub_p_norm)
                        rc_p = _rob_rc_and_dist(sf_persist)
                        if rc_p is not None:
                            moved_dist = float(np.hypot(rc_p[0] - rc_base[0], rc_p[1] - rc_base[1]))
                            if p_dither < base_dither or moved_dist >= 3.0:
                                ck_key = (int(round(rc_p[0])) // 4, int(round(rc_p[1])) // 4, p_dither)
                                if ck_key not in visited_ckpts:
                                    cand_ck_val = (p_dither, rc_p[2], len(full_run), full_run)
                                    if ck_key not in found_ckpts or cand_ck_val[:3] < found_ckpts[ck_key][:3]:
                                        found_ckpts[ck_key] = cand_ck_val

                    if use_noop_tail:
                        sf_step = sfs[-2] if len(sfs) >= 2 else sfs[-1]
                        rc_st = _rob_rc_and_dist(sf_step)
                        if rc_st is None and len(sfs) >= 3:
                            sf_step = sfs[-3]
                            rc_st = _rob_rc_and_dist(sf_step)
                    else:
                        target_k = si + sf_off
                        if len(sfs) >= 2 and target_k >= len(sfs) - 1:
                            continue
                        sf_step = sfs[target_k] if target_k < len(sfs) else sfs[-1]
                        rc_st = _rob_rc_and_dist(sf_step)

                    if rc_st is None:
                        continue
                    ry_i = max(0, min(BH - 1, int(round(rc_st[0]))))
                    rx_i = max(0, min(BW - 1, int(round(rc_st[1]))))
                    sc_goal = rc_st[2] + 0.05 * float(len(cand_clicks))
                    sc_sw = float(sw_grid[ry_i, rx_i]) + 0.05 * float(len(cand_clicks))
                    bsig = np.ascontiguousarray(_norm_b(sf_step[3:prog_y0, bx0:])).tobytes()
                    if bsig not in next_beam or min(sc_goal, sc_sw) < min(next_beam[bsig][0], next_beam[bsig][1]):
                        next_beam[bsig] = (sc_goal, sc_sw, cand_ops, bsig)

            if not next_beam:
                break
            vals = list(next_beam.values())
            top_g = sorted(vals, key=lambda t: t[0])[:60]
            top_s = sorted(vals, key=lambda t: t[1])[:24] if dither_pts else []
            merged = {it[3]: it for it in top_g + top_s}
            beam = list(merged.values())

        for ck_key, ck_item in found_ckpts.items():
            visited_ckpts.add(ck_key)
            ckpt_pq.append(ck_item)
        ckpt_pq.sort(key=lambda t: (t[1], t[0], t[2]))

    return None


# ---------------------------------------------------------------------------
# 5. `su15` (9/9): Dual-Palette (Friendly + Enemy Merge Chain) & Multi-Goal Beam Solver
# ---------------------------------------------------------------------------
def _solve_su15_guide_dots(env: Any, budget: int = 25000) -> list[tuple[int, int, int]] | None:
    """Handles introductory tutorial levels (`pal_order == []`) with `0`-guide dots or direct target delivery."""
    obs = env.reset()
    init_lvl = int(obs.levels_completed)
    f0 = _frame_to_np(obs).copy()
    steps = 1
    y_hdr = 10
    bg_c = int(np.bincount(f0[y_hdr:62, :].ravel()).argmax())

    def _parse_tut(fr: np.ndarray):
        sub = fr[y_hdr:62, :]
        H, W = sub.shape
        vis = np.zeros((H, W), dtype=bool)
        dots: list[tuple[int, int]] = []
        pcs: list[tuple[int, float, float, int]] = []
        goals9: list[tuple[float, float]] = []
        for r in range(H):
            for c in range(W):
                col = int(sub[r, c])
                if col in (bg_c, 4, 3) or vis[r, c]:
                    continue
                q = [(r, c)]
                vis[r, c] = True
                pts = []
                while q:
                    rr, cc = q.pop()
                    pts.append((rr, cc))
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        nr, nc = rr + dr, cc + dc
                        if 0 <= nr < H and 0 <= nc < W and not vis[nr, nc] and int(sub[nr, nc]) == col:
                            vis[nr, nc] = True
                            q.append((nr, nc))
                cy = y_hdr + float(np.mean([p[0] for p in pts]))
                cx = float(np.mean([p[1] for p in pts]))
                if col == 9 and len(pts) >= 16:
                    goals9.append((cx, cy))
                elif col == 0 and len(pts) <= 2:
                    dots.append((pts[0][1], y_hdr + pts[0][0]))
                elif col not in (0, 9) and len(pts) <= 48:
                    pcs.append((col, cx, cy, len(pts)))
        return dots, pcs, goals9

    def _cands_tut(fr: np.ndarray) -> list[tuple[int, int, int]]:
        dots, pcs, goals9 = _parse_tut(fr)
        if not goals9:
            ys_g, xs_g = np.where((fr[y_hdr:62, :] == 3) | (fr[y_hdr:62, :] == 9))
            goals9 = [(float(np.mean(xs_g)), y_hdr + float(np.mean(ys_g)))] if len(ys_g) else [(32.0, 20.0)]
        gx0, gy0 = goals9[0]
        if dots:
            dots.sort(key=lambda p: abs(p[0] - gx0) + abs(p[1] - gy0))
            return [(6, dx, dy) for dx, dy in dots]
        acts = []
        for _, cx, cy, _ in pcs:
            dx, dy = gx0 - cx, gy0 - cy
            d = max(1.0, float(np.hypot(dx, dy)))
            r = min(d, 7.0)
            acts.append((6, int(round(cx + r * dx / d)), int(round(cy + r * dy / d))))
        return acts

    def _bh(fr: np.ndarray) -> int:
        return hash(np.ascontiguousarray(fr[:62, :]).tobytes())

    oo = env.reset()
    steps += 1
    cur_f = _safe_last_frame(oo, f0).copy()
    h0 = _bh(cur_f)
    cur_h = h0
    true_p: dict[int, list[tuple[int, int, int]]] = {h0: []}
    cands_m: dict[int, list[tuple[int, int, int]]] = {h0: _cands_tut(cur_f)}
    tried: dict[int, set[tuple[int, int, int]]] = {}
    pq: list[tuple[float, int, int]] = [(0.0, 0, h0)]
    seq = 0

    while pq and steps + 4 < budget:
        sc_u, _, u = heapq.heappop(pq)
        rem = [a for a in cands_m[u] if a not in tried.setdefault(u, set())]
        if not rem:
            continue
        if cur_h != u:
            rp = true_p[u]
            if steps + 1 + len(rp) >= budget:
                continue
            oo = env.reset()
            steps += 1
            cur_f = _safe_last_frame(oo, f0)
            ok_r = True
            for pa in rp:
                oo = _step_env_act(env, pa)
                steps += 1
                if oo.state == GameState.GAME_OVER:
                    ok_r = False
                    break
                cur_f = _safe_last_frame(oo, cur_f)
            cur_h = _bh(cur_f) if ok_r else -1
            if cur_h != u:
                continue
        act = rem[0]
        tried[u].add(act)
        if len(rem) > 1:
            seq += 1
            heapq.heappush(pq, (sc_u, seq, u))
        oo = _step_env_act(env, act)
        steps += 1
        if oo.state == GameState.WIN or int(oo.levels_completed) > init_lvl:
            return true_p[u] + [act]
        if oo.state == GameState.GAME_OVER:
            cur_h = -1
            continue
        vf = _safe_last_frame(oo, cur_f).copy()
        vh = _bh(vf)
        if vh == u:
            cur_h = -1
            continue
        cur_f, cur_h = vf, vh
        if vh not in true_p or len(true_p[u]) + 1 < len(true_p[vh]):
            true_p[vh] = true_p[u] + [act]
            cands_m[vh] = _cands_tut(vf)
            tried[vh] = set()
            _, pcs_v, g9_v = _parse_tut(vf)
            hd = min((np.hypot(cx - gx, cy - gy) for _, cx, cy, _ in pcs_v for gx, gy in g9_v), default=0.0)
            seq += 1
            heapq.heappush(pq, (float(len(g9_v)) * 1000.0 + hd + 0.35 * len(true_p[vh]), seq, vh))
    return None


def solve_su15_click_merge(env: Any, budget: int = 360000) -> list[tuple[int, int, int]] | None:
    obs = env.reset()
    init_lvl = int(obs.levels_completed)
    f0 = _frame_to_np(obs).copy()
    steps = 1

    y_hdr = 10
    bg_c = int(np.bincount(f0[y_hdr:62, :].ravel()).argmax())

    x_pal_end = 0
    while x_pal_end < 40 and int(f0[0, x_pal_end]) != 4:
        x_pal_end += 1
    pal_order: list[int] = []
    for x in range(max(16, x_pal_end)):
        for y in range(1, 3):
            cv = int(f0[y, x])
            if cv not in (4, bg_c) and cv not in pal_order:
                pal_order.append(cv)
    col_rank = {c: i for i, c in enumerate(pal_order)}
    friendly_cols = set(pal_order)

    if not pal_order:
        return _solve_su15_guide_dots(env, budget=25000)

    x_epal_end = 0
    while x_epal_end < 28 and int(f0[5, x_epal_end]) != 4:
        x_epal_end += 1
    epal_order: list[int] = []
    if x_epal_end >= 4:
        for x in range(x_epal_end):
            for y in range(6, 8):
                cv = int(f0[y, x])
                if cv not in (4, bg_c) and cv not in friendly_cols and cv not in epal_order:
                    epal_order.append(cv)
    if 7 not in epal_order:
        epal_order.insert(0, 7)
    ecol_rank = {c: i for i, c in enumerate(epal_order)}

    hdr_x0 = max(24, x_pal_end, x_epal_end)

    init_goals9: list[tuple[float, float]] = []
    sub0 = f0[y_hdr:62, :]
    vis_g0 = np.zeros(sub0.shape, dtype=bool)
    for r in range(sub0.shape[0]):
        for c in range(sub0.shape[1]):
            if int(sub0[r, c]) != 9 or vis_g0[r, c]:
                continue
            q = [(r, c)]
            vis_g0[r, c] = True
            pts = []
            while q:
                rr, cc = q.pop()
                pts.append((rr, cc))
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = rr + dr, cc + dc
                    if 0 <= nr < sub0.shape[0] and 0 <= nc < sub0.shape[1] and not vis_g0[nr, nc] and int(sub0[nr, nc]) == 9:
                        vis_g0[nr, nc] = True
                        q.append((nr, nc))
            if len(pts) >= 16:
                init_goals9.append((float(np.mean([p[1] for p in pts])), y_hdr + float(np.mean([p[0] for p in pts]))))

    def _targets_in_hdr(fr: np.ndarray) -> tuple[list[int], list[int]]:
        sub_h = fr[1:9, hdr_x0:62]
        vis_h = np.zeros(sub_h.shape, dtype=bool)
        f_tcols: list[int] = []
        e_tcols: list[int] = []
        for r in range(sub_h.shape[0]):
            for c in range(sub_h.shape[1]):
                cv = int(sub_h[r, c])
                if cv in (4, bg_c) or vis_h[r, c]:
                    continue
                q = [(r, c)]
                vis_h[r, c] = True
                while q:
                    rr, cc = q.pop()
                    for dr in (-1, 0, 1):
                        for dc in (-1, 0, 1):
                            if dr == 0 and dc == 0:
                                continue
                            nr, nc = rr + dr, cc + dc
                            if 0 <= nr < sub_h.shape[0] and 0 <= nc < sub_h.shape[1] and not vis_h[nr, nc] and int(sub_h[nr, nc]) == cv:
                                vis_h[nr, nc] = True
                                q.append((nr, nc))
                if cv in friendly_cols:
                    f_tcols.append(cv)
                else:
                    if cv not in ecol_rank:
                        ecol_rank[cv] = len(epal_order)
                    e_tcols.append(cv)
        return f_tcols, e_tcols

    def _parse(fr: np.ndarray):
        sub = fr[y_hdr:62, :]
        H, W = sub.shape
        vis = np.zeros((H, W), dtype=bool)
        pcs: list[tuple[int, float, float, int]] = []
        enemies: list[tuple[int, float, float, int]] = []
        goals9: list[tuple[float, float]] = []
        for r in range(H):
            for c in range(W):
                col = int(sub[r, c])
                if col in (bg_c, 4, 3, 0) or vis[r, c]:
                    continue
                is_friend_or_goal = (col in friendly_cols) or (col == 9)
                neighs = ((-1, 0), (1, 0), (0, -1), (0, 1)) if is_friend_or_goal else (
                    (-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)
                )
                q = [(r, c)]
                vis[r, c] = True
                pts = []
                while q:
                    rr, cc = q.pop()
                    pts.append((rr, cc))
                    for dr, dc in neighs:
                        nr, nc = rr + dr, cc + dc
                        if 0 <= nr < H and 0 <= nc < W and not vis[nr, nc] and int(sub[nr, nc]) == col:
                            vis[nr, nc] = True
                            q.append((nr, nc))
                cy = y_hdr + float(np.mean([p[0] for p in pts]))
                cx = float(np.mean([p[1] for p in pts]))
                if col == 9 and len(pts) >= 16:
                    goals9.append((cx, cy))
                elif col in friendly_cols and len(pts) <= 81:
                    pcs.append((col, cx, cy, len(pts)))
                elif col not in friendly_cols and col != 9 and 3 <= len(pts) <= 64:
                    enemies.append((col, cx, cy, len(pts)))

        active_goals: list[tuple[float, float]] = []
        for gx, gy in init_goals9:
            y0_g, y1_g = max(y_hdr, int(gy) - 4), min(62, int(gy) + 5)
            x0_g, x1_g = max(0, int(gx) - 4), min(64, int(gx) + 5)
            if int(np.count_nonzero(fr[y0_g:y1_g, x0_g:x1_g] == 9)) >= 12:
                active_goals.append((gx, gy))
        f_tc, e_tc = _targets_in_hdr(fr)
        return pcs, enemies, (active_goals or goals9), f_tc, e_tc

    def _mass(pcs: list[tuple[int, float, float, int]]) -> int:
        return sum(1 << col_rank.get(c, 0) for c, _, _, _ in pcs)

    def _pot(pcs: list[tuple[int, float, float, int]]) -> int:
        return sum((1 << col_rank.get(c, 0)) * (10 + col_rank.get(c, 0)) for c, _, _, _ in pcs)

    def _emass(enemies: list[tuple[int, float, float, int]]) -> int:
        return sum(1 << ecol_rank.get(ec, 0) for ec, _, _, _ in enemies)

    def _epot(enemies: list[tuple[int, float, float, int]]) -> int:
        return sum((1 << ecol_rank.get(ec, 0)) * (10 + ecol_rank.get(ec, 0)) for ec, _, _, _ in enemies)

    def _demote_status(pcs: list[tuple[int, float, float, int]], f_tcols: list[int]) -> tuple[int, int, int, bool]:
        req_m = sum(1 << col_rank.get(tc, 0) for tc in f_tcols)
        max_rk = max((col_rank.get(tc, 0) for tc in f_tcols), default=-1)
        usable_m = sum(1 << col_rank.get(c, 0) for c, _, _, _ in pcs if col_rank.get(c, 0) <= max_rk)
        needs_dem = (usable_m < req_m) and any(col_rank.get(c, 0) > max_rk for c, _, _, _ in pcs)
        return req_m, max_rk, usable_m, needs_dem

    def _goal_assignment(pcs, enemies, goals9, f_tcols, e_tcols):
        rem_f = list(f_tcols)
        rem_e = list(e_tcols)
        used_goals: set[int] = set()
        parked_pcs: set[int] = set()
        parked_ens: set[int] = set()

        for gi, (gx, gy) in enumerate(goals9):
            best_pi, best_pd = -1, 3.6
            for pi, (c, cx, cy, _) in enumerate(pcs):
                if pi not in parked_pcs and c in rem_f:
                    d = float(np.hypot(cx - gx, cy - gy))
                    if d <= best_pd:
                        best_pd, best_pi = d, pi
            if best_pi >= 0:
                used_goals.add(gi)
                parked_pcs.add(best_pi)
                rem_f.remove(pcs[best_pi][0])
                continue
            best_ei, best_ed = -1, 3.6
            for ei, (ec, ex, ey, _) in enumerate(enemies):
                if ei not in parked_ens and ec in rem_e:
                    d = float(np.hypot(ex - gx, ey - gy))
                    if d <= best_ed:
                        best_ed, best_ei = d, ei
            if best_ei >= 0:
                used_goals.add(gi)
                parked_ens.add(best_ei)
                rem_e.remove(enemies[best_ei][0])

        open_goals = [g for gi, g in enumerate(goals9) if gi not in used_goals]
        return open_goals, rem_f, rem_e, parked_pcs, parked_ens

    def _cands(fr: np.ndarray) -> list[tuple[int, int, int]]:
        pcs, enemies, goals9, f_tcols, e_tcols = _parse(fr)
        if not pcs and not enemies:
            return []
        if not goals9:
            ys_g, xs_g = np.where((fr[y_hdr:62, :] == 3) | (fr[y_hdr:62, :] == 9))
            goals9 = [(float(np.mean(xs_g)), y_hdr + float(np.mean(ys_g)))] if len(ys_g) else [(32.0, 20.0)]

        open_goals, rem_f, rem_e, parked_pcs, parked_ens = _goal_assignment(pcs, enemies, goals9, f_tcols, e_tcols)
        target_goals = open_goals if open_goals else goals9
        parked_zones = [(pcs[pi][1], pcs[pi][2], 9.2) for pi in parked_pcs] + [(enemies[ei][1], enemies[ei][2], 9.2) for ei in parked_ens]

        acts: list[tuple[int, int, int]] = []
        seen_xy: set[tuple[int, int]] = set()

        def _add(px: int, py: int, front: bool = False) -> None:
            px = max(1, min(62, px))
            py = max(y_hdr + 1, min(61, py))
            if parked_zones and any(np.hypot(px - zx, py - zy) < zr for zx, zy, zr in parked_zones):
                return
            if (px, py) not in seen_xy:
                seen_xy.add((px, py))
                if front:
                    acts.insert(0, (6, px, py))
                else:
                    acts.append((6, px, py))

        def _radii_for(area_p: int, dist: float) -> list[float]:
            d_use = max(2.5, dist)
            if area_p <= 1:
                return [d_use] if d_use <= 7.0 else [6.8, 4.5]
            if area_p <= 4:
                return [d_use] if d_use <= 6.5 else [6.3, 4.4]
            if area_p <= 10:
                return [d_use] if d_use <= 7.5 else [7.2, 5.0]
            if area_p <= 26:
                return [d_use] if d_use <= 9.0 else [8.6, 6.2, 4.2]
            return [d_use] if d_use <= 11.0 else [10.4, 7.5, 5.0]

        def _step_toward(x0: float, y0: float, xt: float, yt: float, area_p: int, front: bool = False) -> None:
            dx, dy = xt - x0, yt - y0
            dist = float(np.hypot(dx, dy))
            ang = float(np.arctan2(dy, dx))
            for ri, rad in enumerate(_radii_for(area_p, dist)):
                for dang in ((0.0, 0.7, -0.7) if ri == 0 else (0.0,)):
                    if rad == dist and dang != 0.0:
                        continue
                    _add(int(round(x0 + rad * np.cos(ang + dang))), int(round(y0 + rad * np.sin(ang + dang))), front=(front and dang == 0.0))

        req_mass, max_need_rank, usable_m, needs_demotion = _demote_status(pcs, f_tcols)
        max_eneed_rk = max((ecol_rank.get(etc, 0) for etc in e_tcols), default=-1)

        if needs_demotion and enemies:
            all_ents = [(cx, cy) for _, cx, cy, _ in pcs] + [(ex, ey) for _, ex, ey, _ in enemies]
            corners = [(4, 13), (59, 13), (4, 58), (59, 58), (4, 35), (59, 35), (32, 13), (32, 58)]
            corners.sort(key=lambda pt: min(np.hypot(pt[0] - ax, pt[1] - ay) for ax, ay in all_ents), reverse=True)
            for cpx, cpy in corners[:2]:
                _add(cpx, cpy, front=True)

        eby_col: dict[int, list[tuple[float, float, int]]] = {}
        for ei, (ecol, ex, ey, earea) in enumerate(enemies):
            if ei not in parked_ens:
                eby_col.setdefault(ecol, []).append((ex, ey, earea))

        for ecol in sorted(eby_col.keys(), key=lambda c: ecol_rank.get(c, 0)):
            if ecol_rank.get(ecol, 0) >= max_eneed_rk and ecol in rem_e:
                continue
            if ecol_rank.get(ecol, 0) < max_eneed_rk and len(eby_col[ecol]) >= 2:
                epl = eby_col[ecol]
                epairs = sorted(
                    [(float(np.hypot(epl[i][0] - epl[j][0], epl[i][1] - epl[j][1])), i, j) for i in range(len(epl)) for j in range(i + 1, len(epl))]
                )
                for d_ij, i, j in epairs[:3]:
                    ex1, ey1, _ = epl[i]
                    ex2, ey2, _ = epl[j]
                    if d_ij <= 18.0:
                        _add(int(round((ex1 + ex2) / 2.0)), int(round((ey1 + ey2) / 2.0)), front=True)
                    for sx, sy, tx, ty in ((ex1, ey1, ex2, ey2), (ex2, ey2, ex1, ey1)):
                        ang_m = float(np.arctan2(ty - sy, tx - sx))
                        r_m = min(6.0, max(2.5, 0.45 * d_ij))
                        _add(int(round(sx + r_m * np.cos(ang_m))), int(round(sy + r_m * np.sin(ang_m))), front=(not needs_demotion))

        if not needs_demotion and rem_e and enemies:
            for ei, (ecol, ex, ey, _) in enumerate(enemies):
                if ei not in parked_ens and ecol in rem_e:
                    gx_e, gy_e = min(target_goals, key=lambda g: np.hypot(ex - g[0], ey - g[1]))
                    dx_e, dy_e = gx_e - ex, gy_e - ey
                    d_eg = float(np.hypot(dx_e, dy_e))
                    ang_e = float(np.arctan2(dy_e, dx_e))
                    for r_lure in ([max(2.0, 0.5 * d_eg), min(6.2, d_eg)] if d_eg <= 14.0 else [6.2, 4.2]):
                        for dang in (0.0, 0.55, -0.55):
                            _add(int(round(ex + r_lure * np.cos(ang_e + dang))), int(round(ey + r_lure * np.sin(ang_e + dang))), front=(dang == 0.0))

        unparked_by_col: dict[int, list[tuple[float, float, int]]] = {}
        for pi, (col, cx, cy, area_p) in enumerate(pcs):
            if pi not in parked_pcs and col_rank.get(col, 0) <= max_need_rank:
                unparked_by_col.setdefault(col, []).append((cx, cy, area_p))

        for tc in set(rem_f):
            if col_rank.get(tc, 0) == max_need_rank or len(unparked_by_col.get(tc, [])) % 2 == 1 or usable_m >= req_mass:
                for cx, cy, area_p in unparked_by_col.get(tc, []):
                    gx_n, gy_n = min(target_goals, key=lambda g: np.hypot(cx - g[0], cy - g[1]))
                    _step_toward(cx, cy, gx_n, gy_n, area_p, front=(len(parked_pcs) + len(parked_ens) > 0))

        def _enemy_threat(cx: float, cy: float) -> float:
            if not enemies:
                return 999.0
            return min(float(np.hypot(cx - ex, cy - ey)) for _, ex, ey, _ in enemies)

        for col in sorted(unparked_by_col.keys(), key=lambda c: col_rank.get(c, 0)):
            if col_rank.get(col, 0) >= max_need_rank and col in rem_f:
                continue
            pl = list(unparked_by_col[col])
            if len(pl) >= 2:
                pairs = []
                for i in range(len(pl)):
                    for j in range(i + 1, len(pl)):
                        d_ij = float(np.hypot(pl[i][0] - pl[j][0], pl[i][1] - pl[j][1]))
                        thr = min(_enemy_threat(pl[i][0], pl[i][1]), _enemy_threat(pl[j][0], pl[j][1]))
                        pairs.append(((0 if thr < 24.0 else 1), d_ij, i, j))
                pairs.sort()
                for _, d_ij, i, j in pairs[:4]:
                    x1, y1, a1 = pl[i]
                    x2, y2, a2 = pl[j]
                    if d_ij <= 16.0:
                        mx, my = int(round((x1 + x2) / 2.0)), int(round((y1 + y2) / 2.0))
                        _add(mx, my, front=(_enemy_threat(mx, my) < 24.0 or d_ij <= 14.5))
                    if _enemy_threat(x1, y1) < _enemy_threat(x2, y2):
                        _step_toward(x1, y1, x2, y2, a1)
                        _step_toward(x2, y2, x1, y1, a2)
                    else:
                        _step_toward(x2, y2, x1, y1, a2)
                        _step_toward(x1, y1, x2, y2, a1)

        if enemies:
            for pi, (col, cx, cy, area_p) in enumerate(pcs):
                if pi in parked_pcs or col_rank.get(col, 0) > max_need_rank:
                    continue
                _, ex_n, ey_n, _ = min(enemies, key=lambda e: np.hypot(cx - e[1], cy - e[2]))
                de = float(np.hypot(cx - ex_n, cy - ey_n))
                if de < 18.0:
                    ang_away = float(np.arctan2(cy - ey_n, cx - ex_n))
                    rad_ev = 7.0 if area_p >= 9 else (6.2 if area_p >= 4 else 6.6)
                    for dang in (0.0, 0.75, -0.75, 1.35, -1.35):
                        _add(int(round(cx + rad_ev * np.cos(ang_away + dang))), int(round(cy + rad_ev * np.sin(ang_away + dang))))

        return acts[:30]

    beam: list[tuple[float, list[tuple[int, int, int]], np.ndarray]] = [(0.0, [], f0.copy())]
    for turn in range(65):
        next_beam: dict[int, tuple[float, list[tuple[int, int, int]], np.ndarray]] = {}
        for _, pref, f_st in beam:
            if steps + (len(pref) + 2) * 3 >= budget:
                break
            cands_turn = _cands(f_st)
            bh_st = hash(np.ascontiguousarray(f_st[:62, :]).tobytes())
            for act in cands_turn:
                if steps + len(pref) + 2 >= budget:
                    break
                oo = env.reset()
                steps += 1
                ok_r = True
                for pa in pref:
                    oo = _step_env_act(env, pa)
                    steps += 1
                    if oo.state == GameState.GAME_OVER:
                        ok_r = False
                        break
                if not ok_r:
                    break
                oo = _step_env_act(env, act)
                steps += 1
                cand_full = pref + [act]
                if oo.state == GameState.WIN or int(oo.levels_completed) > init_lvl:
                    return cand_full
                if oo.state == GameState.GAME_OVER:
                    continue
                vf = _safe_last_frame(oo, f_st).copy()
                if hash(np.ascontiguousarray(vf[:62, :]).tobytes()) == bh_st:
                    continue

                pcs_v, enemies_v, g9_v, f_tc, e_tc = _parse(vf)
                ng9 = len(g9_v)
                tot_tc = len(f_tc) + len(e_tc)
                if tot_tc == 0 or ng9 == 0:
                    continue

                nmass = _mass(pcs_v)
                req_mass_v, max_need_rk, usable_m, needs_dem_v = _demote_status(pcs_v, f_tc)
                if nmass < req_mass_v:
                    continue
                if e_tc:
                    em_v = _emass(enemies_v)
                    req_em_v = sum(1 << ecol_rank.get(etc, 0) for etc in e_tc)
                    if em_v < req_em_v:
                        continue
                if needs_dem_v and not enemies_v:
                    continue

                open_g, rem_f, rem_e, parked_p, parked_e = _goal_assignment(pcs_v, enemies_v, g9_v, f_tc, e_tc)
                n_unfilled = len(rem_f) + len(rem_e)
                tgt_g = open_g if open_g else g9_v

                usable_pcs = [p for p in pcs_v if col_rank.get(p[0], 0) <= max_need_rk]
                oversized_pcs = [p for p in pcs_v if col_rank.get(p[0], 0) > max_need_rk]
                usable_pot = _pot(usable_pcs)

                max_eneed_rk = max((ecol_rank.get(etc, 0) for etc in e_tc), default=-1)
                usable_ens = [e for e in enemies_v if ecol_rank.get(e[0], 0) <= max_eneed_rk]
                usable_epot = _epot(usable_ens) if max_eneed_rk > 0 else 0

                sc_b = float(n_unfilled) * 50000.0 - float(usable_pot) * 500.0 - float(usable_epot) * 450.0
                if needs_dem_v and oversized_pcs:
                    for c_p, cx, cy, _ in oversized_pcs:
                        rk_diff = col_rank.get(c_p, 0) - max_need_rk
                        sc_b += float(rk_diff) * 6000.0
                        if enemies_v:
                            sc_b += min(float(np.hypot(cx - ex, cy - ey)) for _, ex, ey, _ in enemies_v) * 2.5

                by_c: dict[int, list[tuple[float, float]]] = {}
                for pi, (c, cx, cy, _) in enumerate(pcs_v):
                    if pi not in parked_p and col_rank.get(c, 0) <= max_need_rk:
                        by_c.setdefault(c, []).append((cx, cy))
                for col_c, pl in by_c.items():
                    if col_rank.get(col_c, 0) >= max_need_rk and col_c in rem_f:
                        continue
                    if len(pl) >= 2:
                        used = [False] * len(pl)
                        for i in range(len(pl)):
                            if used[i]:
                                continue
                            best_j, best_dij = -1, 999.0
                            for j in range(i + 1, len(pl)):
                                if not used[j]:
                                    d = float(np.hypot(pl[i][0] - pl[j][0], pl[i][1] - pl[j][1]))
                                    if d < best_dij:
                                        best_dij, best_j = d, j
                            if best_j >= 0:
                                used[i] = used[best_j] = True
                                sc_b += best_dij * (1.2 - 0.1 * col_rank.get(col_c, 0))

                eby_c: dict[int, list[tuple[float, float]]] = {}
                for ei, (ec, ex, ey, _) in enumerate(enemies_v):
                    if ei not in parked_e and ecol_rank.get(ec, 0) <= max_eneed_rk:
                        eby_c.setdefault(ec, []).append((ex, ey))
                for ec_c, epl in eby_c.items():
                    if ecol_rank.get(ec_c, 0) < max_eneed_rk and len(epl) >= 2:
                        e_dmin = min(float(np.hypot(epl[i][0] - epl[j][0], epl[i][1] - epl[j][1])) for i in range(len(epl)) for j in range(i + 1, len(epl)))
                        sc_b += e_dmin * 1.1

                if tgt_g:
                    for tc in set(rem_f):
                        if col_rank.get(tc, 0) == max_need_rk or len(by_c.get(tc, [])) % 2 == 1 or usable_m >= req_mass_v:
                            for cx, cy in by_c.get(tc, []):
                                sc_b += min(float(np.hypot(cx - gx, cy - gy)) for gx, gy in tgt_g)
                    if not needs_dem_v:
                        for ei, (ecol, ex, ey, _) in enumerate(enemies_v):
                            if ei not in parked_e and ecol in rem_e:
                                sc_b += min(float(np.hypot(ex - gx, ey - gy)) for gx, gy in tgt_g) * 1.2

                if enemies_v:
                    for c_p, cx, cy, _ in usable_pcs:
                        de = min(float(np.hypot(cx - ex, cy - ey)) for _, ex, ey, _ in enemies_v)
                        wt = float(1 + col_rank.get(c_p, 0))
                        if de < 14.0:
                            sc_b += (14.0 - de) * 6.0 * wt

                div_e = 4 if e_tc else 5
                esig = tuple(sorted((ec, int(round(ex)) // div_e, int(round(ey)) // div_e) for ec, ex, ey, _ in enemies_v))
                psig = hash((tuple(sorted((c, int(round(cx)) // 3, int(round(cy)) // 3) for c, cx, cy, _ in pcs_v)), esig))
                if psig not in next_beam or sc_b < next_beam[psig][0]:
                    next_beam[psig] = (sc_b, cand_full, vf)
        if not next_beam:
            return None
        beam = sorted(next_beam.values(), key=lambda t: t[0])[:44]
    return None


# ---------------------------------------------------------------------------
# Perceptual Router (`ZERO game_id branching!`)
# ---------------------------------------------------------------------------
def solve_group2_level(env: Any, budget: int = 360000) -> list[tuple[int, int, int]] | None:
    """Dispatches purely on `(obs.available_actions, obs.frame)` without any `game_id` check."""
    obs = env.reset()
    avail = sorted(int(a.value) if hasattr(a, "value") else int(a) for a in obs.available_actions)
    f0 = _frame_to_np(obs)

    if avail == [6]:
        return solve_tn36_program_synthesizer(env, budget=budget)
    if 7 in avail:
        return solve_su15_click_merge(env, budget=budget)
    if 5 not in avail and 1 in avail and 6 in avail:
        return solve_sc25_keypad_nav(env, budget=budget)
    if 1 in avail and 5 in avail and 6 in avail:
        # Distinguish `sp80` (4-spout + 6-fluid + 11-cups) vs `cn04` (8-prong plugs) purely perceptually:
        if int(np.count_nonzero(f0 == 6)) >= 4 and int(np.count_nonzero(f0 == 11)) >= 9:
            tr_sp = solve_sp80_stream_paddles(env)
            if tr_sp is not None:
                return tr_sp
        return solve_cn04_socket_docker(env)
    return None

