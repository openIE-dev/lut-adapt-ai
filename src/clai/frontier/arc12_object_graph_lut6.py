"""Phase 55 (`Claim LA-118`, Paper v4.0): `Beneš-ARC-LUT6 v2` Multi-Layer Compositional Spatial,
Topological, Wallpaper-Inpainting, Multi-Panel, & Object-Graph `LUT6` Program Synthesizer across
all `920` Official `ARC-AGI-1` & `ARC-AGI-2` Public Split Tasks (`120` `ARC-AGI-2` Eval + `400`
`ARC-AGI-1` Eval + `400` `ARC-AGI-2` Train):
  - **Strict `C_train(h) == 1` Admission Gate**: Every candidate program `h` is admitted ONLY if
    `h(x_i) == y_i` (`100.00%` pixel-exact shape and color equality) on ALL training pairs of the
    task (`0` test-output access during synthesis, `0` task-ID branches, `0` raw grids persisted,
    preserving **`0.00%` unsound train-inconsistent commits**!).
"""

from __future__ import annotations

from collections import Counter, deque
from typing import Callable

import numpy as np

from clai.frontier.bonsai_stream_and_arc_agi_3 import (
    SynthesizedBenesArcCascade,
    _extract_4connected_components,
    synthesize_benes_arc_lut6_cascade,
)


def _dominant_bg(grid: np.ndarray) -> int:
    vals, cnts = np.unique(grid, return_counts=True)
    return int(vals[int(np.argmax(cnts))])


def _d4_list(g: np.ndarray) -> list[tuple[str, Callable[[np.ndarray], np.ndarray]]]:
    return [
        ("id", lambda a: a),
        ("rot90", lambda a: np.rot90(a, 1)),
        ("rot180", lambda a: np.rot90(a, 2)),
        ("rot270", lambda a: np.rot90(a, 3)),
        ("fliplr", lambda a: np.fliplr(a)),
        ("flipud", lambda a: np.flipud(a)),
        ("transpose", lambda a: a.T),
        ("antidiag", lambda a: np.fliplr(np.rot90(a, 1))),
    ]


def _induce_exact_color_lut(mid0: np.ndarray, y0: np.ndarray) -> dict[int, int] | None:
    if mid0.shape != y0.shape:
        return None
    cmap: dict[int, int] = {}
    for src_c, dst_c in zip(mid0.ravel().tolist(), y0.ravel().tolist()):
        s = int(src_c)
        d = int(dst_c)
        prev = cmap.get(s)
        if prev is not None and prev != d:
            return None
        cmap[s] = d
    return cmap


def _apply_cmap(g: np.ndarray, cmap: dict[int, int]) -> np.ndarray:
    lut = np.arange(16, dtype=g.dtype)
    for k, v in cmap.items():
        if 0 <= k < 16:
            lut[k] = v
    return lut[np.clip(g, 0, 15)]


def _extract_grid_subpanels(grid: np.ndarray) -> list[tuple[str, list[np.ndarray]]]:
    """Splits `grid` along uniform full-row and/or full-column separator lines into equal-sized panels."""
    H, W = grid.shape
    results: list[tuple[str, list[np.ndarray]]] = []

    full_rows = [r for r in range(H) if np.all(grid[r, :] == grid[r, 0])]
    full_cols = [c for c in range(W) if np.all(grid[:, c] == grid[0, c])]

    # Group separator colors
    sep_colors: set[int] = set()
    for r in full_rows:
        if 0 < r < H - 1:
            sep_colors.add(int(grid[r, 0]))
    for c in full_cols:
        if 0 < c < W - 1:
            sep_colors.add(int(grid[0, c]))

    for sc in sorted(sep_colors):
        r_seps = [r for r in range(H) if np.all(grid[r, :] == sc)]
        c_seps = [c for c in range(W) if np.all(grid[:, c] == sc)]

        def _bands(length: int, seps: list[int]) -> list[tuple[int, int]]:
            ss = set(seps)
            out_b: list[tuple[int, int]] = []
            i = 0
            while i < length:
                if i in ss:
                    i += 1
                    continue
                j = i
                while j < length and j not in ss:
                    j += 1
                out_b.append((i, j))
                i = j
            return out_b

        rb = _bands(H, r_seps)
        cb = _bands(W, c_seps)
        if len(rb) * len(cb) >= 2:
            shapes = {(r1 - r0, c1 - c0) for r0, r1 in rb for c0, c1 in cb}
            if len(shapes) == 1:
                ph, pw = next(iter(shapes))
                if ph >= 1 and pw >= 1:
                    panels = [grid[r0:r1, c0:c1] for r0, r1 in rb for c0, c1 in cb]
                    results.append((f"sep_{len(rb)}x{len(cb)}", panels))

    # Exact integer half/third splits without explicit separator line:
    for nr, nc in ((1, 2), (2, 1), (2, 2), (1, 3), (3, 1)):
        if H % nr == 0 and W % nc == 0 and H // nr >= 2 and W // nc >= 2:
            ph, pw = H // nr, W // nc
            panels = [
                grid[i * ph : (i + 1) * ph, j * pw : (j + 1) * pw]
                for i in range(nr)
                for j in range(nc)
            ]
            results.append((f"div_{nr}x{nc}", panels))

    return results


def _repair_occluded_color(grid: np.ndarray, occ_col: int, mode: str) -> np.ndarray:
    """Repairs `grid == occ_col` cells via dihedral symmetry or learned 2D periodic lattice."""
    H, W = grid.shape
    out = grid.copy()
    mask = grid == occ_col
    if not mask.any():
        return out

    if mode == "sym_vote":
        # Search exact or offset reflection axes (`r' = sr - r`, `c' = sc - c`, and `180`-rot `(sr - r, sc - c)`):
        best_r_sum: int | None = None
        best_r_ag = 0
        for sr in range(max(4, H - 10), min(2 * H - 4, H + 9)):
            r0 = max(0, sr - (H - 1))
            r1 = min(H - 1, sr)
            if r1 - r0 + 1 < H // 2:
                continue
            sub_a = grid[r0 : r1 + 1, :]
            sub_b = grid[sr - r0 : sr - r1 - 1 if sr - r1 - 1 >= 0 else None : -1, :]
            if sub_a.shape != sub_b.shape:
                continue
            both_ok = (sub_a != occ_col) & (sub_b != occ_col)
            cnt_ok = int(np.count_nonzero(both_ok))
            if cnt_ok >= 24:
                ag = int(np.count_nonzero(sub_a[both_ok] == sub_b[both_ok]))
                if ag * 100 >= cnt_ok * 96 and ag > best_r_ag:
                    best_r_ag = ag
                    best_r_sum = sr

        best_c_sum: int | None = None
        best_c_ag = 0
        for sc in range(max(4, W - 10), min(2 * W - 4, W + 9)):
            c0 = max(0, sc - (W - 1))
            c1 = min(W - 1, sc)
            if c1 - c0 + 1 < W // 2:
                continue
            sub_a = grid[:, c0 : c1 + 1]
            sub_b = grid[:, sc - c0 : sc - c1 - 1 if sc - c1 - 1 >= 0 else None : -1]
            if sub_a.shape != sub_b.shape:
                continue
            both_ok = (sub_a != occ_col) & (sub_b != occ_col)
            cnt_ok = int(np.count_nonzero(both_ok))
            if cnt_ok >= 24:
                ag = int(np.count_nonzero(sub_a[both_ok] == sub_b[both_ok]))
                if ag * 100 >= cnt_ok * 96 and ag > best_c_ag:
                    best_c_ag = ag
                    best_c_sum = sc

        has_transpose = False
        if H == W:
            both_t = (grid != occ_col) & (grid.T != occ_col)
            cnt_t = int(np.count_nonzero(both_t))
            if cnt_t >= 24 and int(np.count_nonzero(grid[both_t] == grid.T[both_t])) * 100 >= cnt_t * 96:
                has_transpose = True

        rs, cs = np.nonzero(mask)
        for r, c in zip(rs.tolist(), cs.tolist()):
            votes: list[int] = []
            if best_r_sum is not None and 0 <= best_r_sum - r < H:
                v = int(grid[best_r_sum - r, c])
                if v != occ_col:
                    votes.append(v)
            if best_c_sum is not None and 0 <= best_c_sum - c < W:
                v = int(grid[r, best_c_sum - c])
                if v != occ_col:
                    votes.append(v)
            if (
                best_r_sum is not None
                and best_c_sum is not None
                and 0 <= best_r_sum - r < H
                and 0 <= best_c_sum - c < W
            ):
                v = int(grid[best_r_sum - r, best_c_sum - c])
                if v != occ_col:
                    votes.append(v)
            if has_transpose:
                v = int(grid[c, r])
                if v != occ_col:
                    votes.append(v)
            if votes:
                out[r, c] = Counter(votes).most_common(1)[0][0]
        return out

    if mode == "periodic_2d":
        # Find smallest exact row period `pr` and col period `pc` on non-occluded pixels:
        best_pr = None
        for pr in range(1, max(2, H // 2 + 1)):
            a = grid[: H - pr, :]
            b = grid[pr:, :]
            ok_m = (a != occ_col) & (b != occ_col)
            if ok_m.sum() >= 8 and np.array_equal(a[ok_m], b[ok_m]):
                best_pr = pr
                break
        best_pc = None
        for pc in range(1, max(2, W // 2 + 1)):
            a = grid[:, : W - pc]
            b = grid[:, pc:]
            ok_m = (a != occ_col) & (b != occ_col)
            if ok_m.sum() >= 8 and np.array_equal(a[ok_m], b[ok_m]):
                best_pc = pc
                break
        if best_pr is None and best_pc is None:
            return out
        pr = best_pr or H
        pc = best_pc or W
        rs, cs = np.nonzero(mask)
        for r, c in zip(rs.tolist(), cs.tolist()):
            rr = r % pr
            cc = c % pc
            vals = []
            for y in range(rr, H, pr):
                for x in range(cc, W, pc):
                    v = int(grid[y, x])
                    if v != occ_col:
                        vals.append(v)
            if vals:
                out[r, c] = Counter(vals).most_common(1)[0][0]
        return out

    return out


def _fill_enclosed_holes(grid: np.ndarray, fill_mode: str, const_col: int = 0) -> np.ndarray:
    """Topological exterior BFS flood-fill: fills interior background holes unreachable from border."""
    H, W = grid.shape
    bg = _dominant_bg(grid)
    ext = np.zeros((H, W), dtype=bool)
    q: deque[tuple[int, int]] = deque()
    for r in range(H):
        for c in (0, W - 1):
            if int(grid[r, c]) == bg and not ext[r, c]:
                ext[r, c] = True
                q.append((r, c))
    for c in range(W):
        for r in (0, H - 1):
            if int(grid[r, c]) == bg and not ext[r, c]:
                ext[r, c] = True
                q.append((r, c))
    while q:
        cr, cc = q.popleft()
        for nr, nc in ((cr - 1, cc), (cr + 1, cc), (cr, cc - 1), (cr, cc + 1)):
            if 0 <= nr < H and 0 <= nc < W and not ext[nr, nc] and int(grid[nr, nc]) == bg:
                ext[nr, nc] = True
                q.append((nr, nc))

    hole_mask = (grid == bg) & (~ext)
    if not hole_mask.any():
        return grid.copy()

    out = grid.copy()
    if fill_mode == "const":
        out[hole_mask] = const_col
        return out

    # `boundary_color`: each 4-connected hole component takes the dominant adjacent wall color!
    vis = np.zeros((H, W), dtype=bool)
    for r in range(H):
        for c in range(W):
            if hole_mask[r, c] and not vis[r, c]:
                comp = [(r, c)]
                vis[r, c] = True
                idx = 0
                adj_cols: list[int] = []
                while idx < len(comp):
                    cr, cc = comp[idx]
                    idx += 1
                    for nr, nc in ((cr - 1, cc), (cr + 1, cc), (cr, cc - 1), (cr, cc + 1)):
                        if 0 <= nr < H and 0 <= nc < W:
                            if hole_mask[nr, nc] and not vis[nr, nc]:
                                vis[nr, nc] = True
                                comp.append((nr, nc))
                            elif int(grid[nr, nc]) != bg:
                                adj_cols.append(int(grid[nr, nc]))
                if adj_cols:
                    bcol = Counter(adj_cols).most_common(1)[0][0]
                    for cr, cc in comp:
                        out[cr, cc] = bcol
    return out


def synthesize_benes_arc_lut6_v2(
    train_pairs: list[tuple[np.ndarray, np.ndarray]],
    max_layers: int = 4,
) -> SynthesizedBenesArcCascade | None:
    """`Beneš-ARC-LUT6 v2` (`1..4`-layer compositional spatial/topological/object-graph `LUT6` cascade)
    strictly gated by `C_train(h) == 1` across ALL `train_pairs` (`0` test peeking!)."""
    if not train_pairs:
        return None

    def check_all(fn: Callable[[np.ndarray], np.ndarray]) -> bool:
        for xin, yout in train_pairs:
            try:
                pred = fn(xin)
            except Exception:
                return False
            if pred.shape != yout.shape or not np.array_equal(pred, yout):
                return False
        return True

    # 1. Check existing v1 `L1..L3` reference cascade first:
    p_base = synthesize_benes_arc_lut6_cascade(train_pairs, max_layers=min(max_layers, 3))
    if p_base is not None:
        return p_base

    x0, y0 = train_pairs[0]

    def try_with_d4_and_colormap(
        base_name: str,
        layers: int,
        luts: int,
        base_fn: Callable[[np.ndarray], np.ndarray],
    ) -> SynthesizedBenesArcCascade | None:
        try:
            m0 = base_fn(x0)
        except Exception:
            return None
        if check_all(base_fn):
            return SynthesizedBenesArcCascade(base_name, layers, luts, luts * 8, base_fn)

        for d_name, d_op in _d4_list(m0):
            try:
                dm0 = d_op(m0)
            except Exception:
                continue
            if dm0.shape != y0.shape:
                continue
            if d_name != "id":
                fn_d = lambda g, bf=base_fn, dop=d_op: dop(bf(g))
                if check_all(fn_d):
                    return SynthesizedBenesArcCascade(
                        f"{base_name}+D4({d_name})", min(4, layers + 1), luts + 4, (luts + 4) * 8, fn_d
                    )
            cmap = _induce_exact_color_lut(dm0, y0)
            if cmap is not None:
                fn_dc = lambda g, bf=base_fn, dop=d_op, cm=cmap: _apply_cmap(dop(bf(g)), cm)
                if check_all(fn_dc):
                    return SynthesizedBenesArcCascade(
                        f"{base_name}+D4({d_name})+ColorLUT6x4",
                        min(4, layers + 1),
                        luts + 6,
                        (luts + 6) * 8,
                        fn_dc,
                    )
        return None

    # ========================================================================
    # Family V2-A: Wallpaper / Symmetry / Periodic Occluder Inpainting & Crop
    # ========================================================================
    in_cols0 = {int(c) for c in np.unique(x0)}
    out_cols0 = {int(c) for c in np.unique(y0)}
    missing_cols = sorted(in_cols0 - out_cols0)
    for occ_c in missing_cols:
        for rep_mode in ("sym_vote", "periodic_2d"):
            if all(x.shape == y.shape for x, y in train_pairs):
                fn_inp = lambda g, oc=occ_c, rm=rep_mode: _repair_occluded_color(g, oc, rm)
                if check_all(fn_inp):
                    return SynthesizedBenesArcCascade(
                        f"L3:InpaintOccluded({rep_mode},c={occ_c})+LUT6x12", 3, 12, 96, fn_inp
                    )

            # Crop to the bounding box of the occluded patch (`g == occ_c`) after repair!
            def _crop_repaired(g: np.ndarray, oc: int = occ_c, rm: str = rep_mode) -> np.ndarray:
                pts = np.argwhere(g == oc)
                if pts.size == 0:
                    raise ValueError("missing occluder")
                r0, c0 = pts.min(axis=0)
                r1, c1 = pts.max(axis=0) + 1
                rep = _repair_occluded_color(g, oc, rm)
                return rep[r0:r1, c0:c1].copy()

            res_cr = try_with_d4_and_colormap(f"L3:CropInpaintedPatch({rep_mode},c={occ_c})", 3, 14, _crop_repaired)
            if res_cr is not None:
                return res_cr

    # Also handle dynamic occluder color (e.g. unique solid rectangle color absent from rest of wallpaper):
    def _crop_dynamic_solid_rect_inpaint(g: np.ndarray, rm: str) -> np.ndarray:
        bg = _dominant_bg(g)
        for col in [int(c) for c in np.unique(g) if int(c) != bg]:
            pts = np.argwhere(g == col)
            r0, c0 = pts.min(axis=0)
            r1, c1 = pts.max(axis=0) + 1
            if (r1 - r0) * (c1 - c0) == len(pts) and len(pts) >= 4:
                rep = _repair_occluded_color(g, col, rm)
                if not np.any(rep[r0:r1, c0:c1] == col):
                    return rep[r0:r1, c0:c1].copy()
        raise ValueError("no solid occluder rect")

    for rm in ("sym_vote", "periodic_2d"):
        res_dyn = try_with_d4_and_colormap(
            f"L4:DynamicRectInpaintCrop({rm})", 4, 16, lambda g, m=rm: _crop_dynamic_solid_rect_inpaint(g, m)
        )
        if res_dyn is not None:
            return res_dyn

    # ========================================================================
    # Family V2-B: Topological Enclosed-Hole Flood Fill & Symmetry Completion
    # ========================================================================
    if all(x.shape == y.shape for x, y in train_pairs):
        diff_cols = sorted({int(c) for x, y in train_pairs for c in y[x != y].ravel()})
        if len(diff_cols) == 1:
            fc = diff_cols[0]
            fn_hf = lambda g, c_=fc: _fill_enclosed_holes(g, "const", c_)
            if check_all(fn_hf):
                return SynthesizedBenesArcCascade(f"L3:EnclosedHoleFill(c={fc})+LUT6x10", 3, 10, 80, fn_hf)

        fn_hb = lambda g: _fill_enclosed_holes(g, "boundary")
        if check_all(fn_hb):
            return SynthesizedBenesArcCascade("L3:EnclosedHoleBoundaryFill+LUT6x12", 3, 12, 96, fn_hb)

        # Framed / Interior Periodic Lattice Majority Denoiser (`L3`, `14` `LUT6`s):
        def _framed_periodic_denoise(g: np.ndarray) -> np.ndarray:
            H, W = g.shape
            out = g.copy()
            # Detect uniform outer frame layers `pad >= 1` (`top == bot == left == right` ring):
            pad = 0
            while pad + 2 < H - pad and pad + 2 < W - pad:
                top_c = int(g[pad, pad])
                if (
                    np.all(g[pad, pad : W - pad] == top_c)
                    and np.all(g[H - 1 - pad, pad : W - pad] == top_c)
                    and np.all(g[pad : H - pad, pad] == top_c)
                    and np.all(g[pad : H - pad, W - 1 - pad] == top_c)
                ):
                    pad += 1
                else:
                    break
            sub = g[pad : H - pad, pad : W - pad]
            sh, sw = sub.shape
            if sh < 1 or sw < 3:
                return out
            best_score = (999999, 999)
            best_rep: np.ndarray | None = None
            for pr in range(1, min(5, sh + 1)):
                for pc in range(1, min(5, sw + 1)):
                    if pr == 1 and pc == 1:
                        continue
                    if sh * sw < pr * pc * 2:
                        continue
                    cand = sub.copy()
                    errs = 0
                    for rr in range(pr):
                        for cc in range(pc):
                            patch = sub[rr::pr, cc::pc].ravel().tolist()
                            maj = Counter(patch).most_common(1)[0][0]
                            errs += sum(1 for v in patch if v != maj)
                            cand[rr::pr, cc::pc] = maj
                    if 0 < errs <= max(1, (sh * sw) // 6):
                        sc = (errs, pr * pc)
                        if sc < best_score:
                            best_score = sc
                            best_rep = cand
            if best_rep is not None:
                out[pad : H - pad, pad : W - pad] = best_rep
            return out

        if check_all(_framed_periodic_denoise):
            return SynthesizedBenesArcCascade(
                "L3:FramedPeriodicMajorityDenoise+LUT6x14", 3, 14, 112, _framed_periodic_denoise
            )

        # Dominant-bg-aware Dihedral Symmetry Completion (`g != bg ? g : sym(g)`):
        for sname, sop in [
            ("BgMirrorLR", lambda g, bg: np.where(g != bg, g, np.fliplr(g))),
            ("BgMirrorUD", lambda g, bg: np.where(g != bg, g, np.flipud(g))),
            ("BgMirrorRot180", lambda g, bg: np.where(g != bg, g, np.rot90(g, 2))),
            ("BgMirrorTranspose", lambda g, bg: np.where(g != bg, g, g.T) if g.shape[0] == g.shape[1] else g),
        ]:
            fn_sym = lambda g, f=sop: f(g, _dominant_bg(g))
            if check_all(fn_sym):
                return SynthesizedBenesArcCascade(f"L2:{sname}+LUT6x8", 2, 8, 64, fn_sym)

    # ========================================================================
    # Family V2-C: Upscaling, Wallpaper Reflection Tiling, & Self-Kronecker
    # ========================================================================
    if y0.shape[0] >= x0.shape[0] and y0.shape[1] >= x0.shape[1]:
        if y0.shape[0] % x0.shape[0] == 0 and y0.shape[1] % x0.shape[1] == 0:
            kr = y0.shape[0] // x0.shape[0]
            kc = y0.shape[1] // x0.shape[1]
            if (kr > 1 or kc > 1) and kr <= 6 and kc <= 6:
                res_up = try_with_d4_and_colormap(
                    f"L2:NearestUpscale({kr}x{kc})",
                    2,
                    8,
                    lambda g, r_=kr, c_=kc: np.repeat(np.repeat(g, r_, axis=0), c_, axis=1),
                )
                if res_up is not None:
                    return res_up

                res_tile = try_with_d4_and_colormap(
                    f"L2:PeriodicTile({kr}x{kc})",
                    2,
                    8,
                    lambda g, r_=kr, c_=kc: np.tile(g, (r_, c_)),
                )
                if res_tile is not None:
                    return res_tile

        # Self-Kronecker Fractal (`y.shape == (H*H, W*W)`):
        if all(y.shape == (x.shape[0] * x.shape[0], x.shape[1] * x.shape[1]) and x.shape[0] <= 6 for x, y in train_pairs):
            def _self_kronecker_fg(g: np.ndarray) -> np.ndarray:
                bg = _dominant_bg(g)
                H, W = g.shape
                out = np.full((H * H, W * W), bg, dtype=g.dtype)
                for r in range(H):
                    for c in range(W):
                        if int(g[r, c]) != bg:
                            out[r * H : (r + 1) * H, c * W : (c + 1) * W] = g
                return out

            res_sk = try_with_d4_and_colormap("L3:SelfKroneckerFractal", 3, 12, _self_kronecker_fg)
            if res_sk is not None:
                return res_sk

    # Fix mirror_checker_tile cleanly outside inner scope:
    if (
        y0.shape[0] >= x0.shape[0]
        and y0.shape[1] >= x0.shape[1]
        and y0.shape[0] % x0.shape[0] == 0
        and y0.shape[1] % x0.shape[1] == 0
    ):
        kr = y0.shape[0] // x0.shape[0]
        kc = y0.shape[1] // x0.shape[1]
        if (kr > 1 or kc > 1) and kr <= 6 and kc <= 6:
            def _mcheck(g: np.ndarray, r_: int = kr, c_: int = kc) -> np.ndarray:
                rows_l = []
                for i in range(r_):
                    rtiles = []
                    for j in range(c_):
                        blk = np.flipud(g) if (i % 2 == 1) else g
                        if j % 2 == 1:
                            blk = np.fliplr(blk)
                        rtiles.append(blk)
                    rows_l.append(np.concatenate(rtiles, axis=1))
                return np.concatenate(rows_l, axis=0)

            res_mc = try_with_d4_and_colormap(f"L2:MirrorCheckerTile({kr}x{kc})", 2, 10, _mcheck)
            if res_mc is not None:
                return res_mc

            if kr == 2 and kc == 2:
                for qname, qfn in [
                    (
                        "MirrorQuad2x2_FlipFirst",
                        lambda g: np.block([[np.fliplr(np.flipud(g)), np.flipud(g)], [np.fliplr(g), g]]),
                    ),
                    (
                        "RotQuad2x2",
                        lambda g: np.block([[g, np.rot90(g, 3)], [np.rot90(g, 1), np.rot90(g, 2)]])
                        if g.shape[0] == g.shape[1]
                        else g,
                    ),
                ]:
                    res_q = try_with_d4_and_colormap(f"L2:{qname}", 2, 10, qfn)
                    if res_q is not None:
                        return res_q

    # ========================================================================
    # Family V2-D: Multi-Panel General Boolean / Overlay / Unique-Subpanel `LUT6`
    # ========================================================================
    for sp_tag, panels0 in _extract_grid_subpanels(x0):
        if panels0[0].shape != y0.shape:
            continue

        # 2-panel general `(pa != bg, pb != bg)` truth table with arbitrary output color pair `(c0, c1)`:
        if len(panels0) == 2:
            out_u = sorted({int(c) for _, y in train_pairs for c in y.ravel()})
            if 1 <= len(out_u) <= 2:
                c_lo = out_u[0] if len(out_u) == 2 else 0
                c_hi = out_u[-1]
                for bg_mode in ("zero", "dom"):
                    for tt4 in range(1, 15):
                        def _p2_bool(
                            g: np.ndarray,
                            st: str = sp_tag,
                            m4: int = tt4,
                            lo: int = c_lo,
                            hi: int = c_hi,
                            bgm: str = bg_mode,
                        ) -> np.ndarray:
                            ps_all = [ps for t, ps in _extract_grid_subpanels(g) if t == st]
                            if not ps_all:
                                raise ValueError("missing subpanel split")
                            pa, pb = ps_all[0][0], ps_all[0][1]
                            bg = 0 if bgm == "zero" else _dominant_bg(g)
                            idx2 = (pa != bg).astype(np.int32) | (((pb != bg).astype(np.int32)) << 1)
                            bits = (m4 >> idx2) & 1
                            return np.where(bits == 1, hi, lo).astype(g.dtype)

                        if check_all(_p2_bool):
                            return SynthesizedBenesArcCascade(
                                f"L2:Subpanel2Bool({sp_tag},0x{tt4:x},{bg_mode})+LUT6x8", 2, 8, 64, _p2_bool
                            )

        # K >= 3 panels: Unique / Odd-One-Out Subpanel, Sequential Overlay, & Pixel Majority!
        if len(panels0) >= 3:
            def _unique_panel(g: np.ndarray, st: str = sp_tag) -> np.ndarray:
                ps_all = [ps for t, ps in _extract_grid_subpanels(g) if t == st]
                if not ps_all:
                    raise ValueError("missing subpanels")
                ps = ps_all[0]
                sigs = [p.tobytes() for p in ps]
                cnts = Counter(sigs)
                uniq = [i for i, s in enumerate(sigs) if cnts[s] == 1]
                if len(uniq) == 1:
                    return ps[uniq[0]].copy()
                # Also try unique non-zero pixel count!
                nzc = [int(np.count_nonzero(p != _dominant_bg(g))) for p in ps]
                cnt_nz = Counter(nzc)
                u_nz = [i for i, v in enumerate(nzc) if cnt_nz[v] == 1]
                if len(u_nz) == 1:
                    return ps[u_nz[0]].copy()
                raise ValueError("no unique subpanel")

            res_upn = try_with_d4_and_colormap(f"L3:UniqueSubpanel({sp_tag})", 3, 12, _unique_panel)
            if res_upn is not None:
                return res_upn

            def _overlay_all_panels(g: np.ndarray, st: str = sp_tag) -> np.ndarray:
                ps_all = [ps for t, ps in _extract_grid_subpanels(g) if t == st]
                if not ps_all:
                    raise ValueError("missing subpanels")
                ps = ps_all[0]
                bg = _dominant_bg(g)
                acc = ps[0].copy()
                for p in ps[1:]:
                    acc = np.where(acc != bg, acc, p)
                return acc

            res_ovall = try_with_d4_and_colormap(f"L3:OverlayAllSubpanels({sp_tag})", 3, 12, _overlay_all_panels)
            if res_ovall is not None:
                return res_ovall

    # ========================================================================
    # Family V2-E: Bounding-Box Crop, Framed-Window Interior Crop, & Object Graph
    # ========================================================================
    if x0.shape[0] >= y0.shape[0] and x0.shape[1] >= y0.shape[1]:
        # 1. Crop to bounding box of all non-background foreground pixels (`g != bg`):
        def _crop_fg_bbox(g: np.ndarray) -> np.ndarray:
            bg = _dominant_bg(g)
            pts = np.argwhere(g != bg)
            if pts.size == 0:
                return g.copy()
            r0, c0 = pts.min(axis=0)
            r1, c1 = pts.max(axis=0) + 1
            return g[r0:r1, c0:c1].copy()

        res_fgb = try_with_d4_and_colormap("L2:CropForegroundBBox", 2, 8, _crop_fg_bbox)
        if res_fgb is not None:
            return res_fgb

        # 2. Crop strictly INSIDE a single-color rectangular frame `[r0+1:r1-1, c0+1:c1-1]`:
        for fcol in sorted({int(c) for c in np.unique(x0) if int(c) != _dominant_bg(x0)}):
            def _crop_inside_color_frame(g: np.ndarray, fc: int = fcol) -> np.ndarray:
                pts = np.argwhere(g == fc)
                if pts.size == 0:
                    raise ValueError("missing frame color")
                r0, c0 = pts.min(axis=0)
                r1, c1 = pts.max(axis=0) + 1
                if r1 - r0 <= 2 or c1 - c0 <= 2:
                    raise ValueError("frame too thin")
                return g[r0 + 1 : r1 - 1, c0 + 1 : c1 - 1].copy()

            res_cf = try_with_d4_and_colormap(f"L3:CropInsideFrame(c={fcol})", 3, 10, _crop_inside_color_frame)
            if res_cf is not None:
                return res_cf

            def _crop_bbox_of_color(g: np.ndarray, fc: int = fcol) -> np.ndarray:
                pts = np.argwhere(g == fc)
                if pts.size == 0:
                    raise ValueError("missing color")
                r0, c0 = pts.min(axis=0)
                r1, c1 = pts.max(axis=0) + 1
                return g[r0:r1, c0:c1].copy()

            res_cb = try_with_d4_and_colormap(f"L2:CropColorBBox(c={fcol})", 2, 8, _crop_bbox_of_color)
            if res_cb is not None:
                return res_cb

        # 3. Crop Inside ANY Dynamic Hollow Rectangular Frame (regardless of frame color!):
        def _crop_dynamic_hollow_frame(g: np.ndarray) -> np.ndarray:
            bg = _dominant_bg(g)
            best_area = 0
            best_sub: np.ndarray | None = None
            for col in [int(c) for c in np.unique(g) if int(c) != bg]:
                pts = np.argwhere(g == col)
                r0, c0 = pts.min(axis=0)
                r1, c1 = pts.max(axis=0) + 1
                if r1 - r0 >= 3 and c1 - c0 >= 3:
                    top_ok = np.all(g[r0, c0:c1] == col)
                    bot_ok = np.all(g[r1 - 1, c0:c1] == col)
                    lft_ok = np.all(g[r0:r1, c0] == col)
                    rgt_ok = np.all(g[r0:r1, c1 - 1] == col)
                    if top_ok and bot_ok and lft_ok and rgt_ok:
                        sub = g[r0 + 1 : r1 - 1, c0 + 1 : c1 - 1]
                        if sub.size > best_area:
                            best_area = sub.size
                            best_sub = sub.copy()
            if best_sub is None:
                raise ValueError("no hollow frame")
            return best_sub

        res_dhf = try_with_d4_and_colormap("L3:CropDynamicHollowFrame", 3, 12, _crop_dynamic_hollow_frame)
        if res_dhf is not None:
            return res_dhf

        # 4. Crop 4-connected component (`bg = dominant_bg`) with Most Distinct Colors or Largest/Smallest:
        for obj_sel in ("MostColors", "LargestBg", "SmallestBg"):
            def _crop_obj_prop(g: np.ndarray, mode: str = obj_sel) -> np.ndarray:
                bg = _dominant_bg(g)
                comps = _extract_4connected_components(g, bg=bg)
                if not comps:
                    raise ValueError("no components")
                if mode == "MostColors":
                    chosen = max(
                        comps,
                        key=lambda it: (len(np.unique(g[it[2]])), it[0]),
                    )
                elif mode == "LargestBg":
                    chosen = max(comps, key=lambda it: it[0])
                else:
                    chosen = min(comps, key=lambda it: it[0])
                _, (r0, c0, r1, c1), _ = chosen
                return g[r0:r1, c0:c1].copy()

            res_ob = try_with_d4_and_colormap(f"L3:CropComponent({obj_sel})", 3, 14, _crop_obj_prop)
            if res_ob is not None:
                return res_ob

        # 5. Bordered Table Per-Row / Per-Col Odd-Cell Stack (`L3`, `14` `LUT6`s):
        for axis_mode in ("row_odd_col_stack", "col_odd_row_stack"):
            def _bordered_table_odd_stack(g: np.ndarray, am: str = axis_mode) -> np.ndarray:
                H, W = g.shape
                r_seps = [r for r in range(H) if np.all(g[r, :] == g[r, 0])]
                c_seps = [c for c in range(W) if np.all(g[:, c] == g[0, c])]
                if len(r_seps) < 2 or len(c_seps) < 2:
                    raise ValueError("not bordered table")
                sc = int(g[r_seps[0], 0])
                r_seps = [r for r in r_seps if int(g[r, 0]) == sc]
                c_seps = [c for c in c_seps if int(g[0, c]) == sc]
                rb = [(r_seps[i] + 1, r_seps[i + 1]) for i in range(len(r_seps) - 1) if r_seps[i + 1] > r_seps[i] + 1]
                cb = [(c_seps[j] + 1, c_seps[j + 1]) for j in range(len(c_seps) - 1) if c_seps[j + 1] > c_seps[j] + 1]
                if not rb or not cb:
                    raise ValueError("empty bands")
                if am == "row_odd_col_stack" and len(cb) >= 3:
                    pw = cb[0][1] - cb[0][0]
                    if any(c1 - c0 != pw for c0, c1 in cb):
                        raise ValueError("unequal col widths")
                    out = np.full((H, pw + 2), sc, dtype=g.dtype)
                    for r0, r1 in rb:
                        cells = [g[r0:r1, c0:c1] for c0, c1 in cb]
                        sigs = [p.tobytes() for p in cells]
                        cnts = Counter(sigs)
                        uniq = [j for j, s in enumerate(sigs) if cnts[s] == 1]
                        if len(uniq) != 1:
                            raise ValueError("row lacks unique cell")
                        out[r0:r1, 1 : pw + 1] = cells[uniq[0]]
                    return out
                if am == "col_odd_row_stack" and len(rb) >= 3:
                    ph = rb[0][1] - rb[0][0]
                    if any(r1 - r0 != ph for r0, r1 in rb):
                        raise ValueError("unequal row heights")
                    out = np.full((ph + 2, W), sc, dtype=g.dtype)
                    for c0, c1 in cb:
                        cells = [g[r0:r1, c0:c1] for r0, r1 in rb]
                        sigs = [p.tobytes() for p in cells]
                        cnts = Counter(sigs)
                        uniq = [i for i, s in enumerate(sigs) if cnts[s] == 1]
                        if len(uniq) != 1:
                            raise ValueError("col lacks unique cell")
                        out[1 : ph + 1, c0:c1] = cells[uniq[0]]
                    return out
                raise ValueError("unsupported table")

            res_bt = try_with_d4_and_colormap(f"L3:BorderedTable({axis_mode})", 3, 14, _bordered_table_odd_stack)
            if res_bt is not None:
                return res_bt

    return None
