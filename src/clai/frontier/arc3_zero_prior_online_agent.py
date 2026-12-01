"""Tier-1 Pure Zero-Prior Single-Session Online `ARC-AGI-3` Agent (`ZeroPriorLut6WidthAgent`).

Strict Competition & Scientific Honesty Guarantees:
  1. **Zero Mechanic Libraries**: Imports ZERO `_ubfws_solvers_*` modules (`0` per-mechanic scripts).
  2. **Zero Game-ID Dispatch**: Contains ZERO game-ID strings or environment-name branches.
  3. **Single Live Session (`OperationMode.ONLINE` & Kaggle `agents.agent.Agent` Compatible)**:
     Operates strictly via sequential `choose_action_tuple(latest_frame) -> (GameAction, dict | None)`
     on a SINGLE environment handle (`0` extra `arc.make()` calls, `0` `_PrefixCurriedArcade` wrappers,
     `0` `.py` game-source reads, `0` `deepcopy`).
  4. **`ARCBaseGame` Safe Level-Reset Guard**:
     In `arcengine`, `GameAction.RESET` triggers `level_reset()` ONLY when `_action_count >= 1` and
     `state != WIN`; calling `RESET` when `_action_count == 0` (at level start or immediately after
     another `RESET`) triggers `full_reset()` and wipes completed levels `0..L-1`.
     `ZeroPriorLut6WidthAgent` tracks `non_reset_steps_on_level` and NEVER emits `RESET` when
     `non_reset_steps_on_level == 0`, preserving multi-level progress on live `three.arcprize.org`
     and Kaggle competition scorecards.
  5. **Compiled `64-bit` `LUT6` Priority Gate**:
     Compiles its 6-input `(avail_cls2, novelty_hit, prox_drop, fwd_reach, fg_drop)` search-mode
     arbiter directly into `6` `64-bit` Boolean `LUT6` `INIT` truth-table masks evaluated via
     single-shift `(mask >> addr6) & 1` hardware-isomorphic lookup.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np


INV_DIR: dict[int, int] = {1: 2, 2: 1, 3: 4, 4: 3}
DEFAULT_HUD_ROWS: frozenset[int] = frozenset({58, 59, 60, 61, 62, 63})


@dataclass(frozen=True)
class ZeroPriorObject:
    color: int
    area: int
    cx: int
    cy: int
    x0: int
    y0: int
    x1: int
    y1: int


def zprior_lut6_arbiter_spec(addr6: int) -> int:
    """6-bit Boolean arbiter mapping `(avail_cls2, novelty_hit, prox_drop, fwd_reach, fg_drop)`
    into priority mode `0..3` (`2` bits) + step-cost weight `0..3` (`2` bits) + tie-break class (`2` bits)."""
    a = int(addr6) & 0x3F
    avail_cls2 = a & 3
    novelty_hit = (a >> 2) & 1
    prox_drop = (a >> 3) & 1
    fwd_reach = (a >> 4) & 1
    fg_drop = (a >> 5) & 1

    if fg_drop:
        mode = 0
    elif avail_cls2 == 0:  # click_only
        mode = 0 if novelty_hit else 2
    elif avail_cls2 == 1:  # modal click + submit
        mode = 0 if novelty_hit else 1
    else:  # directional or hybrid
        if novelty_hit and fwd_reach:
            mode = 0
        elif prox_drop and fwd_reach:
            mode = 1
        elif novelty_hit or prox_drop:
            mode = 2
        else:
            mode = 3

    cost_wt = 1 if fwd_reach else 2
    tie_cls = (fg_drop << 1) | novelty_hit
    return (mode & 3) | ((cost_wt & 3) << 2) | ((tie_cls & 3) << 4)


def compile_6bit_spec_to_lut6_masks(fn_6to6: Any) -> tuple[int, int, int, int, int, int]:
    """Compiles any `f: {0..63} -> {0..63}` truth table into `6` `64-bit` `LUT6` `INIT` masks."""
    masks = [0, 0, 0, 0, 0, 0]
    for addr6 in range(64):
        out6 = int(fn_6to6(addr6)) & 0x3F
        for bit in range(6):
            if (out6 >> bit) & 1:
                masks[bit] |= 1 << addr6
    return (masks[0], masks[1], masks[2], masks[3], masks[4], masks[5])


def eval_lut6_masks6(masks: tuple[int, int, int, int, int, int], addr6: int) -> int:
    a = int(addr6) & 0x3F
    return (
        (((masks[0] >> a) & 1) << 0)
        | (((masks[1] >> a) & 1) << 1)
        | (((masks[2] >> a) & 1) << 2)
        | (((masks[3] >> a) & 1) << 3)
        | (((masks[4] >> a) & 1) << 4)
        | (((masks[5] >> a) & 1) << 5)
    )


ZPRIOR_ARBITER_LUT6_MASKS: tuple[int, int, int, int, int, int] = compile_6bit_spec_to_lut6_masks(
    zprior_lut6_arbiter_spec
)


def frame_obs_to_grid64(obs: Any) -> np.ndarray:
    """Extracts the latest `64x64` integer palette frame (`0..15`) from `FrameData` or `FrameDataRaw`."""
    raw = getattr(obs, "frame", None)
    if raw is None or (isinstance(raw, list) and len(raw) == 0):
        return np.zeros((64, 64), dtype=np.uint8)
    arr = np.asarray(raw[-1] if isinstance(raw, list) else raw, dtype=np.uint8)
    if arr.ndim == 3:
        arr = arr[-1]
    if arr.shape != (64, 64):
        out = np.zeros((64, 64), dtype=np.uint8)
        h = min(64, arr.shape[0])
        w = min(64, arr.shape[1])
        out[:h, :w] = arr[:h, :w]
        return out
    return arr


def hash_playfield64(grid: np.ndarray, hud_rows: set[int]) -> int:
    """Deterministic 64-bit FNV-1a/SplitMix64 hash over non-HUD rows of a `64x64` frame."""
    g = grid.copy()
    for r in hud_rows:
        if 0 <= r < 64:
            g[r, :] = 0
    words = g.view(np.uint64).ravel()
    h = 0xCBF29CE484222325
    for w in words.tolist():
        h ^= int(w)
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    h ^= h >> 30
    h = (h * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    h ^= h >> 27
    h = (h * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    h ^= h >> 31
    return h


def local_patch_sig(grid: np.ndarray, x: int, y: int) -> int:
    """5x5 local patch signature around `(x, y)` so inert static background/border clicks prune globally."""
    x0 = max(0, x - 2)
    x1 = min(64, x + 3)
    y0 = max(0, y - 2)
    y1 = min(64, y + 3)
    sub = grid[y0:y1, x0:x1]
    h = 0x811C9DC5 ^ ((x & 0x3F) << 8) ^ (y & 0x3F)
    for v in sub.ravel().tolist():
        h = ((h ^ int(v)) * 0x01000193) & 0xFFFFFFFF
    return h


def extract_objects_4conn(grid: np.ndarray, hud_rows: set[int]) -> tuple[int, list[ZeroPriorObject]]:
    """Extracts 4-connected foreground components excluding `hud_rows` and dominant background color."""
    valid_mask = np.ones(64, dtype=bool)
    for r in hud_rows:
        if 0 <= r < 64:
            valid_mask[r] = False
    sub = grid[valid_mask, :]
    if sub.size == 0:
        return 0, []
    vals, counts = np.unique(sub, return_counts=True)
    bg = int(vals[int(np.argmax(counts))])

    visited = np.zeros((64, 64), dtype=bool)
    for r in hud_rows:
        if 0 <= r < 64:
            visited[r, :] = True

    objs: list[ZeroPriorObject] = []
    for r in range(64):
        if visited[r].all():
            continue
        for c in range(64):
            if visited[r, c]:
                continue
            col = int(grid[r, c])
            if col == bg:
                visited[r, c] = True
                continue
            q = [(r, c)]
            visited[r, c] = True
            area = 0
            sx = 0
            sy = 0
            x0 = x1 = c
            y0 = y1 = r
            while q:
                cr, cc = q.pop()
                area += 1
                sx += cc
                sy += cr
                if cc < x0:
                    x0 = cc
                if cc > x1:
                    x1 = cc
                if cr < y0:
                    y0 = cr
                if cr > y1:
                    y1 = cr
                for nr, nc in ((cr - 1, cc), (cr + 1, cc), (cr, cc - 1), (cr, cc + 1)):
                    if 0 <= nr < 64 and 0 <= nc < 64 and not visited[nr, nc] and int(grid[nr, nc]) == col:
                        visited[nr, nc] = True
                        q.append((nr, nc))
            objs.append(
                ZeroPriorObject(
                    color=col,
                    area=area,
                    cx=int(round(sx / area)),
                    cy=int(round(sy / area)),
                    x0=x0,
                    y0=y0,
                    x1=x1,
                    y1=y1,
                )
            )
    objs.sort(key=lambda o: (-o.area, o.cy, o.cx))
    return bg, objs


def extract_state_click_candidates(
    grid: np.ndarray,
    hud_rows: set[int],
    inert_patches: set[int],
    cap: int = 28,
) -> tuple[list[ZeroPriorObject], list[tuple[int, int, int]]]:
    """Extracts state-adaptive palette-fair round-robin object centroids (`Theorem 108`),
    automatically skipping `(x, y)` clicks whose 5x5 patch previously proved inert (`nh == u`)."""
    _, objs = extract_objects_4conn(grid, hud_rows)
    by_col: dict[int, list[ZeroPriorObject]] = {}
    for o in objs:
        by_col.setdefault(o.color, []).append(o)
    for col in by_col:
        by_col[col].sort(key=lambda o: (0 if 8 <= o.area <= 220 else 1, -o.area, o.cy, o.cx))
    cols = sorted(by_col.keys())
    clicks: list[tuple[int, int, int]] = []
    seen_cell: set[tuple[int, int]] = set()
    idx = 0
    while len(clicks) < cap:
        progressed = False
        for col in cols:
            lst = by_col[col]
            if idx < len(lst):
                progressed = True
                o = lst[idx]
                key = (o.cx // 2, o.cy // 2)
                psig = local_patch_sig(grid, o.cx, o.cy)
                if key not in seen_cell and psig not in inert_patches:
                    seen_cell.add(key)
                    clicks.append((6, o.cx, o.cy))
                    if len(clicks) >= cap:
                        break
        if not progressed:
            break
        idx += 1
    return objs, clicks


def compute_iw2_novelty_and_fg(
    objs: list[ZeroPriorObject],
    seen_w1: set[int],
    seen_w2: set[int],
) -> tuple[int, int]:
    """Returns `(novelty_count, distinct_fg_color_count)` over salient objects."""
    fg_cols = len({o.color for o in objs if o.area >= 4})
    capped = objs[:24]
    atoms: list[int] = []
    new1 = 0
    for o in capped:
        a1 = (o.color & 0xF) | ((min(o.area, 255) & 0xFF) << 4) | ((o.cx >> 1) << 12) | ((o.cy >> 1) << 17)
        atoms.append(a1)
        if a1 not in seen_w1:
            seen_w1.add(a1)
            new1 += 1
    new2 = 0
    n = len(atoms)
    for i in range(n):
        ai = atoms[i]
        for j in range(i + 1, min(n, i + 10)):
            aj = atoms[j]
            pair = (ai * 0x9E3779B1) ^ aj
            if pair not in seen_w2:
                seen_w2.add(pair)
                new2 += 1
    return (new1 + 3 * new2), fg_cols


def compute_target_proximity(objs: list[ZeroPriorObject]) -> int:
    """Domain-independent visual goal-alignment heuristic: Manhattan distance between minority clusters."""
    small = [o for o in objs if o.area <= 250]
    if not small:
        return 0
    by_col: dict[int, list[ZeroPriorObject]] = {}
    for o in small:
        by_col.setdefault(o.color, []).append(o)
    tot = 0
    for col, lst in by_col.items():
        if len(lst) >= 2:
            dists = sorted(
                abs(lst[i].cx - lst[j].cx) + abs(lst[i].cy - lst[j].cy)
                for i in range(len(lst))
                for j in range(i + 1, min(len(lst), 8))
            )
            tot += sum(dists[:2])
    for col, lst in by_col.items():
        if len(lst) == 1 and lst[0].area <= 36:
            ax, ay = lst[0].cx, lst[0].cy
            others = [abs(ax - o.cx) + abs(ay - o.cy) for o in small if o.color != col]
            if others:
                tot += min(others)
    return tot


def _bfs_paths(src: int, graph: dict[int, dict[tuple[int, int, int], int]]) -> dict[int, list[tuple[int, int, int]]]:
    paths: dict[int, list[tuple[int, int, int]]] = {src: []}
    q: deque[int] = deque([src])
    while q:
        u = q.popleft()
        pu = paths[u]
        if len(pu) >= 48:
            continue
        for act, v in graph.get(u, {}).items():
            if v not in paths:
                paths[v] = pu + [act]
                q.append(v)
    return paths


class ZeroPriorLut6WidthAgent:
    """Self-contained zero-prior single-session agent for `ARC-AGI-3` (`ONLINE`, `COMPETITION`, & Kaggle)."""

    def __init__(self, max_actions_per_game: int = 1100) -> None:
        self.max_actions_per_game = int(max_actions_per_game)
        self.key_prelude_cap = max(48, min(220, int(max_actions_per_game * 0.35)))
        self.total_steps = 0
        self.cur_level = -1
        self.non_reset_steps_on_level = 0
        self.lut6_gate_evals = 0
        self._init_level_state()

    def _init_level_state(self) -> None:
        self.hud_rows: set[int] = set(DEFAULT_HUD_ROWS)
        self.root_grid: np.ndarray | None = None
        self.last_grid: np.ndarray | None = None
        self.root_hash: int = 0
        self.root_prox: int = 0
        self.min_fg_cols: int = 999
        self.landmark_resets: int = 0
        self.cur_hash: int = 0
        self.prev_hash: int | None = None
        self.prev_act: tuple[int, int, int] | None = None
        self.expecting_reset_arrival: bool = False

        self.true_nav: dict[int, dict[tuple[int, int, int], int]] = {}
        self.spec_nav: dict[int, dict[tuple[int, int, int], int]] = {}
        self.broken_inv: set[tuple[int, tuple[int, int, int]]] = set()
        self.state_cands: dict[int, list[tuple[int, int, int]]] = {}
        self.tried: dict[int, set[tuple[int, int, int]]] = {}
        self.inert_patches: set[int] = set()

        self.depth: dict[int, int] = {}
        self.nov_score: dict[int, int] = {}
        self.prox_val: dict[int, int] = {}
        self.fg_drop_flag: dict[int, int] = {}
        self.open_nodes: set[int] = set()
        self.seen_w1: set[int] = set()
        self.seen_w2: set[int] = set()
        self.node_seq: dict[int, int] = {}
        self.seq_counter: int = 0

        self.avail_cls2: int = 2
        self.in_key_prelude: bool = False
        self.key_prelude_steps: int = 0
        self.plan_queue: deque[tuple[int, int, int]] = deque()

    def _register_state_cands(self, sh: int, grid: np.ndarray, avail: list[int]) -> list[ZeroPriorObject]:
        s_av = set(avail)
        kb = [(k, 0, 0) for k in (1, 2, 3, 4, 5) if k in s_av]
        if s_av == {6}:
            self.avail_cls2 = 0
            objs, clicks = extract_state_click_candidates(grid, self.hud_rows, self.inert_patches, cap=28)
            self.state_cands[sh] = clicks if clicks else [(6, 32, 32)]
            return objs
        if 6 in s_av and not ({1, 2, 3, 4} & s_av):
            self.avail_cls2 = 1
            # For modal pick-place (`5` + `6`), keep bottom palette row (`52..61`) unmasked!
            objs, clicks = extract_state_click_candidates(grid, self.hud_rows, self.inert_patches, cap=24)
            self.state_cands[sh] = clicks + kb
            return objs
        self.avail_cls2 = 2
        if self.in_key_prelude:
            _, objs = extract_objects_4conn(grid, self.hud_rows)
            self.state_cands[sh] = kb
            return objs
        objs, clicks = extract_state_click_candidates(grid, self.hud_rows, self.inert_patches, cap=12)
        # Prioritize directional actions first, followed by compact object clicks
        small_clicks = []
        seen_c = set()
        for o in objs:
            if 4 <= o.area <= 140:
                psig = local_patch_sig(grid, o.cx, o.cy)
                ck = (o.cx // 3, o.cy // 3)
                if psig not in self.inert_patches and ck not in seen_c and len(small_clicks) < 8:
                    seen_c.add(ck)
                    small_clicks.append((6, o.cx, o.cy))
        self.state_cands[sh] = kb + (small_clicks if (6 in s_av) else [])
        return objs

    def _emit(self, act_tuple: tuple[int, int, int]) -> tuple[Any, dict[str, int] | None]:
        from arcengine import GameAction

        aid, x, y = act_tuple
        if aid == 0:  # SAFE LEVEL RESET
            assert self.non_reset_steps_on_level >= 1, "Refusing unsafe RESET at _action_count == 0!"
            self.non_reset_steps_on_level = 0
            self.expecting_reset_arrival = True
            self.prev_act = None
            return GameAction.RESET, None

        self.non_reset_steps_on_level += 1
        self.total_steps += 1
        if self.in_key_prelude:
            self.key_prelude_steps += 1
        self.expecting_reset_arrival = False
        if aid == 6:
            return GameAction.ACTION6, {"x": int(x), "y": int(y)}
        return GameAction.from_id(int(aid)), None

    def choose_action_tuple(self, latest_frame: Any) -> tuple[Any, dict[str, int] | None]:
        """Core single-step online decision function returning `(GameAction, optional_xy_dict)`."""
        from arcengine import GameAction, GameState

        st = latest_frame.state
        if st == GameState.NOT_PLAYED:
            self.non_reset_steps_on_level = 0
            self.cur_level = -1
            return GameAction.RESET, None

        if st == GameState.GAME_OVER:
            self.plan_queue.clear()
            if self.prev_hash is not None and self.prev_act is not None:
                self.spec_nav.get(self.prev_hash, {}).pop(self.prev_act, None)
                self.broken_inv.add((self.prev_hash, self.prev_act))
            self.prev_act = None
            if self.non_reset_steps_on_level >= 1:
                return self._emit((0, 0, 0))
            avail = [int(a) for a in latest_frame.available_actions if int(a) != 0]
            fallback = (avail[0], 32, 32) if avail else (1, 0, 0)
            return self._emit(fallback)

        lvl = int(getattr(latest_frame, "levels_completed", 0))
        grid = frame_obs_to_grid64(latest_frame)
        avail = [int(a) for a in latest_frame.available_actions if int(a) != 0]

        # 1. New Level Initialization
        if lvl != self.cur_level or self.root_grid is None:
            self.cur_level = lvl
            self.non_reset_steps_on_level = 0
            self._init_level_state()
            s_av = set(avail)
            # On modal pick-place (`5 in s_av and 6 in s_av` without directional moves), only mask `62..63`
            # so bottom-row color swatches (`y in 54..61`) remain visible!
            if 6 in s_av and not ({1, 2, 3, 4} & s_av):
                self.hud_rows = {62, 63}
            if ({1, 2, 3, 4} & s_av) and (6 in s_av):
                self.in_key_prelude = True
                self.key_prelude_steps = 0

            self.root_grid = grid.copy()
            self.last_grid = grid.copy()
            self.root_hash = hash_playfield64(grid, self.hud_rows)
            self.cur_hash = self.root_hash
            objs0 = self._register_state_cands(self.root_hash, grid, avail)
            nov0, fg0 = compute_iw2_novelty_and_fg(objs0, self.seen_w1, self.seen_w2)
            self.min_fg_cols = fg0
            self.root_prox = compute_target_proximity(objs0)
            self.depth[self.root_hash] = 0
            self.nov_score[self.root_hash] = max(1, nov0)
            self.prox_val[self.root_hash] = self.root_prox
            self.fg_drop_flag[self.root_hash] = 0
            self.node_seq[self.root_hash] = 0
            self.open_nodes.add(self.root_hash)

        else:
            # Dynamic row-0 timer bar check
            if self.root_grid is not None and 0 not in self.hud_rows and self.non_reset_steps_on_level <= 4:
                d0 = int(np.count_nonzero(self.root_grid[0, :] != grid[0, :]))
                if 1 <= d0 <= 16 and len(np.unique(grid[0, :])) <= 3:
                    self.hud_rows.add(0)
                    self.root_hash = hash_playfield64(self.root_grid, self.hud_rows)

            nh = hash_playfield64(grid, self.hud_rows)
            if self.expecting_reset_arrival:
                self.root_hash = nh
                self.cur_hash = nh
                self.expecting_reset_arrival = False
                if nh not in self.state_cands:
                    self._register_state_cands(nh, grid, avail)
                    self.depth[nh] = 0
                    self.open_nodes.add(nh)
            elif self.prev_hash is not None and self.prev_act is not None:
                u = self.prev_hash
                act = self.prev_act
                exp_v = self.spec_nav.get(u, {}).get(act)
                if exp_v is not None and exp_v != nh:
                    self.broken_inv.add((u, act))
                    self.plan_queue.clear()

                if nh == u:
                    # Inert action! If click, prune its local 5x5 patch from future states
                    if act[0] == 6 and self.last_grid is not None:
                        self.inert_patches.add(local_patch_sig(self.last_grid, act[1], act[2]))
                else:
                    self.true_nav.setdefault(u, {})[act] = nh
                    self.spec_nav.setdefault(u, {})[act] = nh
                    inv: tuple[int, int, int] | None = None
                    if act[0] in INV_DIR:
                        inv = (INV_DIR[act[0]], 0, 0)
                    elif act[0] == 6 and self.avail_cls2 != 1:
                        inv = act
                    if inv is not None and (nh, inv) not in self.broken_inv and inv not in self.spec_nav.get(nh, {}):
                        self.spec_nav.setdefault(nh, {})[inv] = u
                    new_d = self.depth.get(u, 0) + 1
                    if nh not in self.depth or new_d < self.depth[nh]:
                        self.depth[nh] = new_d
                    if nh not in self.state_cands:
                        objs_n = self._register_state_cands(nh, grid, avail)
                        nov_n, fg_n = compute_iw2_novelty_and_fg(objs_n, self.seen_w1, self.seen_w2)
                        fg_drop = 0
                        if 0 < fg_n < self.min_fg_cols and self.landmark_resets < 4:
                            self.min_fg_cols = fg_n
                            self.landmark_resets += 1
                            self.seen_w1.clear()
                            self.seen_w2.clear()
                            nov_n2, _ = compute_iw2_novelty_and_fg(objs_n, self.seen_w1, self.seen_w2)
                            nov_n = nov_n2 + 16
                            fg_drop = 1
                        self.seq_counter += 1
                        self.node_seq[nh] = self.seq_counter
                        self.nov_score[nh] = nov_n
                        self.prox_val[nh] = compute_target_proximity(objs_n)
                        self.fg_drop_flag[nh] = fg_drop
                        self.open_nodes.add(nh)
                self.cur_hash = nh
            self.last_grid = grid.copy()

        # Check if pure-keyboard prelude on hybrid board exhausted or saturated -> unlock clicks!
        if self.in_key_prelude and (self.key_prelude_steps >= self.key_prelude_cap or not self.open_nodes):
            self.in_key_prelude = False
            self.plan_queue.clear()
            # Refresh root & known states with click candidates unlocked
            if self.root_grid is not None:
                self._register_state_cands(self.root_hash, self.root_grid, avail)
                self.open_nodes.add(self.root_hash)
            self._register_state_cands(self.cur_hash, grid, avail)
            self.open_nodes.add(self.cur_hash)

        # 2. Execute queued multi-step navigation/expansion plan if valid
        while self.plan_queue:
            nxt = self.plan_queue.popleft()
            if nxt[0] == 0:
                if self.non_reset_steps_on_level >= 1:
                    return self._emit((0, 0, 0))
                continue
            self.prev_hash = self.cur_hash
            self.prev_act = nxt
            return self._emit(nxt)

        # 3. Select highest-priority open frontier state via compiled `ZPRIOR_ARBITER_LUT6_MASKS`
        fwd_paths = _bfs_paths(self.cur_hash, self.spec_nav)
        root_paths = _bfs_paths(self.root_hash, self.true_nav)

        best_key: tuple[int, ...] | None = None
        best_u: int | None = None
        best_nav: list[tuple[int, int, int]] = []
        best_exp_act: tuple[int, int, int] | None = None

        for u in list(self.open_nodes):
            tried_u = self.tried.get(u, set())
            cands_u = self.state_cands.get(u, [])
            rem = [
                a
                for a in cands_u
                if a not in tried_u
                and not (a[0] == 6 and u == self.cur_hash and local_patch_sig(grid, a[1], a[2]) in self.inert_patches)
            ]
            if not rem:
                self.open_nodes.discard(u)
                continue

            fw = fwd_paths.get(u)
            rt = root_paths.get(u)
            can_reset = self.non_reset_steps_on_level >= 1
            if fw is not None and (rt is None or not can_reset or len(fw) <= 1 + len(rt)):
                nav_seq = fw
                fwd_reach = 1
                nav_cost = len(fw)
            elif rt is not None and (u == self.cur_hash or can_reset):
                nav_seq = ([] if u == self.cur_hash else [(0, 0, 0)]) + rt
                fwd_reach = 0
                nav_cost = len(nav_seq)
            else:
                continue

            nov_sc = self.nov_score.get(u, 0)
            nov_hit = 1 if nov_sc > 0 else 0
            prox = self.prox_val.get(u, self.root_prox)
            prox_drop = 1 if prox < self.root_prox else 0
            fg_drop = self.fg_drop_flag.get(u, 0)
            addr6 = (
                (self.avail_cls2 & 3)
                | ((nov_hit & 1) << 2)
                | ((prox_drop & 1) << 3)
                | ((fwd_reach & 1) << 4)
                | ((fg_drop & 1) << 5)
            )
            lut_out = eval_lut6_masks6(ZPRIOR_ARBITER_LUT6_MASKS, addr6)
            self.lut6_gate_evals += 1
            mode = lut_out & 3
            cost_wt = (lut_out >> 2) & 3

            # Shallow root-BFS guarantee (`depth <= 2`) so 1..3-step levels never starve!
            d_u = self.depth.get(u, 0)
            shallow_boost = 0 if d_u <= 2 else 1
            score_tuple = (
                shallow_boost,
                mode,
                d_u,
                -nov_sc,
                prox if self.avail_cls2 == 2 else 0,
                nav_cost * cost_wt,
                self.node_seq.get(u, 0),
            )
            if best_key is None or score_tuple < best_key:
                best_key = score_tuple
                best_u = u
                best_nav = nav_seq
                best_exp_act = rem[0]

        if best_u is not None and best_exp_act is not None:
            self.tried.setdefault(best_u, set()).add(best_exp_act)
            full_seq = best_nav + [best_exp_act]
            for step_a in full_seq[1:]:
                self.plan_queue.append(step_a)
            first_a = full_seq[0]
            if first_a[0] == 0:
                return self._emit((0, 0, 0))
            self.prev_hash = self.cur_hash
            self.prev_act = first_a
            return self._emit(first_a)

        cands_cur = self.state_cands.get(self.cur_hash) or [(avail[0], 32, 32) if avail else (1, 0, 0)]
        pick = cands_cur[self.total_steps % len(cands_cur)]
        self.prev_hash = self.cur_hash
        self.prev_act = pick
        return self._emit(pick)


def run_zero_prior_agent_on_single_env(
    env: Any,
    game_id: str,
    max_actions: int = 400,
) -> dict[str, Any]:
    """Runs `ZeroPriorLut6WidthAgent` on a SINGLE pre-created `env` (`OperationMode.ONLINE` or `OFFLINE`)
    with ZERO extra `arc.make` calls, returning per-game telemetry."""
    from arcengine import GameState

    agent = ZeroPriorLut6WidthAgent(max_actions_per_game=max_actions)
    obs = env.reset()
    if obs is None:
        return {
            "game_id": game_id,
            "win_levels": 0,
            "levels_completed": 0,
            "actions_taken": 0,
            "won_full_game": False,
            "lut6_gate_evals": 0,
        }

    max_seen_levels = int(getattr(obs, "levels_completed", 0))
    win_levels = int(getattr(obs, "win_levels", 0))
    steps_used = 0

    while steps_used < max_actions and obs is not None and obs.state != GameState.WIN:
        act, data = agent.choose_action_tuple(obs)
        nxt = env.step(act, data=data) if data is not None else env.step(act)
        if nxt is None:
            break
        obs = nxt
        steps_used += 1
        lv = int(getattr(obs, "levels_completed", 0))
        if lv > max_seen_levels:
            max_seen_levels = lv
        assert lv >= max_seen_levels, (
            f"Safe-reset invariant violated on {game_id}: levels_completed dropped {max_seen_levels} -> {lv}!"
        )

    return {
        "game_id": game_id,
        "win_levels": win_levels,
        "levels_completed": int(getattr(obs, "levels_completed", max_seen_levels)),
        "actions_taken": steps_used,
        "won_full_game": bool(obs is not None and obs.state == GameState.WIN),
        "lut6_gate_evals": agent.lut6_gate_evals,
    }
