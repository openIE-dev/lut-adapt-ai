# Glass-Box Tutorial: From Raw `64×64` Pixels to Verified `LUT6` Silicon (and How to Audit AI Claims)

> **Purpose of this tutorial.** Extraordinary engineering claims require extraordinary transparency. Anyone reading about `LutAdapt` / `MoL` should be able to run a single script in `< 15 seconds`, inspect every line of code, see **both** what works zero-shot and **where zero-prior search hits an honest wall**, and verify every hardware and compression claim against independent external baselines.

Run the complete interactive walkthrough locally with one command:

```bash
uv run python scripts/tutorial_walkthrough_arc3_and_lut6.py
```

All code inspected below lives in:
- [arc3_zero_prior_online_agent.py](../../src/clai/frontier/arc3_zero_prior_online_agent.py) — self-contained **Tier-1 Zero-Prior Single-Session Agent** (`0` mechanic solver imports, `0` game-ID branches, `1` session handle, Kaggle `agents.agent.Agent` & `https://three.arcprize.org` `OperationMode.ONLINE` compatible).
- [tutorial_walkthrough_arc3_and_lut6.py](../../scripts/tutorial_walkthrough_arc3_and_lut6.py) — runnable 5-lesson verification script.
- [kaggle_arc_agi_3_lut6_agent.ipynb](../../notebooks/arc-prize-2026-lut6-zero-prior/kaggle_arc_agi_3_lut6_agent.ipynb) — self-contained air-gapped (`enable_internet: false`) Kaggle competition notebook for `arc-prize-2026-arc-agi-3`.
- [run_phase54_external_blind_gauntlet.py](../../scripts/run_phase54_external_blind_gauntlet.py) — live `three.arcprize.org` server scorecard + Canterbury/Silesia/`E.coli` non-Wikipedia compression gauntlet + full unseen `ARC-AGI-2` (`120` tasks) & `ARC-AGI-1` (`400` tasks) public evaluation splits.

---

## 1. The Three Honest Tiers of `ARC-AGI-3` (Never Conflate Them)

A pervasive failure mode in agentic AI reporting is conflating **online zero-prior general reasoning**, **offline dev-split program synthesis**, and **post-solve policy compilation**. Throughout `Paper v3.9` and our artifact suite ([phase54_arc3_honest_three_tier_audit.csv](../../artifacts/phase54_arc3_honest_three_tier_audit.csv)), we separate `ARC-AGI-3` strictly into three distinct tiers:

| Tier | What Is Allowed | Representative Result | What It Scientifically Proves (and Does **Not** Prove) |
| :--- | :--- | :--- | :--- |
| **Tier 1 — Blind Zero-Prior Single-Session Agent** | `1` live session (`OperationMode.ONLINE` on `three.arcprize.org` or Kaggle `http://gateway:8001/`), **`0` `_ubfws_solvers_*` mechanic modules**, **`0` game-ID checks**, **`0` curried multi-instance resets** | Enters **`20 / 25` (`80.0%`)** public games on a single local scorecard (`~12%` levels; `31 / 183 = 16.94%` with `CL-BFWS` campaign resets) + verified live `three.arcprize.org` server `scorecard_id`; vs. Kaggle `#1 Fields Model = 75.56%`, `#2 Tufa Labs = 70.24%`, `#3 NVARC3 = 60.95%`, `#19 shiiin9 = 43.73%` (`RTX Pro 6000`) | Proves lightweight CPU + `LUT6` width/novelty planning solves early unknown mechanics (`width <= 2`) from raw pixels with zero GPU; **does NOT solve deep multi-step hidden-mechanic levels zero-shot**. |
| **Tier 2 — Offline Public Dev-Split Mechanic Synthesis** | Offline perceptual mechanic library (`735 KB` in `_ubfws_solvers_{core5,g1..g4}.py`) + local prefix-curried exploration across the `25` public preview games (`0` private holdout games) | **`183 / 183` levels (`25 / 25` public preview games, Wave-1 `RHAE = 16.00%`)** | Proves **expressive sufficiency**: every public `ARC-AGI-3` game mechanic admits a compact deterministic perceptual solver without neural weights; **NOT a blind private-holdout zero-shot score**. |
| **Tier 3 — Post-Solve Downward `LUT6` `SRAM` Crystallization** | Compiles already-verified trajectories into `16 × 4 KB = 65,536 B` (`64 KB`) `VAULT16` `SRAM` with `Z_64^2 ⋊ D4 × S16` canonicalization & `16-bit` `CascadeLUT` Stage-0 early-exit | **`1,464 / 1,464` levels** across `8×` viewport-pan + dihedral + palette regimes (`6,566` `u64` slots, `99.62%` Stage-0 `16-bit` early-exit, `0` collisions) | Proves **amortized downward compilation**: once any solver (human, LLM, or symbolic) verifies a solution (`C_env == 1`), it compiles into `64 KB` smartwatch `SRAM` and generalizes `8×` across symmetries at sub-microsecond latency. |

---

## 2. Step-by-Step Walkthrough of the 5 Runnable Lessons

### Lesson 1: Why Raw `64×64` Pixel Hashing Fails (HUD Rows + `Z_64^2 ⋊ D4 × S16`)
When `arc.make("cd82").reset()` returns a `64×64` frame of `4-bit` palette indices (`0..15`), two traps immediately break naive state-space search:
1. **HUD Step-Counter Contamination (`rows 58..63`)**: Stepping into a wall leaves the playfield unchanged, yet rows `58..63` (fuel/step progress bars) mutate on every action. Without masking HUD rows (`DEFAULT_HUD_ROWS = {58..63}` plus dynamic row-`0` timer detection), identical board states receive distinct hashes and `BFS` loops forever.
2. **Viewport & Symmetry Fragility**: Shifting the camera by `(dx, dy)` (`Z_64^2`), rotating/reflecting the board (`D4`), or permuting foreground colors (`S16`, group order `|Z_64^2 ⋊ (D4 × S16)| ≈ 6.86 × 10^17`) destroys raw FNV-1a hashes (`1 / 8 = 12.5%` identity-only match). `canonicalize_playfield_orbit_ce` translates the foreground bounding-box center to canonical origin, normalizes palette colors by frequency/rank under each of the `8` dihedral symmetries, and selects the lexicographically minimal hash — collapsing all `8` regimes to **`1` unique canonical hash (`100.0%` invariance)**.

### Lesson 2: Zero-Prior Online Discovery (`IW(1) → IW(2) → T-BFWS`) & the Safe-Reset Invariant
In official `arcengine` (`ARCBaseGame.handle_reset`), sending `GameAction.RESET` when `_action_count == 0` (at the start of Level `L >= 1` or twice consecutively) triggers `full_reset()` — **wiping all completed levels `0..L-1` back to `0`!** Only when `_action_count >= 1` and `state != WIN` does `GameAction.RESET` execute `level_reset()`.

`ZeroPriorLut6WidthAgent` enforces `non_reset_steps_on_level >= 1` before every `RESET`, extracts `4`-connected `ZeroPriorObject` components (`(color, area, cx, cy)`), prunes inert `5×5` click patches (`nh == u`), and evaluates relational `IW(1)` (single-object) and `IW(2)` (pairwise object) novelty atoms.
- **Where it succeeds**: On games whose early levels have atomic width `w <= 2` (e.g., `vc33` multi-level click-routing, `lp85` toggle patterns, `cd82` persistent-reset navigation), it discovers winning trajectories online from raw pixels in tens to hundreds of actions.
- **Where it hits an honest wall**: When a game level requires coordinating `>= 3` objects simultaneously before any novel `2`-tuple appears (`w >= 3`, e.g., multi-lock Sokoban-like puzzles or delayed rule-induction mechanics in Levels `3..9`), pure width-2 search exhausts its action budget. Closing the gap from Tier 1 (`~12%..17%` levels) toward frontier GPU agents (`43%..75%`) on unseen private games requires **online compositional program synthesis** over object transition traces rather than flat state-hash novelty alone.

### Lesson 3: Auditing Any Codebase for Hidden Priors in 5 Lines of Python
Lesson 3 inspects `ZeroPriorLut6WidthAgent` with `inspect.getsource` to verify:
- `"_ubfws_solvers" not in source` (`0` offline mechanic libraries),
- `"_PrefixCurried" not in source` (`0` multi-instance local replay wrappers),
- `0` hardcoded `4`-character game IDs,
and contrasts it side-by-side with the `5` offline Tier-2 mechanic modules (`_ubfws_solvers_{core5,g1..g4}.py`).

### Lesson 4: Downward Compilation into `64-Bit` `LUT6` `INIT` Masks + `Yosys` SAT Miter
Every 6-input Boolean decision gate $f: \{0,1\}^6 \to \{0,1\}^k$ has $2^6 = 64$ minterms, so each output bit-plane compiles *losslessly* into one `u64` integer (`INIT` mask):
$$\text{INIT}_j = \sum_{x=0}^{63} f_j(x) \cdot 2^x, \qquad \text{eval}(\text{INIT}_j, x) = (\text{INIT}_j \gg x) \mathbin{\&} 1.$$
Lesson 4 compiles `zprior_lut6_arbiter_spec` into `6` `u64` `INIT` masks, checks all `64` minterms exhaustively, and invokes `Yosys` (`abc -lut 6; miter -equiv -make_assert -make_outputs gold gate miter; sat -verify -prove-asserts`) to prove mathematically (`UNSAT` counterexample query) that the synthesized `$lut` netlist matches the specification across `100%` of inputs.

### Lesson 5: Cross-Domain Lossless Compression — Why Priors Matter (and Never Break Losslessness)
`MoL-LTCB-CM10` combines an integer-exact `WRT10` lexical word/markup transform, `4`-way set-associative `ICM256` indirect context modeling, and `16`-expert `3`-bank `StateSMix10` arithmetic coding inside a `16,334 B` `#![no_std]` WebAssembly decoder (`0` floating-point instructions):
- **On structured English, source code, HTML, and Wikipedia XML (`enwik8` `19.93 MB < 20 MB`, `enwik9` `159.82 MB < 160 MB`, Canterbury prose/code)**: `WRT10` + `StateSMix10` dramatically outperforms `gzip -9`, `bzip2 -9`, `zstd -19`, and `xz -9e`.
- **On raw non-lexical binary waveforms / medical X-rays / IEEE-754 float tables**: Because `WRT10` has zero lexical tokens to match, `CM10` falls back cleanly to its byte-level context mixer — **preserving `100.00%` bit-exact `SHA-256` lossless reconstruction on every arbitrary binary file** — while `xz -9e` (`LZMA2` sliding-window `pos_bits`/`lc`/`lp` binary modeling) achieves smaller compressed size on raw binary byte streams. Reporting *both* outcomes openly ([phase54_external_compression_gauntlet.csv](../../artifacts/phase54_external_compression_gauntlet.csv)) is what makes the compression results scientifically trustworthy.
