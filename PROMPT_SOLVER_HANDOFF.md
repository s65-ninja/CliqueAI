# Prompt for Claude — CliqueAI SN83 miner solver improvement

Copy everything below the line into a new Claude chat on another computer (repo root = this project).

---

## Role

You are improving the CliqueAI Bittensor subnet 83 (SN83) **miner clique solver**. Your job is to raise backtest mean reward toward/above the top pack by editing the native C++ solver, rebuilding the DLL, and measuring with the fixed backtest set.

Do not rebuild the whole project from scratch. Do not switch to GNN/NetworkX as the main path. Focus on the files and gaps listed below.

## Goal

Maximize validator score:

```text
reward = optimality × (1 + difficulty) + diversity
```

Defined in `CliqueAI/scoring/clique_scoring.py`.

Rules:

1. **Size first** — hit the same clique size as the best miner that round (or larger).
2. **Diversity second** — among your own max-size cliques, pick a distinct vertex set (live-safe; you cannot see other miners’ answers at submit time).
3. Never shrink a clique for diversity.
4. Answer must be a valid **maximal** clique or score is zero.

## Repo map (only what matters)

```text
CliqueAI/
  miner.py                                 # live entry → competitive solver
  backtest.py                              # offline scoring; supports --difficulty
  fetch_data.py                            # builds problems/ dataset
  scoring/clique_scoring.py                # reward formula
  clique_algorithms/
    competitive_algorithm.py               # calls C++ then Numba fallback
    native/
      max_clique.hpp                       # ★ PRIMARY edit target
      max_clique_capi.cpp
      cpp_backend.py
      build_native.py                      # zig c++ → DLL/so
    networkx_algorithm.py                  # weak — ignore
    gnn_algorithm.py + gnn_models/         # weaker than C++ — ignore for pack race
  problems/                                # saved graphs + pack answers
  result/report_*.csv                      # backtest outputs
```

## Exact parts to improve

Edit **`CliqueAI/clique_algorithms/native/max_clique.hpp`**:

| Priority | Symbol / region | Task |
|---|---|---|
| P0 | `dls_worker`, `heuristic_worker`, `consensus_worker` | Escape false local maxima on dense graphs; raise clique size |
| P0 | `exact_small`, `intensify_elites`, `expand`, MCS coloring | Close +1/+2 gaps from near-best elites; tighter BnB |
| P1 | `solve()` worker counts + time `reserve_frac` | Protect short 6–10s budgets; avoid easy-round regressions |
| P1 | `pick_elite`, `post_search_finish` | After max size, prefer non-default distinct elites (anti-copy) |

Secondary only if DLL missing: `competitive_algorithm.py` → `_numba_clique`.

After every `.hpp` change:

```bash
python -m CliqueAI.clique_algorithms.native.build_native
python -m CliqueAI.backtest --difficulty 0.7 --difficulty 0.8
```

Optional full set:

```bash
python -m CliqueAI.backtest
```

Hard instance that must reach size **66**:

- `CliqueAI/problems/14b3e81f0e_157049.json` (n≈500, density≈0.92, ~9–10s)

## Already solved

- Competitive path is native C++ bitset solver (not GNN).
- Timed search returns best-so-far (timeout no longer wipes answer to `[]`).
- Greedy + LS + MCS-ish color BnB + peeling + elite pool.
- Live-safe diversity: random/non-default among equal max-size elites only.
- Consensus frequency, residual LS, elite intensify, DLS/PLS worker, post-search polish.
- Backtest harness + `--difficulty` filter + timestamped CSV reports.
- Often max size on d=0.7; occasionally hits 66 on the hard graph (unstable).

## Not solved (your mission)

1. **Reliable size 66** on dense n=500 (usually stuck at 64–65 in a wrong basin; pack finds 66 easily).
2. **Mean reward below pack** on d0.7+0.8 (~2.1–2.4 you vs ~2.6 pack) and worse on full 19-round set.
3. Large size gaps on d0.9 / d1.0 (n=690–900).
4. Too many **copied** max-size answers → diversity 0.33–0.5.
5. Regressions: extra threads/diversity sometimes lose easy max sizes (e.g. 42→41).
6. Not done well yet: full BBMCR, SCCWalk, Östergård on larger residuals, complement-MIS.

## Preferred next methods

1. Stronger DLS/PLS / SCCWalk-style walk perturbation with per-thread basins (avoid shared-freq lock-in early).
2. Stronger residual exact after dropping 3–8 vertices from elites (raise cand limit; Östergård-style).
3. Keep ~85–90% budget on size; use reserve only for +1 and alternate max sets.
4. Do not invest in GNN or FastWClq for these dense SN83 graphs.

## Pack reference coldkeys (backtest columns)

`5HMevt8h`, `5EfHz7fE`, `5Hg2Ps2L`, `5Eyh8ePM`, `5HHKTW5b`, `5FcJnoeN`

## Success criteria

- d0.7+0.8 mean reward ≥ pack (~2.55–2.65)
- Hard graph size 66 in ≥50% of 9s runs
- No regression on d0.7 max-size rounds
- Fewer `copied=True` when size == best
- Save and compare `CliqueAI/result/report_*.csv`

## Working rules

- Prefer minimal diffs in `max_clique.hpp` (+ rebuild).
- Measure every change with backtest; cite report filename and mean/size/copied.
- Live-safe only: no using other miners’ answers as oracle at submit time.
- Explain tradeoffs if a change helps hard graphs but hurts easy ones.

## First actions

1. Read `max_clique.hpp` (`solve`, workers, `exact_small`, `pick_elite`).
2. Reproduce hard-graph size distribution on `14b3e81f0e_157049.json`.
3. Implement one P0 size improvement.
4. Rebuild + backtest d0.7+0.8.
5. Report deltas vs previous CSV.

---

## Status update (2026-12-09)

### Done in this pass

- **Incremental DLS-MC worker** (`dlsmc_worker` in `max_clique.hpp`): Pullan & Hoos
  DLS-MC on private per-thread state. `miss[v]` (# clique members not adjacent to v)
  is maintained over complement adjacency lists (`nonadj_`), so add/swap cost
  O(complement degree). Penalty-delay portfolio across threads `{2,1,4,2,8,1,3,...}`.
- `solve()` portfolio is now: `total = min(16, hw)` threads → 1 exact BnB + 1 bitset
  heuristic (if total ≥ 6) + rest DLS-MC. `CLIQUEAI_THREADS=N` env var overrides.
  Old `consensus_worker` / `dls_worker` / `polish_worker` / `post_search_finish`
  are no longer launched (code kept, unused).
- Time: search runs until `limit - min(0.30, max(0.03, 2.5%))`; no separate diversity
  phase. No overrun seen (max 29.09s on 29s budget, typically under).
- Elites: hash-deduped (`zob_` XOR keys), cap 2048. `pick_elite` = uniform random
  among max-size elites, skipping our degree-greedy default.
- Tooling: `python -m CliqueAI.backtest` for scoring; `build_native` uses a repo-local
  zig in `.tools/zig` (`pip install --target .tools/zig ziglang`) with caches in
  `.tools/zig-cache`.
- numba and the GNN deps (torch/igraph) are now optional imports.

### Results

| | old DLL | new |
|---|---|---|
| hard graph `157049` size 66 (9s) | 1/4 + 0/2 runs | 4/4, also 6/6 at 2s and 6/6 at 1s |
| full set, best size hit (2 runs) | 22/38 | 38/38 |
| full set, 3 runs seed 555 | – | all rounds 3/3 (see `.tools/baseline/bench_v3.txt`) |
| backtest mean (19 rounds) | ~2.1–2.4 | 2.491 (`report_20261209_064722.csv`), 19/19 winning size |

### Diversity ceiling (why the pack mean 2.72 is not reachable in this backtest)

On most rounds the logged pack answers already cover **every**
max clique that exists (e.g. 24/24, 31/31, 45/45), so any valid answer is a copy.
Logged vs unlogged elites show no signal (LS hit counts, discovery order, degrees,
greedy overlap), so uniform random over a big pool is the live-safe optimum.
Expected backtest mean with uniform pick ≈ 2.48; even an oracle that sees the logged
answers (not live-safe) gets ≈ 2.58. The pack's 2.72 is inflated because their answers
were spread across the cliques before ours is added.

### Remaining ideas

- 2-thread machines lose 1 vertex on the hardest d0.9/1.0 graphs; check live core count.
- Enumerate more max cliques on d1.0 (156993: we keep 17 vs 20 logged).
- Delete the unused legacy workers once the new portfolio is confirmed live.

## Status update 2 (2026-12-09, later)

### Environment on this Windows PC (everything inside the repo)

- `.tools/uv/bin/uv.exe` (uv), Python 3.12.16 managed in `.tools/python`, venv `.venv`.
- Installed from `requirements.txt` minus `bittensor` / `async-substrate-interface`
  (`bittensor-wallet` has no Windows wheel and needs Rust); list in
  `.tools/requirements-windows.txt`. Live miner should run on Ubuntu/WSL with full reqs.
- Use: `.venv\Scripts\python.exe -m CliqueAI.backtest` (and `build_native`).
  uv caches: `UV_CACHE_DIR=.tools/uv-cache`.

### Solver changes

- Default portfolio is now **all DLS-MC threads** (exact/heuristic threads gave no gain at
  16 threads and cost hits at 2). Re-enable with `CLIQUEAI_EXACT=1` / `CLIQUEAI_HEUR=1`.
- Penalty delays `{1,1,2,1,1,4,1,1,2,1,1,8,...}`: pd=1 (random-vertex kick) solved every
  hard round single-threaded; pd 2/4/8 missed most dense n≈700–900 rounds.
- Tie-break collects ties and draws once (was one mt19937_64 call per tie).
- Odd threads use greedy add (max |N(v) ∩ S0|) — `CLIQUEAI_GREEDY` 0/1/2 (default 2).
  2-thread time-to-target sum 0.73s → 0.61s.
- Knobs: `CLIQUEAI_THREADS`, `CLIQUEAI_PD` (force pd), `CLIQUEAI_GREEDY`,
  `CLIQUEAI_EXACT`, `CLIQUEAI_HEUR`.
### Measurements

| test | before this pass | after |
|---|---|---|
| hard rounds, 2 threads, full budget | 13/24 hits | 24/24 |
| hard rounds, 1 thread, full budget | 14/24 (pd=2) | 16/16 (pd=1) |
| hard rounds, 1 thread, 25% budget | – | 32/32 |
| time-to-target, 1 thread, 9 hard rounds | – | all < 0.4s mean, 72/72 |
| backtest 16 threads | 2.491 | 2.502 (`report_20261209_084126.csv`) |
| backtest 4 threads | – | 2.447, 19/19 winning size (`report_20261209_084600.csv`) |
| test_data general 0.1/0.2/0.4, 1 thread 0.3s | – | 19/22/25 = 16-thread 8s reference |

Size is saturated on this dataset; mean reward is now limited by diversity (see ceiling
note above: ~2.48 expected, oracle ~2.58). Single-run backtest mean varies ±0.05 from the
random pick alone.
