"""Score the miner on the fixed rounds saved by ``fetch_data``.

This does not contact the network. Fetch first:

    python -m CliqueAI.fetch_data

Then, after each solver change:

    python -m CliqueAI.backtest

The printed average is the rating a new hotkey would show on this fixed
set. It is not the on-chain rank. Each run writes a new table such as
``result/report_20261208_074812.csv``.
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing
import time
from datetime import datetime
from pathlib import Path

from CliqueAI.scoring.clique_scoring import CliqueScoreCalculator

PROBLEMS = Path(__file__).resolve().parent / "problems"
RESULT = Path(__file__).resolve().parent / "result"
DATASET = PROBLEMS / "dataset.json"
FLEETS = (
    "5HMevt8h",
    "5EfHz7fE",
    "5Hg2Ps2L",
    "5Eyh8ePM",
    "5HHKTW5b",
    "5FcJnoeN",
)
REPORT_FIELDS = (
    "logger_uid",
    "difficulty",
    "case_vertices",
    "nodes",
    "time_limit",
    "size",
    "best",
    "optimality",
    "diversity",
    "reward",
    "copied",
    "timed_out",
    *FLEETS,
)
# Leave this much of the synapse timeout for the reply to reach the validator.
REPLY_MARGIN_SECONDS = 1.0


# Fixed seed for repeatable backtest scores. Live miner leaves seed unset.
DEFAULT_BACKTEST_SEED = 20040325


def miner_clique(
    number_of_nodes: int,
    adjacency_list: list[list[int]],
    time_limit: float,
    seed: int | None = DEFAULT_BACKTEST_SEED,
) -> list[int]:
    """The call ``Miner.forward_graph`` makes, plus an optional fixed seed."""
    from CliqueAI.clique_algorithms.competitive_algorithm import (
        competitive_clique_algorithm,
    )

    return [
        int(vertex)
        for vertex in competitive_clique_algorithm(
            number_of_nodes,
            adjacency_list,
            time_limit=time_limit,
            seed=seed,
        )
    ]


def load_problems() -> tuple[list[dict], list[dict]]:
    """Rounds named by dataset.json. Nothing is downloaded."""
    if not DATASET.exists():
        raise SystemExit(
            "No fetched set yet. Run: python -m CliqueAI.fetch_data"
        )
    manifest = json.loads(DATASET.read_text(encoding="utf-8"))
    problems = []
    missing = []
    for case in manifest.get("cases") or []:
        names = case.get("files") or []
        if not names:
            missing.append(case)
            continue
        for name in names:
            path = PROBLEMS / name
            if not path.exists():
                raise SystemExit(f"Dataset lists {name}, which is not in {PROBLEMS}")
            problem = json.loads(path.read_text(encoding="utf-8"))
            problem["case_vertices"] = case.get("vertices") or ""
            problems.append(problem)
    problems.sort(key=lambda item: (item["difficulty"], item["time_limit"], item.get("timestamp") or 0))
    return problems, missing


class _Graph:
    """The two fields ``CliqueScoreCalculator`` reads from a graph."""

    def __init__(self, number_of_nodes: int, adjacency_list: list[list[int]]):
        self.number_of_nodes = number_of_nodes
        self.adjacency_list = adjacency_list


def _fleet(coldkey: str) -> str:
    for prefix in FLEETS:
        if coldkey.startswith(prefix):
            return prefix
    return ""


def _score_round(problem: dict, clique: list[int]) -> dict:
    logged = [miner["answer"] for miner in problem["miners"]]
    responses = [list(answer) for answer in logged] + [list(clique)]
    graph = _Graph(problem["number_of_nodes"], problem["adjacency_list"])
    _, _, _, optimality, diversity, rewards = CliqueScoreCalculator(
        graph, problem["difficulty"], responses
    ).get_scores()
    our = len(responses) - 1
    logged_keys = {tuple(sorted(answer)) for answer in logged if answer}
    ours = tuple(sorted(clique))
    valid_sizes = [
        len(responses[index])
        for index, score in enumerate(optimality)
        if score > 0 and responses[index]
    ]
    best = max(valid_sizes) if valid_sizes else 0
    fleet_rewards: dict[str, list[float]] = {prefix: [] for prefix in FLEETS}
    for index, miner in enumerate(problem["miners"]):
        prefix = _fleet(miner["coldkey"])
        if prefix:
            fleet_rewards[prefix].append(float(rewards[index]))
    return {
        "logger_uid": problem["logger_uid"],
        "difficulty": problem["difficulty"],
        "nodes": problem["number_of_nodes"],
        "time_limit": problem["time_limit"],
        "size": len(ours),
        "best": best,
        "optimality": round(float(optimality[our]), 4),
        "diversity": round(float(diversity[our]), 4),
        "reward": round(float(rewards[our]), 4),
        "copied": bool(ours) and ours in logged_keys,
        "fleets": {
            prefix: (sum(values) / len(values) if values else None)
            for prefix, values in fleet_rewards.items()
        },
    }


def _warm_solver(seed: int | None = DEFAULT_BACKTEST_SEED) -> None:
    """Load the C++ library or compile Numba kernels before the clock starts."""
    from CliqueAI.clique_algorithms.competitive_algorithm import (
        competitive_clique_algorithm,
    )

    competitive_clique_algorithm(
        3, [[1, 2], [0, 2], [0, 1]], time_limit=0.2, seed=seed
    )


def run_backtest(
    difficulties: set[float] | None = None,
    seed: int | None = DEFAULT_BACKTEST_SEED,
) -> dict:
    problems, missing = load_problems()
    if difficulties:
        problems = [
            problem
            for problem in problems
            if float(problem["difficulty"]) in difficulties
        ]
        missing = [
            case
            for case in missing
            if float(case.get("difficulty") or -1) in difficulties
        ]
    if not problems:
        raise SystemExit("The fetched set has no rounds yet. Run: python -m CliqueAI.fetch_data")
    if difficulties:
        shown = ", ".join(f"{value:.1f}" for value in sorted(difficulties))
        print(f"scoring {len(problems)} saved rounds (difficulty filter: {shown})")
    else:
        print(f"scoring {len(problems)} saved rounds")
    for case in missing:
        print(
            f"  missing d {case['difficulty']:.1f}  {case.get('vertices', '')}  "
            f"{case['time_limit']:.1f}s"
        )
    # Run in-process so a deadline returns the best clique found so far.
    # Killing a worker process was wiping answers to [] and scoring reward 0.
    if seed is None:
        print("solver seed: random (parallel, live-like)")
    else:
        print(f"solver seed: {seed} (parallel, fixed RNG base)")
    _warm_solver(seed=seed)
    rows = []
    for index, problem in enumerate(problems, start=1):
        budget = max(0.2, problem["time_limit"] - REPLY_MARGIN_SECONDS)
        timed_out = False
        clique: list[int] = []
        started = time.perf_counter()
        try:
            clique = miner_clique(
                problem["number_of_nodes"],
                problem["adjacency_list"],
                budget,
                seed=seed,
            )
        except Exception as exc:
            print(f"  solver failed: {exc}")
            clique = []
        elapsed = time.perf_counter() - started
        # True timeout only if we burned the budget and still have nothing useful.
        if elapsed >= budget - 0.02 and not clique:
            timed_out = True
        row = _score_round(problem, clique)
        row["timed_out"] = timed_out
        row["case_vertices"] = problem.get("case_vertices") or ""
        rows.append(row)
        print(
            f"  {index:02d} logger {row['logger_uid']}  "
            f"d {row['difficulty']:.1f}  n {row['nodes']:3d}  "
            f"limit {row['time_limit']:4.1f}s  "
            f"size {row['size']:3d}/{row['best']:<3d}  "
            f"opt {row['optimality']:.3f}  div {row['diversity']:.3f}  "
            f"reward {row['reward']:.3f}"
            + ("  timeout" if timed_out else "")
            + ("  copied" if row["copied"] else "")
        )

    count = len(rows) or 1
    mean_reward = sum(row["reward"] for row in rows) / count
    fleet_mean = {}
    for prefix in FLEETS:
        values = [row["fleets"][prefix] for row in rows if row["fleets"][prefix] is not None]
        fleet_mean[prefix] = round(sum(values) / len(values), 4) if values else None
    pack_values = [value for value in fleet_mean.values() if value is not None]
    report = {
        "rounds": len(rows),
        "mean_reward": round(mean_reward, 4),
        "winning_size": sum(1 for row in rows if row["optimality"] >= 0.999),
        "one_short": sum(
            1
            for row in rows
            if row["optimality"] > 0 and row["best"] and row["size"] == row["best"] - 1
        ),
        "copied": sum(1 for row in rows if row["copied"]),
        "timed_out": sum(1 for row in rows if row["timed_out"]),
        "invalid": sum(1 for row in rows if row["optimality"] <= 0),
        "pack_mean_reward": round(sum(pack_values) / len(pack_values), 4) if pack_values else None,
        "fleets": fleet_mean,
        "cases": _case_summary(rows),
        "rows": rows,
    }
    report["saved"] = str(_write_report(rows))
    return report


def _four_decimals(value) -> str:
    """Four digits after the decimal. A missing fleet stays blank."""
    if value is None or value == "":
        return ""
    return f"{float(value):.4f}"


def _report_path(when: datetime | None = None) -> Path:
    """A new file for this run, named with the local time."""
    stamp = (when or datetime.now()).strftime("%Y%m%d_%H%M%S")
    path = RESULT / f"report_{stamp}.csv"
    extra = 2
    while path.exists():
        path = RESULT / f"report_{stamp}_{extra}.csv"
        extra += 1
    return path


def _write_report(rows: list[dict]) -> Path:
    """One row per scored round. Fleet means are columns."""
    RESULT.mkdir(parents=True, exist_ok=True)
    path = _report_path()
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=REPORT_FIELDS)
        writer.writeheader()
        for row in rows:
            fleets = row.get("fleets") or {}
            written = {
                "logger_uid": row["logger_uid"],
                "difficulty": row["difficulty"],
                "case_vertices": row.get("case_vertices") or "",
                "nodes": row["nodes"],
                "time_limit": row["time_limit"],
                "size": row["size"],
                "best": row["best"],
                "optimality": row["optimality"],
                "diversity": row["diversity"],
                "reward": row["reward"],
                "copied": row["copied"],
                "timed_out": row["timed_out"],
                **{
                    prefix: _four_decimals(fleets.get(prefix))
                    for prefix in FLEETS
                },
            }
            writer.writerow(written)
    return path


def _case_summary(rows: list[dict]) -> list[dict]:
    groups: dict[tuple[float, float], list[dict]] = {}
    for row in rows:
        groups.setdefault((row["difficulty"], row["time_limit"]), []).append(row)
    summary = []
    for difficulty, time_limit in sorted(groups):
        group = groups[(difficulty, time_limit)]
        count = len(group)
        pack_values = []
        for row in group:
            pack_values.extend(value for value in row["fleets"].values() if value is not None)
        summary.append(
            {
                "difficulty": difficulty,
                "time_limit": time_limit,
                "vertices": group[0].get("case_vertices") or "",
                "rounds": count,
                "mean_reward": round(sum(row["reward"] for row in group) / count, 4),
                "pack_mean_reward": round(sum(pack_values) / len(pack_values), 4) if pack_values else None,
                "winning_size": sum(1 for row in group if row["optimality"] >= 0.999),
                "timed_out": sum(1 for row in group if row["timed_out"]),
                "invalid": sum(1 for row in group if row["optimality"] <= 0),
            }
        )
    return summary


def _print_report(report: dict) -> None:
    rounds = report["rounds"]
    print()
    print(f"rounds            {rounds}")
    print(f"your mean reward  {report['mean_reward']:.3f}    new-hotkey score")
    if report["pack_mean_reward"] is not None:
        print(f"six-coldkey mean  {report['pack_mean_reward']:.3f}    same rounds, recomputed")
    print(f"winning size      {report['winning_size']}/{rounds}")
    print(f"one vertex short  {report['one_short']}/{rounds}")
    print(f"same vertex list  {report['copied']}/{rounds}")
    print(f"too late          {report['timed_out']}/{rounds}")
    print(f"invalid           {report['invalid']}/{rounds}")
    print("by difficulty and time limit:")
    for case in report["cases"]:
        pack = f"{case['pack_mean_reward']:.3f}" if case["pack_mean_reward"] is not None else "    "
        print(
            f"  d {case['difficulty']:.1f}  {case['vertices']:<7}  {case['time_limit']:4.1f}s  "
            f"you {case['mean_reward']:.3f}  pack {pack}  "
            f"best {case['winning_size']}/{case['rounds']}  "
            f"late {case['timed_out']}  invalid {case['invalid']}"
        )
    print("coldkeys on these rounds:")
    for prefix, value in report["fleets"].items():
        shown = f"{value:.3f}" if value is not None else "not invited"
        print(f"  {prefix}  {shown}")
    print()
    mean = report["mean_reward"]
    if mean >= 2.75 and report["copied"] <= max(1, rounds // 10):
        print("This average is in the top band. A new hotkey showing it would start ahead of the pack.")
    elif mean < 2.5:
        print("This average is in the bottom band. A new hotkey showing it would publish near weight 0.")
    else:
        print("This average sits with the pack. Unique winning-size sets are what move it toward 2.80.")
    print(f"saved {report['saved']}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Score the miner on the fetched CliqueAI rounds. Does not download."
    )
    parser.add_argument(
        "--difficulty",
        action="append",
        type=float,
        default=None,
        help="Only score these difficulties (repeatable), e.g. --difficulty 0.7 --difficulty 0.8",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_BACKTEST_SEED,
        help=f"Fixed RNG base seed (default {DEFAULT_BACKTEST_SEED}). Parallel like live; use 0 for random.",
    )
    args = parser.parse_args()
    difficulties = set(args.difficulty) if args.difficulty else None
    seed = None if args.seed == 0 else int(args.seed)
    multiprocessing.freeze_support()
    report = run_backtest(difficulties=difficulties, seed=seed)
    _print_report(report)


if __name__ == "__main__":
    main()
