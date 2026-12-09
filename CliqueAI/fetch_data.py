"""Download a fixed backtest set, several rounds per difficulty and time limit.

The live validator draws one of four graph sizes, then one time limit for
that size. This walks the two public notebooks until every one of those
19 cells has the requested number of saved rounds (default 5 → 95 graphs).
The backtest reads ``problems/dataset.json`` and does not download again.

Run from the repo root:

    python -m CliqueAI.fetch_data
    python -m CliqueAI.fetch_data --per-cell 5 --lookback 800

``--lookback 0`` rebuilds the dataset from rounds already on disk.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

WANDB = "https://api.wandb.ai/graphql"
PROBLEMS = Path(__file__).resolve().parent / "problems"
LOGGERS = {"5EHGayLm": 0, "5CJmEokT": 233}
# Same table as CliqueAI/selection/problem_selector.py.
CASES = (
    (0.7, "290-300", (6.0, 7.5, 10.0, 15.0, 30.0)),
    (0.8, "490-500", (6.0, 7.5, 10.0, 15.0, 30.0)),
    (0.9, "690-700", (6.0, 7.5, 10.0, 15.0, 30.0)),
    (1.0, "890-900", (7.5, 10.0, 15.0, 30.0)),
)


def _gql(query: str, variables: dict) -> dict:
    body = json.dumps({"query": query, "variables": variables}).encode()
    request = urllib.request.Request(
        WANDB,
        data=body,
        headers={"Content-Type": "application/json", "User-Agent": "cliqueai-fetch-backtest"},
    )
    with urllib.request.urlopen(request, timeout=40) as response:
        payload = json.loads(response.read().decode())
    if payload.get("errors"):
        raise RuntimeError(payload["errors"][0].get("message") or "history failed")
    return payload


def _running_runs() -> list[tuple[str, int]]:
    payload = _gql(
        """
        query {
          project(name: "CliqueAI", entityName: "toptensor-ai") {
            runs(first: 8, filters: "{\\"state\\":\\"running\\"}") {
              edges { node { name historyLineCount } }
            }
          }
        }
        """,
        {},
    )
    found = []
    for edge in payload["data"]["project"]["runs"]["edges"]:
        node = edge["node"]
        found.append((node["name"], int(node["historyLineCount"])))
    return found


def _cache_file(run: str, step: int) -> Path:
    digest = hashlib.sha1(run.encode()).hexdigest()[:10]
    return PROBLEMS / f"{digest}_{step}.json"


def match_case(difficulty: float, time_limit: float) -> tuple[float, float] | None:
    for case_difficulty, _vertices, limits in CASES:
        if abs(difficulty - case_difficulty) > 0.05:
            continue
        for limit in limits:
            if abs(time_limit - limit) < 0.05:
                return case_difficulty, limit
    return None


def _download_step(run: str, step: int) -> dict | None:
    payload = _gql(
        """
        query($name: String!, $min: Int64!, $max: Int64!) {
          project(name: "CliqueAI", entityName: "toptensor-ai") {
            run(name: $name) { history(minStep: $min, maxStep: $max) }
          }
        }
        """,
        {"name": run, "min": step, "max": step + 1},
    )
    raw_rows = payload["data"]["project"]["run"]["history"] or []
    if not raw_rows:
        return None
    row = json.loads(raw_rows[0]) if isinstance(raw_rows[0], str) else raw_rows[0]
    adjacency = row.get("adjacency_list") or []
    if not adjacency:
        return None
    answers = row.get("miner_ans") or []
    coldkeys = row.get("miner_coldkeys") or []
    uids = row.get("miner_uids") or []
    miners = []
    for index, uid in enumerate(uids):
        answer = answers[index] if index < len(answers) and isinstance(answers[index], list) else []
        try:
            clique = [int(vertex) for vertex in answer]
        except (TypeError, ValueError):
            clique = []
        miners.append(
            {
                "uid": int(uid),
                "coldkey": coldkeys[index] if index < len(coldkeys) else "",
                "answer": clique,
            }
        )
    graph = []
    for neighbors in adjacency:
        try:
            graph.append([int(vertex) for vertex in neighbors])
        except (TypeError, ValueError):
            return None
    prefix = run.split("-", 1)[0][:8]
    return {
        "run": run,
        "logger_uid": LOGGERS.get(prefix),
        "step": step,
        "uuid": str(row.get("uuid") or ""),
        "timestamp": float(row.get("timestamp") or row.get("_timestamp") or 0),
        "difficulty": float(row.get("difficulty") or 0),
        "time_limit": float(row.get("time_limit") or 0),
        "number_of_nodes": int(row.get("number_of_nodes") or len(graph)),
        "adjacency_list": graph,
        "miners": miners,
    }


def _empty_cells() -> dict[tuple[float, float], list[str]]:
    cells: dict[tuple[float, float], list[str]] = {}
    for difficulty, _vertices, limits in CASES:
        for limit in limits:
            cells[(difficulty, limit)] = []
    return cells


def _take(cells: dict[tuple[float, float], list[str]], problem: dict, name: str, per_cell: int) -> bool:
    case = match_case(problem["difficulty"], problem["time_limit"])
    if case is None:
        return False
    chosen = cells[case]
    if len(chosen) >= per_cell or name in chosen:
        return False
    chosen.append(name)
    return True


def _load_saved(path: Path) -> dict | None:
    try:
        problem = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(problem, dict) or "adjacency_list" not in problem:
        return None
    return problem


def _write_dataset(cells: dict[tuple[float, float], list[str]], per_cell: int) -> None:
    cases = []
    for difficulty, vertices, limits in CASES:
        for limit in limits:
            cases.append(
                {
                    "difficulty": difficulty,
                    "vertices": vertices,
                    "time_limit": limit,
                    "files": cells[(difficulty, limit)],
                }
            )
    payload = {"per_cell": per_cell, "cases": cases}
    (PROBLEMS / "dataset.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _print_cells(cells: dict[tuple[float, float], list[str]], per_cell: int) -> None:
    missing = []
    print()
    for difficulty, vertices, limits in CASES:
        for limit in limits:
            count = len(cells[(difficulty, limit)])
            state = "ok" if count >= per_cell else "missing"
            print(f"  d {difficulty:.1f}  {vertices}  {limit:4.1f}s  {count}/{per_cell}  {state}")
            if count < per_cell:
                missing.append(f"d {difficulty:.1f} {limit:.1f}s")
    print(f"saved {PROBLEMS / 'dataset.json'}")
    if missing:
        print("still open: " + ", ".join(missing))
        print("Run again with a larger --lookback to fill the open cells.")


def fetch(per_cell: int, lookback: int) -> None:
    PROBLEMS.mkdir(parents=True, exist_ok=True)
    cells = _empty_cells()
    for path in sorted(PROBLEMS.glob("*.json")):
        if path.name in ("dataset.json", "report.json"):
            continue
        problem = _load_saved(path)
        if problem is not None:
            _take(cells, problem, path.name, per_cell)

    filled = sum(len(names) >= per_cell for names in cells.values())
    print(f"on disk {filled}/{len(cells)} cells already have {per_cell}")
    if lookback > 0 and filled < len(cells):
        runs = _running_runs()
        if not runs:
            raise RuntimeError("No validator is publishing rounds right now.")
        queues = []
        for run, count in runs:
            prefix = run.split("-", 1)[0][:8]
            newest = max(0, count - 2)
            oldest = max(0, newest - lookback + 1)
            print(f"logger {prefix} uid {LOGGERS.get(prefix, '?')} steps {newest} down to {oldest}")
            queues.append((run, list(range(newest, oldest - 1, -1))))
        seen = 0
        while any(queues) and filled < len(cells):
            for run, steps in queues:
                if not steps or filled >= len(cells):
                    continue
                step = steps.pop(0)
                path = _cache_file(run, step)
                seen += 1
                if path.exists():
                    problem = _load_saved(path)
                else:
                    print(f"  download {run.split('-', 1)[0][:8]} step {step}")
                    problem = _download_step(run, step)
                    if problem is None:
                        continue
                    path.write_text(json.dumps(problem), encoding="utf-8")
                if problem is not None and _take(cells, problem, path.name, per_cell):
                    filled = sum(len(names) >= per_cell for names in cells.values())
                    case = match_case(problem["difficulty"], problem["time_limit"])
                    print(f"    kept d {case[0]:.1f} {case[1]:.1f}s  ({filled}/{len(cells)} cells)")
        print(f"looked at {seen} steps")

    _write_dataset(cells, per_cell)
    _print_cells(cells, per_cell)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download backtest rounds per difficulty and time limit (19 cells)."
    )
    parser.add_argument(
        "--per-cell",
        type=int,
        default=5,
        help="Rounds to keep for each difficulty and time limit (default 5 → up to 95 graphs).",
    )
    parser.add_argument(
        "--lookback",
        type=int,
        default=800,
        help="How many recent steps to scan on each logger. 0 uses only files already downloaded.",
    )
    args = parser.parse_args()
    if args.per_cell < 1:
        raise SystemExit("--per-cell must be at least 1")
    if args.lookback < 0:
        raise SystemExit("--lookback must be 0 or more")
    fetch(args.per_cell, args.lookback)


if __name__ == "__main__":
    main()
