"""Opt-in coordination between the SAME operator's own miner hotkeys.

Each hotkey runs its own miner process. A validator round sends the same graph
to every selected hotkey, so our processes can agree on who returns what:

1. Shared solve: the first of our processes to see a round becomes its leader,
   solves it once and publishes the ranked max cliques. The others wait for
   that list instead of each running a full multi-thread solve on the same CPU.
2. Distinct answers: each process claims a clique from the ranked list. Claims
   go round-robin (every clique once, then every clique a second time, ...),
   so with more hotkeys than max cliques the copies are spread evenly.

Only our own processes' state is used, never other miners' answers. Enable by
pointing every miner process at the same directory (a shared mount when the
hotkeys run on several machines):

    CLIQUEAI_COORD_DIR=/var/tmp/cliqueai-claims

All files are created atomically (O_CREAT | O_EXCL, os.replace) and pruned
after 15 minutes.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Callable, Optional

_PRUNE_AGE_SECONDS = 15 * 60
_PRUNE_EVERY_SECONDS = 60.0
_POLL_SECONDS = 0.02
# The leader stops this much before the round budget: a solve call overshoots
# its limit by up to ~0.25 s on 1000-node graphs (edge marshalling), and
# followers must have the list before their own deadline.
_LEADER_MARGIN = 0.5
# Short solve a follower runs itself if the leader died.
_FALLBACK_SOLVE = 0.3
_MAX_LEVELS = 512
_last_prune = 0.0

SolveRanked = Callable[[float], list[list[int]]]


def coord_dir() -> Optional[Path]:
    raw = os.environ.get("CLIQUEAI_COORD_DIR", "").strip()
    return Path(raw) if raw else None


def graph_key(number_of_nodes: int, adjacency_list: list[list[int]]) -> str:
    """Round identity shared by all own processes: n, degree sequence, a few rows.

    Validators relabel vertices per round, so different rounds give different keys.
    """
    h = hashlib.sha1(str(number_of_nodes).encode())
    h.update(",".join(str(len(neighbors)) for neighbors in adjacency_list).encode())
    for neighbors in adjacency_list[:8]:
        h.update(("|" + ",".join(map(str, sorted(neighbors)))).encode())
    return h.hexdigest()[:20]


def _clique_key(clique: list[int]) -> str:
    return hashlib.sha1(",".join(map(str, sorted(clique))).encode()).hexdigest()[:16]


def _create_exclusive(path: Path) -> bool:
    try:
        fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.close(fd)
    return True


def _prune(directory: Path) -> None:
    global _last_prune
    now = time.time()
    if now - _last_prune < _PRUNE_EVERY_SECONDS:
        return
    _last_prune = now
    for path in directory.iterdir():
        try:
            if now - path.stat().st_mtime > _PRUNE_AGE_SECONDS:
                path.unlink()
        except OSError:
            pass


def claim_balanced(directory: Path, round_key: str, ranked: list[list[int]]) -> list[int]:
    """Claim the best-ranked clique with the fewest claims so far among our processes."""
    if not ranked:
        return []
    for level in range(_MAX_LEVELS):
        for clique in ranked:
            if _create_exclusive(directory / f"{round_key}_{_clique_key(clique)}_{level}.claim"):
                return clique
    return ranked[0]


def _publish(directory: Path, round_key: str, ranked: list[list[int]]) -> None:
    tmp = directory / f"{round_key}.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(ranked))
    os.replace(tmp, directory / f"{round_key}.ranked.json")


def _wait_for_list(path: Path, deadline: float) -> Optional[list[list[int]]]:
    while True:
        if path.exists():
            try:
                return json.loads(path.read_text())
            except (OSError, ValueError):
                pass  # caught mid-replace on some filesystems; retry
        if time.monotonic() >= deadline:
            return None
        time.sleep(_POLL_SECONDS)


def coordinated_clique(
    directory: Path,
    round_key: str,
    budget: float,
    solve_ranked: SolveRanked,
) -> list[int]:
    """Return this process's clique for the round (see module docstring)."""
    start = time.monotonic()
    directory.mkdir(parents=True, exist_ok=True)
    _prune(directory)
    list_path = directory / f"{round_key}.ranked.json"
    if _create_exclusive(directory / f"{round_key}.lead"):
        ranked = solve_ranked(max(0.2, budget - _LEADER_MARGIN))
        try:
            _publish(directory, round_key, ranked)
        except OSError:
            pass
    else:
        ranked = _wait_for_list(list_path, start + budget)
        if not ranked:
            # Leader died or is far behind: short solve of our own.
            ranked = solve_ranked(max(0.1, min(_FALLBACK_SOLVE, budget)))
    return claim_balanced(directory, round_key, ranked)
