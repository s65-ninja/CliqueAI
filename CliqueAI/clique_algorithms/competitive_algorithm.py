"""Timed maximum-clique search aimed at CliqueAI contest graphs.

Prefers the C++ bitset backend when ``cliqueai_max_clique`` is built:

    python -m CliqueAI.clique_algorithms.native.build_native

Falls back to Numba multi-start local search if the native library is missing.
"""

from __future__ import annotations

import time
from typing import Optional

import numpy as np
try:
    from numba import njit
except ImportError:  # Native C++ path does not need numba; fallback runs as plain Python.

    def njit(*args, **kwargs):
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return lambda fn: fn


@njit(cache=True)
def _greedy(n: int, adj: np.ndarray, order: np.ndarray) -> np.ndarray:
    taken = np.zeros(n, dtype=np.uint8)
    alive = np.ones(n, dtype=np.uint8)
    size = 0
    for k in range(order.shape[0]):
        v = order[k]
        if alive[v] == 0:
            continue
        taken[v] = 1
        size += 1
        for u in range(n):
            if alive[u] != 0 and u != v and adj[v, u] == 0:
                alive[u] = 0
        alive[v] = 0
    out = np.empty(size, dtype=np.int32)
    j = 0
    for v in range(n):
        if taken[v] != 0:
            out[j] = v
            j += 1
    return out


@njit(cache=True)
def _extend(n: int, adj: np.ndarray, clique: np.ndarray) -> np.ndarray:
    c = clique.copy()
    size = c.shape[0]
    in_c = np.zeros(n, dtype=np.uint8)
    for i in range(size):
        in_c[c[i]] = 1
    changed = 1
    while changed == 1:
        changed = 0
        for v in range(n):
            if in_c[v] != 0:
                continue
            ok = 1
            for i in range(size):
                if adj[v, c[i]] == 0:
                    ok = 0
                    break
            if ok == 1:
                nxt = np.empty(size + 1, dtype=np.int32)
                for i in range(size):
                    nxt[i] = c[i]
                nxt[size] = v
                c = nxt
                size += 1
                in_c[v] = 1
                changed = 1
                break
    return c


@njit(cache=True)
def _local_search(
    n: int,
    adj: np.ndarray,
    degrees: np.ndarray,
    seed: np.ndarray,
    steps: int,
    seed_noise: float,
) -> np.ndarray:
    best = seed.copy()
    cur = seed.copy()
    for step in range(steps):
        size = cur.shape[0]
        added = 0
        best_add = -1
        best_add_deg = -1
        for v in range(n):
            member = 0
            for i in range(size):
                if cur[i] == v:
                    member = 1
                    break
            if member == 1:
                continue
            ok = 1
            for i in range(size):
                if adj[v, cur[i]] == 0:
                    ok = 0
                    break
            if ok == 1 and degrees[v] > best_add_deg:
                best_add = v
                best_add_deg = degrees[v]
        if best_add >= 0:
            nxt = np.empty(size + 1, dtype=np.int32)
            for i in range(size):
                nxt[i] = cur[i]
            nxt[size] = best_add
            cur = nxt
            if cur.shape[0] > best.shape[0]:
                best = cur.copy()
            continue

        if size == 0:
            order = np.argsort(-(degrees.astype(np.float64) + np.random.random(n) * seed_noise))
            cur = _greedy(n, adj, order.astype(np.int32))
            if cur.shape[0] > best.shape[0]:
                best = cur.copy()
            continue

        drop_idx = step % size
        base_size = size - 1
        if base_size == 0:
            cur = np.empty(0, dtype=np.int32)
            continue
        base = np.empty(base_size, dtype=np.int32)
        j = 0
        for i in range(size):
            if i != drop_idx:
                base[j] = cur[i]
                j += 1

        score = np.full(n, -1, dtype=np.int32)
        for v in range(n):
            skip = 0
            for i in range(base_size):
                if base[i] == v:
                    skip = 1
                    break
            if skip == 1:
                continue
            ok = 1
            for i in range(base_size):
                if adj[v, base[i]] == 0:
                    ok = 0
                    break
            if ok == 1:
                score[v] = degrees[v]
        cur = base.copy()
        while True:
            pick = -1
            pick_s = -1
            for v in range(n):
                if score[v] > pick_s:
                    pick_s = score[v]
                    pick = v
            if pick < 0:
                break
            size2 = cur.shape[0]
            nxt = np.empty(size2 + 1, dtype=np.int32)
            for i in range(size2):
                nxt[i] = cur[i]
            nxt[size2] = pick
            cur = nxt
            score[pick] = -1
            for v in range(n):
                if score[v] >= 0 and adj[v, pick] == 0:
                    score[v] = -1
        if cur.shape[0] > best.shape[0]:
            best = cur.copy()

        if step % 40 == 39:
            order = np.argsort(-(degrees.astype(np.float64) + np.random.random(n) * (seed_noise + 8.0)))
            cur = _greedy(n, adj, order.astype(np.int32))
            if cur.shape[0] > best.shape[0]:
                best = cur.copy()
    return _extend(n, adj, best)


def _adjacency_matrix(adjacency_list: list[list[int]]) -> tuple[np.ndarray, np.ndarray]:
    n = len(adjacency_list)
    adj = np.zeros((n, n), dtype=np.uint8)
    degrees = np.zeros(n, dtype=np.int32)
    for i, neighbors in enumerate(adjacency_list):
        for j in neighbors:
            if i != j:
                adj[i, j] = 1
        degrees[i] = int(adj[i].sum())
    return adj, degrees


def competitive_clique_algorithm(
    number_of_nodes: int,
    adjacency_list: list[list[int]],
    time_limit: Optional[float] = None,
    seed: Optional[int] = None,
) -> list[int]:
    """Search until ``time_limit`` seconds elapse, then return a maximal clique.

    Pass a nonzero ``seed`` to fix worker RNG seeds (backtest). Live mining should
    leave ``seed=None``. Both paths use the same multi-thread parallel search.
    """
    if number_of_nodes <= 0:
        return []
    # Default budget matches the shortest CliqueAI limit minus reply margin.
    budget = 5.0 if time_limit is None else max(0.2, float(time_limit))

    try:
        from CliqueAI.clique_algorithms.native import (
            cpp_available,
            cpp_max_clique,
            cpp_ranked_cliques,
        )

        if cpp_available() and number_of_nodes <= 1024:
            from CliqueAI.clique_algorithms.hotkey_coordination import (
                coord_dir,
                coordinated_clique,
                graph_key,
            )

            directory = coord_dir()
            if directory is not None:
                # Several of the operator's own hotkeys: one shared solve per
                # round, then each process claims a different clique.
                chosen = coordinated_clique(
                    directory,
                    graph_key(number_of_nodes, adjacency_list),
                    budget,
                    lambda t: cpp_ranked_cliques(
                        number_of_nodes, adjacency_list, time_limit=t, seed=seed
                    ),
                )
                return [int(v) for v in chosen]
            return [
                int(v)
                for v in cpp_max_clique(
                    number_of_nodes,
                    adjacency_list,
                    time_limit=budget,
                    seed=seed,
                )
            ]
    except Exception:
        # Fall through to the Python/Numba solver.
        pass

    return _numba_clique(number_of_nodes, adjacency_list, budget, seed=seed)


def _numba_clique(
    number_of_nodes: int,
    adjacency_list: list[list[int]],
    budget: float,
    seed: Optional[int] = None,
) -> list[int]:
    if seed is not None:
        np.random.seed(int(seed))

    adj, degrees = _adjacency_matrix(adjacency_list)
    n = number_of_nodes
    started = time.perf_counter()
    deadline = started + budget

    order = np.argsort(-degrees).astype(np.int32)
    best = _extend(n, adj, _greedy(n, adj, order))
    elites: list[tuple[int, ...]] = [tuple(sorted(int(v) for v in best))]

    round_id = 0
    while time.perf_counter() < deadline:
        left = deadline - time.perf_counter()
        if left < 0.02:
            break
        noise = 6.0 + (round_id % 7) * 3.0
        order = np.argsort(-(degrees.astype(np.float64) + np.random.random(n) * noise)).astype(
            np.int32
        )
        if n > 1:
            rot = int(np.random.randint(0, min(n, 180)))
            order = np.concatenate((order[rot:], order[:rot]))
        start_clique = _extend(n, adj, _greedy(n, adj, order))
        steps = int(max(80, min(8000, left * 3500)))
        cand = _local_search(n, adj, degrees, start_clique, steps, noise)
        key = tuple(sorted(int(v) for v in cand))
        if cand.shape[0] > best.shape[0]:
            best = cand
            elites = [key]
        elif cand.shape[0] == best.shape[0] and key not in elites and len(elites) < 48:
            elites.append(key)
        round_id += 1

    chosen = elites[int(np.random.randint(0, len(elites)))]
    return list(chosen)
