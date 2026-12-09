"""ctypes loader for the native max-clique shared library."""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Optional

from .build_native import library_path

_LIB: Optional[ctypes.CDLL] = None
_LOAD_ERROR: Optional[str] = None


def _load() -> Optional[ctypes.CDLL]:
    global _LIB, _LOAD_ERROR
    if _LIB is not None:
        return _LIB
    if _LOAD_ERROR is not None:
        return None
    path = library_path()
    if not path.exists():
        _LOAD_ERROR = f"missing {path.name}; run: python -m CliqueAI.clique_algorithms.native.build_native"
        return None
    try:
        lib = ctypes.CDLL(str(path))
        lib.cliqueai_solve.argtypes = [
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
            ctypes.c_double,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
            ctypes.c_uint,
        ]
        lib.cliqueai_solve.restype = ctypes.c_int
        if hasattr(lib, "cliqueai_solve_ranked"):
            lib.cliqueai_solve_ranked.argtypes = lib.cliqueai_solve.argtypes
            lib.cliqueai_solve_ranked.restype = ctypes.c_int
        lib.cliqueai_max_nodes.argtypes = []
        lib.cliqueai_max_nodes.restype = ctypes.c_int
        _LIB = lib
        return _LIB
    except OSError as exc:
        _LOAD_ERROR = str(exc)
        return None


def cpp_available() -> bool:
    return _load() is not None


def cpp_status() -> str:
    if cpp_available():
        return f"ready ({library_path().name})"
    return _LOAD_ERROR or "unavailable"


def cpp_max_clique(
    number_of_nodes: int,
    adjacency_list: list[list[int]],
    time_limit: float,
    seed: Optional[int] = None,
) -> list[int]:
    lib = _load()
    if lib is None:
        raise RuntimeError(_LOAD_ERROR or "C++ backend unavailable")
    max_nodes = int(lib.cliqueai_max_nodes())
    if number_of_nodes <= 0:
        return []
    if number_of_nodes > max_nodes:
        raise RuntimeError(f"graph has {number_of_nodes} nodes; native max is {max_nodes}")

    edges: list[int] = []
    for u, neighbors in enumerate(adjacency_list):
        for v in neighbors:
            if v > u:
                edges.append(u)
                edges.append(v)
    edge_count = len(edges) // 2
    if edge_count == 0:
        return [0] if number_of_nodes else []

    # 0 = random base seed; nonzero fixes worker RNG seeds (still multi-thread).
    native_seed = 0 if seed is None else max(0, int(seed))

    edge_arr = (ctypes.c_int * len(edges))(*edges)
    out = (ctypes.c_int * number_of_nodes)()
    size = int(
        lib.cliqueai_solve(
            int(number_of_nodes),
            edge_arr,
            int(edge_count),
            float(time_limit),
            out,
            int(number_of_nodes),
            ctypes.c_uint(native_seed),
        )
    )
    if size < 0:
        raise RuntimeError("native cliqueai_solve failed")
    return [int(out[i]) for i in range(size)]


def cpp_ranked_cliques(
    number_of_nodes: int,
    adjacency_list: list[list[int]],
    time_limit: float,
    seed: Optional[int] = None,
    max_candidates: int = 512,
) -> list[list[int]]:
    """Solve once; return our ranked max cliques, best first (first == cpp_max_clique)."""
    lib = _load()
    if lib is None:
        raise RuntimeError(_LOAD_ERROR or "C++ backend unavailable")
    if not hasattr(lib, "cliqueai_solve_ranked"):
        return [cpp_max_clique(number_of_nodes, adjacency_list, time_limit, seed)]
    if number_of_nodes <= 0:
        return []
    if number_of_nodes > int(lib.cliqueai_max_nodes()):
        raise RuntimeError(f"graph has {number_of_nodes} nodes; native max is {lib.cliqueai_max_nodes()}")
    edges: list[int] = []
    for u, neighbors in enumerate(adjacency_list):
        for v in neighbors:
            if v > u:
                edges.append(u)
                edges.append(v)
    if not edges:
        return [[0]]
    native_seed = 0 if seed is None else max(0, int(seed))
    edge_arr = (ctypes.c_int * len(edges))(*edges)
    cap = max_candidates * (number_of_nodes + 1)
    out = (ctypes.c_int * cap)()
    written = int(
        lib.cliqueai_solve_ranked(
            int(number_of_nodes), edge_arr, len(edges) // 2, float(time_limit), out, cap,
            ctypes.c_uint(native_seed),
        )
    )
    if written < 0:
        raise RuntimeError("native cliqueai_solve_ranked failed")
    cliques: list[list[int]] = []
    i = 0
    while i < written:
        size = out[i]
        cliques.append([int(out[i + 1 + k]) for k in range(size)])
        i += 1 + size
    return cliques
