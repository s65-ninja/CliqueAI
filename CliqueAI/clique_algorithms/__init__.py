from .competitive_algorithm import competitive_clique_algorithm
from .networkx_algorithm import networkx_algorithm

try:  # GNN path needs torch/igraph; the competitive (C++) path does not.
    from .gnn_algorithm import scattering_clique_algorithm
except ImportError:  # pragma: no cover - optional heavy deps
    scattering_clique_algorithm = None

__all__ = [
    "competitive_clique_algorithm",
    "scattering_clique_algorithm",
    "networkx_algorithm",
]
