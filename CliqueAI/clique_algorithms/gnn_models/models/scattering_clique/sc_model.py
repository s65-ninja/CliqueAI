import numpy as np
import scipy.sparse as sp
import torch

from .packages.gnn import GNN
from .packages.utils import compute_node_features, sparse_coo
from .packages.sampler import getclique


def _undirected_edge_index(edge_list: list[list[int]]) -> torch.Tensor:
    """Both directions of each edge, with duplicate pairs removed."""
    edges = torch.tensor(edge_list, dtype=torch.long).t().contiguous()
    paired = torch.cat((edges, edges.flip(0)), dim=1).t()
    return torch.unique(paired, dim=0).t().contiguous()


def _adjacency_matrix(edge_index: torch.Tensor, num_nodes: int):
    row = edge_index[0].detach().cpu().numpy()
    col = edge_index[1].detach().cpu().numpy()
    data = np.ones(row.shape[0], dtype=np.float32)
    return sp.coo_matrix((data, (row, col)), shape=(num_nodes, num_nodes))


class ScatteringCliqueModel:
    def __init__(self, checkpoint_path: str, device: str = "cpu"):
        self.checkpoint_path = checkpoint_path
        self.device = device
        self.model = self.__load_model()

    def __load_model(self):
        model = GNN(
            input_dim=3,
            hidden_dim=8,
            output_dim=1,
            n_layers=4,
        )
        model.load_state_dict(
            torch.load(self.checkpoint_path, map_location=self.device)
        )
        model.eval()
        return model

    def prepare_data(self, num_nodes: int, adjacency_list: list[list]):
        dict_of_lists = {i: adjacency_list[i] for i in range(num_nodes)}
        edge_list = [
            [i, j] for i, neighbors in dict_of_lists.items() for j in neighbors if j > i
        ]
        edge_index = _undirected_edge_index(edge_list)
        feature_vector = compute_node_features(edge_list, num_nodes)
        x = torch.tensor(feature_vector, dtype=torch.float)
        return x, edge_index

    def edge_index_to_sparse(self, edge_index, num_nodes, device):
        """
        Convert edge_index to sparse adjacency tensor on given device.
        """
        values = torch.ones(edge_index.size(1), device=device)
        adj = sparse_coo(edge_index, values, (num_nodes, num_nodes))
        return adj.coalesce()

    def predict_iter(self, num_nodes: int, adjacency_list: list[list[int]]) -> list[int]:
        x, edge_index = self.prepare_data(num_nodes, adjacency_list)
        x, edge_index = x.to(self.device), edge_index.to(self.device)

        adj = self.edge_index_to_sparse(edge_index, num_nodes, device=self.device)
        adjmatrix = _adjacency_matrix(edge_index, num_nodes)

        output = self.model(x, adj, moment=1, device=self.device)

        num_walkers = min(10, num_nodes)
        sample_length = min(90, num_nodes)

        for w in range(num_walkers):
            yield getclique(adjmatrix, output.cpu(), w, sample_length)

    def predict(self, num_nodes: int, adjacency_list: list[list[int]]) -> list[list[int]]:
        return [list(map(int, c)) for c in self.predict_iter(num_nodes, adjacency_list)]