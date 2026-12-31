"""
The fairness metrics, and the helpers they share (clusterings of users or items).
"""

from collections import Counter
from typing import Dict, Optional, Set, Tuple

import numpy as np
import pandas as pd


def read_clustering(path: Optional[str]) -> Tuple[int, Dict]:
    """The clusters of a clustering file (`id<TAB>cluster`, clusters numbered from 0):
    their number and the cluster of every id; a single cluster of every id without a
    file (an empty mapping)."""
    if not path:
        return 1, {}
    clustering = pd.read_csv(path, sep="\t", header=None)
    return clustering[1].nunique(), dict(zip(clustering[0], clustering[1]))


def category_bias(category_sum: np.ndarray, total_sum: np.ndarray, item_clustering: Dict, item_n_clusters: int):
    """The share of every item category among the items of every user group, over the
    share of the category among all items."""
    clustering_count = Counter(item_clustering.values())
    PC = np.array([clustering_count.get(c, 0) / len(item_clustering) if item_clustering else 1
                   for c in range(item_n_clusters)])
    return ((category_sum.T / total_sum).T) / PC


def mean_absolute_difference(sums: np.ndarray, counts: np.ndarray) -> float:
    """The mean absolute difference between the averages of every pair of groups."""
    avg = sums / counts
    n_clusters = len(avg)
    return np.average([abs(avg[i] - avg[j]) for i in range(n_clusters) for j in range(i + 1, n_clusters)])


def read_item_groups(path: Optional[str]) -> Tuple[int, Dict[int, Set]]:
    """The item groups of a clustering file (`item<TAB>group`, groups numbered from 0):
    their number and the items of every group; a single empty group without a file."""
    if not path:
        return 1, {}
    clustering = pd.read_csv(path, sep="\t", header=None, names=["id", "cluster"])
    return clustering["cluster"].nunique(), clustering.groupby("cluster")["id"].apply(set).to_dict()


from .bias_disparity_br import BiasDisparityBR
from .bias_disparity_bs import BiasDisparityBS
from .bias_disparity_bd import BiasDisparityBD
from .user_mad_rating import UserMADrating
from .item_mad_rating import ItemMADrating
from .user_mad_ranking import UserMADranking
from .item_mad_ranking import ItemMADranking
from .reo import REO
from .rsp import RSP
