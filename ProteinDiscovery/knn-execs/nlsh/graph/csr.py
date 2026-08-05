from typing import Tuple
import numpy as np
from graph.types import UndirectedGraph

# xadj[i] = start index of neighbors of node i in adjncy
# adjncy: concatenated neighbor lists
# adjcwgt: corresponding edge weights
# vwgt: irrelevant here
def to_csr_for_kahip(graph: UndirectedGraph) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    # Map arbitrary node labels to 0..n-1, maybe overkill here
    nodes = sorted(graph.keys())
    n = len(nodes)
    label_to_id = {label: i for i, label in enumerate(nodes)}

    xadj = [0]
    adjncy = []
    adjcwgt = []

    for label in nodes:
        u = label_to_id[label]
        neighbors = graph[label]
        for v_label, w in neighbors:
            v = label_to_id[v_label]
            adjncy.append(v)
            adjcwgt.append(w)
        xadj.append(len(adjncy))

    xadj = np.array(xadj, dtype=np.int64)
    adjncy = np.array(adjncy, dtype=np.int64)
    adjcwgt = np.array(adjcwgt, dtype=np.int64)
    vwgt = np.ones(n, dtype=np.int64)

    return xadj, adjncy, adjcwgt, vwgt
