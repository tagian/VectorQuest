from typing import Dict
from graph.types import DirectedGraph, UndirectedGraph

# weight 2 for mutual, 1 for one-way
def make_undirected_and_weighted(directed: DirectedGraph) -> UndirectedGraph:

    adj_sets: Dict[int, set[int]] = {u: set(nbrs) for u, nbrs in directed.items()}
    undirected: UndirectedGraph = {}
    for u, nbrs in directed.items():
        undirected.setdefault(u, [])
        for v in nbrs:
            undirected.setdefault(v, [])
            if u > v:
                continue  # process each edge once
            mutual = u in adj_sets.get(v, ())
            weight = 2 if mutual else 1
            undirected[u].append((v, weight))
            undirected[v].append((u, weight))
    
    return undirected