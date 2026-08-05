from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List


@dataclass
class Neighbor:
    rank: int
    neighbor_id: str
    l2: float


@dataclass
class MethodRunResult:
    method: str
    neighbors_by_query: Dict[str, List[Neighbor]]


@dataclass
class BlastHit:
    subject_id: str
    pident: float


SUPPORTED_METHODS = ["lsh", "hypercube", "ivfflat", "ivfpq", "neural", "all"]
DEFAULT_WORKDIR = Path("./_protein_search_runs")
KNN_DIR = Path("./knn-execs")
