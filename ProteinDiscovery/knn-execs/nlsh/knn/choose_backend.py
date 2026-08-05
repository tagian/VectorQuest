import os
import numpy as np
from typing import Sequence
from graph.types import DirectedGraph
from sklearn.neighbors import NearestNeighbors
import subprocess

from knn.knn_profiles import KNN_PROFILES, AlgorithmName, DataType, _build_output_filename

#Backend selection: Either sklearn or executable (LSH, IVFFlat, HyperCube, IVFPQ)

def build_knn_with_sklearn(data: np.ndarray, k: int) -> DirectedGraph:
    n = data.shape[0]
    graph: DirectedGraph = {i: [] for i in range(n)}
    
    nbrs = NearestNeighbors(n_neighbors=k + 1, algorithm="brute", n_jobs=-1)
    nbrs.fit(data)
    distances, indices = nbrs.kneighbors(data)

    for i in range(n):
        # indices[i][0] is i itself
        for j_idx in indices[i][1:]:
            graph[i].append(int(j_idx))

    return graph

#Run ./search with a profile selected by (algorithm, data_type).
#Returns the generated output file path.
#algorithm: "lsh" | "hypercube" | "ivfflat" | "ivfpq"
def run_knn_executable(exec_path: str, data_file: str, query_file: str,
                        algorithm: AlgorithmName, data_type: DataType, knn: int, extra_args: Sequence[str] | None = None, ) -> str: 

    if exec_path is None:
        raise ValueError("--knn_exec must be provided when knn_backend=exec")
    
    try:
        profile_args = KNN_PROFILES[algorithm][data_type]
    except KeyError:
        raise ValueError(f"No profile defined for algorithm={algorithm}, data_type={data_type}")

    output_file = _build_output_filename(data_file=data_file, query_file=query_file, algorithm=algorithm, data_type=data_type, knn=knn, profile_args=profile_args)

    if os.path.exists(output_file):
        print(f"Output file from knn execution already exists, skipping run: {output_file}")
        return output_file

    cmd = [
        exec_path,
        "-d", data_file,
        "-q", query_file,
        "-o", output_file,
        "-brute", "false",
    ]

    algo_knn_part = ["-N", str(knn + 1)] # +1 to avoid self-match

    cmd += algo_knn_part
    cmd += profile_args

    if extra_args:
        cmd += list(extra_args)
    

    print("Running k-NN executable:", " ".join(cmd))
    subprocess.run(cmd, check=True)

    return output_file

def parse_exec_knn_output(output_file: str) -> DirectedGraph:
    graph: DirectedGraph = {}
    current_query: int | None = None

    with open(output_file, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            if line.startswith("Finished KNN results"):
                break
            
            if line.startswith("Query:"):
                try:
                    _, rest = line.split(":", 1)
                    rest = rest.strip()
                    q_str, _, neigh_str = rest.partition("->")
                    current_query = int(q_str.strip())
                except (IndexError, ValueError):
                    raise ValueError(f"Could not parse query line: {line}")
                neighbors = []
                if neigh_str:
                    for token in neigh_str.split(","):
                        token = token.strip()
                        if not token:
                            continue
                        try:
                            img_id = int(token)
                        except ValueError:
                            raise ValueError(f"Could not parse neighbor id '{token}' in line: {line}")
                        if img_id != current_query:  # ditch NN to itself
                            neighbors.append(img_id)

                graph[current_query] = neighbors
    return graph

def build_knn_with_exec(exec_path: str,
                        data_file: str,
                        query_file: str,
                        algorithm: AlgorithmName,
                        data_type: DataType,
                        knn: int,
                        ) -> DirectedGraph:
    output_file = run_knn_executable(exec_path, data_file, query_file, algorithm, data_type, knn)
    graph = parse_exec_knn_output(output_file)
    return graph
