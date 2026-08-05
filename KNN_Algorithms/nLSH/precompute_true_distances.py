import os
import time
import numpy as np
from sklearn.neighbors import NearestNeighbors
from typing import Tuple
from data.parsers import load_dataset, parse_argsTD, parse_argsTD


def compute_true_neighbors(data: np.ndarray, queries: np.ndarray, K: int, metric: str = "euclidean", ) -> Tuple[np.ndarray, np.ndarray, float]:
    n_data, dim = data.shape
    n_queries = queries.shape[0]
    print(f"  Data:    {n_data} points in {dim}-D")
    print(f"  Queries: {n_queries} points")
    print(f"  Computing top-{K} neighbors with metric='{metric}' (brute force)...")

    nn = NearestNeighbors(
        n_neighbors=K,
        algorithm="brute",
        metric=metric,
        n_jobs=-1,
    )
    nn.fit(data)

    start = time.time()
    dists, indices = nn.kneighbors(queries, return_distance=True)
    end = time.time()

    elapsed = end - start
    qps = n_queries / elapsed if elapsed > 0 else 0.0

    indices = indices.astype(np.int32)
    dists = dists.astype(np.float32)
    
    return indices, dists, qps


def main():
    args = parse_argsTD()
    data = load_dataset(args.data, args.type)
    queries = load_dataset(args.query, args.type)
    # if args.qcount > 0:
    #     queries = queries[: args.qcount]

    indices_true, dists_true, qps = compute_true_neighbors(data, queries, K=args.knn, metric=args.metric)

    n_queries, K = indices_true.shape
    n_data = data.shape[0]

    out_dir = os.path.dirname(os.path.abspath(args.output))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    print(f"Saving true neighbors to {args.output} ...")
    np.savez(
        args.output,
        indices_true=indices_true,
        dists_true=dists_true,
        K=K,
        metric=args.metric,
        n_queries=n_queries,
        n_data=n_data,
        qps=qps
    )


if __name__ == "__main__":
    main()
