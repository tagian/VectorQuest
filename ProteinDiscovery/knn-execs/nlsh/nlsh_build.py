import numpy as np
import kahip

from NLP_model.train import train_classifier
from graph.csr import to_csr_for_kahip
from graph.types import DirectedGraph, UndirectedGraph
from graph.undirected import make_undirected_and_weighted
from index.inverted import build_inverted_file
from index.save_load import save_index
from knn.choose_backend import build_knn_with_exec, build_knn_with_sklearn
from data.parsers import get_args_build, load_dataset


def main():
    args = get_args_build()

    data = load_dataset(args.data, args.data_type)
    if args.dcount > 0:
        data = data[: args.dcount]
    n, d = data.shape
    print(f"Loaded dataset: {n} points in {d}-D")

    if args.knn_backend == "sklearn":
        print("Using sklearn backend for k-NN")
        directed_graph: DirectedGraph = build_knn_with_sklearn(data, args.knn)
    else:
        if (args.knn_exec is None) or (args.knn_exec == ""):
            raise ValueError("--knn_exec must be provided when knn_backend is not sklearn")
        print("Using executable backend for k-NN")
        directed_graph: DirectedGraph = build_knn_with_exec(
            exec_path=args.knn_exec,
            data_file=args.data,
            query_file=args.data, #onpurpose
            algorithm=args.knn_backend,
            data_type=args.data_type,
            knn=args.knn,
        )

    undirected_graph: UndirectedGraph = make_undirected_and_weighted(directed_graph)

    xadj, adjncy, adjcwgt, vwgt = to_csr_for_kahip(undirected_graph)

    edgecut, labels = kahip.kaffpa(
        vwgt,
        xadj,
        adjcwgt,
        adjncy,
        args.kahip_blocks,
        args.imbalance,
        0,
        args.seed,
        args.kahip_mode)
    
    labels = np.asarray(labels, dtype=np.int32)
    model = train_classifier(data, labels, args)
    inverted_file = build_inverted_file(labels)
    save_index(args.index_path, model, inverted_file, labels, args)

if __name__ == "__main__":
    main()


