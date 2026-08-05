from time import time
import numpy as np
from NLP_model.predict import exact_search_over_candidates, gather_candidates, predict_bins, range_search_over_candidates
from index.save_load import load_index
from data.parsers import load_dataset, load_or_compute_true_dists, parse_args_search
from utils.build_output import write_query_result, write_query_stats
from utils.calculate_stats import compute_recall


def main():
    args = parse_args_search()

    if args.R is None and args.do_range:
        if args.type == "mnist":
            args.R = 2000.0
        else:
            args.R = 2800.0

    data = load_dataset(args.data, args.type)
    queries = load_dataset(args.query, args.type)

    n_data, dim = data.shape
    n_queries = queries.shape[0]

    print(f"Loaded dataset: {n_data} points in {dim}-D")
    print(f"Loaded queries: {n_queries} points")

    device = "cpu"
    model, inverted_file, metadata = load_index(args.index_path, device=device)

    indices_true, dists_true, true_qps = load_or_compute_true_dists(args,)

    af_list = []
    recall_list = []
    t_approx_list = []

    t_start_total = time()

    with open(args.output, "w") as f:
        for q_id, q in enumerate(queries):
            t0 = time()
            bins, bin_probs = predict_bins(model, q, top_T=args.T, device=device)
            candidates = gather_candidates(inverted_file, bins)
            approx_ids, approx_dists = exact_search_over_candidates(q, data, candidates, args.N)
            range_neighbors = range_search_over_candidates(q, data, candidates, args.R) if args.do_range else []
            t1 = time()

            t_approx = t1 - t0

            true_dists = dists_true[q_id]
            true_ids = indices_true[q_id]

            af = approx_dists[0] / true_dists[0] if len(approx_dists) > 0 and len(true_dists) > 0 else 0.0
            recall = compute_recall(approx_ids, true_ids)

            af_list.append(af)
            recall_list.append(recall)
            t_approx_list.append(t_approx)
            write_query_result(f=f,
                query_id=q_id,
                approx_ids=approx_ids,
                approx_dists=approx_dists,
                true_dists_for_approx=true_dists,
                range_neighbors=range_neighbors
            )

        avg_af = float(np.mean(af_list))
        avg_recall = float(np.mean(recall_list))
        avg_t_approx = float(np.mean(t_approx_list))
        avg_t_true = 1/true_qps if true_qps > 0 else -1.0
        elapsed_total = time() - t_start_total
        qps = (q_id + 1) / elapsed_total
        write_query_stats(f, avg_af, avg_recall, avg_t_approx, avg_t_true, qps)


    print("Search finished.")

if __name__ == "__main__":
    main()
