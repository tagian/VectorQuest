def write_query_result(f, query_id, approx_ids, approx_dists, true_dists_for_approx, range_neighbors):

    f.write("[Neural LSH]\n") if query_id == 0 else None
    f.write(f"Query: {query_id}\n")

    for i, (nid, d_approx, d_true) in enumerate(
        zip(approx_ids, approx_dists, true_dists_for_approx), start=1
    ):
        f.write(f"Nearest neighbor-{i}: {nid}\n")
        f.write(f"distanceApproximate: {float(d_approx)}\n")
        f.write(f"distanceTrue: {float(d_true)}\n")

    if range_neighbors:
        f.write("R-near neighbors:\n")
        for rid in range_neighbors:
            f.write(f"{rid}\n")
    f.write("\n")

def write_query_stats(f, avg_af, avg_recall, avg_t_approx, avg_t_true, qps):
    f.write(f"Average Approximation Factor: {avg_af}\n")
    f.write(f"Average Recall@N: {avg_recall}\n")
    f.write(f"Queries Per Second (QPS): {qps}\n")
    f.write(f"Average Time Approximate Search (s): {avg_t_approx}\n")
    f.write(f"Average Time True Distance Computation (s): {avg_t_true}\n")
