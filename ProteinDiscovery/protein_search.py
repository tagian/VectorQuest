import argparse
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import List, Tuple

from protein_search_helpers.metrics import aggregate_recall, results_from_blast
from protein_search_helpers.types import DEFAULT_WORKDIR, SUPPORTED_METHODS, MethodRunResult
from protein_search_helpers.io import build_id_index_maps_from_dat, format_summary_table, format_topk_table, load_blast_results, parse_knn_output_file, read_dat_ids
from protein_search_helpers.wrappers import run_classic_method, run_neural_method

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-d", "--db", required=True, type=Path, help="Embeddings database file (e.g., protein_vectors.dat)")
    ap.add_argument("-q", "--queries", required=True, type=Path, help="Queries using embedding form (targets.dat)") #might change it to match doc
    ap.add_argument("-o", "--out", required=True, type=Path, help="Output report file (results.txt)")
    ap.add_argument("-method", "--method", required=True, choices=SUPPORTED_METHODS, help="Method to run")
    ap.add_argument("-N", "--knn", default=50, type=int, help="Nearest neighbors to search for")
    ap.add_argument("--topk_print", default=15, type=int, help="Top-K neighbors to print per query")
    ap.add_argument("--workdir", default=DEFAULT_WORKDIR, type=Path, help="Working directory for method outputs")
    ap.add_argument("--blast_tsv", default=Path("blast_results.tsv"), type=Path, help="BLAST results TSV")

    args = ap.parse_args()

    if args.method == "all":
        methods = ["lsh", "hypercube", "ivfflat", "ivfpq", "neural"] 
    else:
        methods = [args.method]

    args.workdir.mkdir(parents=True, exist_ok=True)

    db_ids_by_index, _ = build_id_index_maps_from_dat(args.db)          #work only with index->real id map 
    query_ids_by_index, _ = build_id_index_maps_from_dat(args.queries)  #work only with index->real id map 

    query_ids = query_ids_by_index
    if not query_ids:
        print("[ERROR] No query IDs found in targets file.", file=sys.stderr)
        return 2

    if not args.blast_tsv.exists():
        print(f"[ERROR] BLAST TSV not found: {args.blast_tsv}", file=sys.stderr)
        return 2
    blast = load_blast_results(args.blast_tsv)

    method_results: List[MethodRunResult] = []
    summary_rows: List[Tuple[str, float, float, float]] = []

    for method in methods:
        method_out = args.workdir / f"{method}_out.txt"

        if method == "neural":
            neural_index_dir = args.workdir / "neural_index"
            run_neural_method(args.db, args.queries, neural_index_dir, method_out, args.knn)
        else:
            run_classic_method(method, args.db, args.queries, method_out, args.knn)

        tpq, qps, neighbors_by_query = parse_knn_output_file(method_out, args.knn, #neigbors_by_query contains real ids
                query_ids_by_index=query_ids_by_index,
                db_ids_by_index=db_ids_by_index,)

        rec = aggregate_recall(neighbors_by_query, blast, args.knn)

        method_results.append(MethodRunResult(method=method, neighbors_by_query=neighbors_by_query))
        summary_rows.append((method, tpq, qps, rec))

    lines: List[str] = []

    lines.append("SUMMARY")
    lines.append(format_summary_table(summary_rows))

    for qid in query_ids:
        lines.append(f"Query Protein: {qid}")
        lines.append(f"N = {args.knn} ")
        lines.append("")

        for mr in method_results:
            neighs = mr.neighbors_by_query.get(qid, []) 
            blast_set, blast_ident = results_from_blast(blast, qid, neighs, args.knn) # I print based on aprox knn neighbors, not blast
            lines.append(format_topk_table(method=mr.method, query_id=qid, neighbors=neighs, blast_set=blast_set, blast_ident=blast_ident, topk_print=args.topk_print,))

        lines.append("")
        lines.append("=" * 80)
        lines.append("")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines), encoding="utf-8")
    print(f"[OK] Wrote report to: {args.out}")
    return 0


if __name__ == "__main__":
    main()
