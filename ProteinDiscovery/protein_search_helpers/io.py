import csv
import math
from pathlib import Path
import struct
from typing import Dict, List, Optional, Set, Tuple
from protein_search_helpers.types import BlastHit, Neighbor


def load_blast_results(blast_tsv: Path) -> Dict[str, List[BlastHit]]:

    with blast_tsv.open("r", encoding="utf-8", errors="replace") as f:
        first = f.readline()
        f.seek(0)

        hits: Dict[str, List[BlastHit]] = {}

        reader = csv.reader(f, delimiter="\t")
        for row in reader:
            if not row or len(row) < 3:
                continue
            q, s, pident = row[0].strip(), row[1].strip(), row[2].strip()
            try:
                p = float(pident)
            except Exception:
                p = float("nan")
            hits.setdefault(q, []).append(BlastHit(subject_id=s, pident=p))

    return hits

def read_dat_ids(path: Path) -> List[str]:
    VEC_DIM = 320
    VEC_BYTES = VEC_DIM * 4

    ids: List[str] = []
    with open(path, "rb") as f:
        while True:
            raw = f.read(4)
            if not raw:
                break
            (L,) = struct.unpack("<I", raw)
            pid = f.read(L).decode("utf-8")
            f.seek(VEC_BYTES, 1)  # skip embedding
            ids.append(pid)
    return ids

def build_id_index_maps_from_dat(path: Path) -> tuple[List[str], Dict[str, int]]:
    ids_by_index = read_dat_ids(path)
    index_by_id = {pid: i for i, pid in enumerate(ids_by_index)}
    return ids_by_index, index_by_id

def format_summary_table(rows: List[Tuple[str, float, float, float]]) -> str:
    """
    rows: (method, tpq_seconds, qps, recall)
    """
    method_w = max(len("Method"), *(len(r[0]) for r in rows)) if rows else len("Method")

    def fmt_float(x: float, nd: int) -> str:
        if x is None or (isinstance(x, float) and math.isnan(x)):
            return "-"
        return f"{x:.{nd}f}"

    header = (
        f"{'Method':<{method_w}} | "
        f"{'Time/query (s)':>14} | "
        f"{'QPS':>10} | "
        f"{'Recall@N':>8}"
    )
    sep = "-" * len(header)

    out = []
    out.append(header)
    out.append(sep)

    for method, tpq, qps, rec in rows:
        out.append(
            f"{method:<{method_w}} | "
            f"{fmt_float(tpq, 6):>14} | "
            f"{fmt_float(qps, 3):>10} | "
            f"{fmt_float(rec, 3):>8}"
        )

    out.append(sep)
    return "\n".join(out)

def format_topk_table(method: str, query_id: str, neighbors: List["Neighbor"], blast_set: Set[str], blast_ident: Dict[str, float], topk_print: int,) -> str:
    out = []
    out.append(f"Method: {method}")
    out.append(f"Query: {query_id}")
    out.append("Rank | Neighbor ID |   L2 Dist | In BLAST Top-N? | BLAST Identity | Bio comment")
    out.append("-" * 86)

    def fmt_ident(x: float) -> str:
        if x is None or (isinstance(x, float) and math.isnan(x)):
            return "-"
        return f"{x:.1f}%"

    for n in neighbors[:topk_print]:
        in_topn = "Yes" if n.neighbor_id in blast_set else "No"
        ident = blast_ident.get(n.neighbor_id)
        bio_comment = ""

        out.append(
            f"{n.rank:>4} | "
            f"{n.neighbor_id:<11} | "
            f"{n.l2:>9.4f} | "
            f"{in_topn:^14} | "
            f"{fmt_ident(ident):>13} | "
            f"{bio_comment}"
        )

    out.append("")
    return "\n".join(out)

def parse_knn_output_file(path: Path, topk: int, query_ids_by_index, db_ids_by_index):

    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()

    neighbors_by_qid = {}
    qps = float("nan")
    tpq = float("nan")

    cur_qid = None
    cur_rank = None
    cur_dbidx = None
    cur_true = None
    cur_approx = None

    for line in lines:
        line = line.strip()
        if not line:
            continue

        if line.startswith("Query:"):
            parts = line.split(":")
            qidx = int(parts[1].strip())

            if 0 <= qidx < len(query_ids_by_index):
                cur_qid = query_ids_by_index[qidx]
                neighbors_by_qid.setdefault(cur_qid, [])
            else:
                cur_qid = None

            cur_rank = cur_dbidx = None
            cur_true = cur_approx = None
            continue

        if line.startswith("Nearest neighbor-") and cur_qid is not None:
            left, right = line.split(":", 1)
            cur_rank = int(left.split("-")[1])
            cur_dbidx = int(right.strip().split()[-1])
            cur_true = cur_approx = None
            continue

        if line.startswith("distanceTrue:"):
            cur_true = float(line.split(":")[1].strip())
        elif line.startswith("distanceApproximate:"):
            cur_approx = float(line.split(":")[1].strip())

        if cur_qid is not None and cur_rank is not None and cur_dbidx is not None:
            dist = cur_true if cur_true is not None else cur_approx
            if dist is not None:
                if 0 <= cur_dbidx < len(db_ids_by_index):
                    if len(neighbors_by_qid[cur_qid]) < topk:
                        neighbors_by_qid[cur_qid].append(
                            Neighbor(
                                rank=cur_rank,
                                neighbor_id=db_ids_by_index[cur_dbidx],
                                l2=dist,
                            )
                        )
                cur_rank = cur_dbidx = None
                cur_true = cur_approx = None

        if line.startswith("QPS"):
            try:
                qps = float(line.split(":")[1].strip())
            except Exception:
                pass

        if ("Average Time Approximate Search" in line or line.startswith("tApproximateAverage")):
            try:
                tpq = float(line.split(":")[1].strip())
            except Exception:
                pass

    for qid in neighbors_by_qid:
        neighbors_by_qid[qid].sort(key=lambda n: n.rank)

    if math.isnan(tpq) and not math.isnan(qps) and qps > 0:
        tpq = 1.0 / qps
    if math.isnan(qps) and not math.isnan(tpq) and tpq > 0:
        qps = 1.0 / tpq

    return tpq, qps, neighbors_by_qid

