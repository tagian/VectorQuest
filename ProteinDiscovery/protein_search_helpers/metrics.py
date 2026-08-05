from typing import Dict, Set, Tuple, List
from protein_search_helpers.types import BlastHit, Neighbor

def results_from_blast(
    blast: Dict[str, List["BlastHit"]],
    qid: str,
    neighs: List["Neighbor"],
    N: int,
) -> Tuple[Set[str], Dict[str, float]]:
    
    hits = blast.get(qid, [])

    blast_set: Set[str] = set(h.subject_id for h in hits[:N])
    wanted: Set[str] = {n.neighbor_id for n in neighs}
    blast_ident: Dict[str, float] = {}

    for h in hits:
        sid = h.subject_id
        if sid in wanted and sid not in blast_ident:
            blast_ident[sid] = h.pident
            if len(blast_ident) == len(wanted):
                break

    return blast_set, blast_ident

def aggregate_recall(neighbors_by_query: Dict[str, List[Neighbor]], blast: Dict[str, List], N: int) -> float:

    # gold set = BLAST top-N subject IDs for that query
    # pred set = ANN top-N neighbor IDs for that query

    vals = []
    for qid, neighs in neighbors_by_query.items():
        gold = set(h.subject_id for h in blast.get(qid, [])[:N])
        if not gold:
            vals.append(0.0)
            continue
        pred = set(n.neighbor_id for n in neighs[:N])
        vals.append(len(pred & gold) / float(len(gold)))
    return sum(vals) / len(vals) if vals else 0.0
