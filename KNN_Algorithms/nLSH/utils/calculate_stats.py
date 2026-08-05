import numpy as np


def compute_recall(approx_ids, true_ids):
    if len(true_ids) == 0:
        return 0.0
    intersect_count = len(set(approx_ids).intersection(set(true_ids)))
    return intersect_count / len(true_ids)

def compute_af(approx_dists, true_dists):
    if len(true_dists) == 0:
        return 0.0
    if len(approx_dists) == 0:
        return 1.0
    sum_approx = np.sum(approx_dists)
    sum_true = np.sum(true_dists)
    return sum_approx / sum_true