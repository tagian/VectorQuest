

import numpy as np
import torch


def predict_bins(model, q, top_T, device):
    with torch.no_grad():
        q_tensor = torch.tensor(q, dtype=torch.float32).to(device)
        logits = model(q_tensor.unsqueeze(0))
        probs = torch.softmax(logits, dim=-1).cpu().numpy().squeeze()
        top_bins = np.argsort(probs)[-top_T:][::-1]
        top_bin_probs = probs[top_bins]
    return top_bins, top_bin_probs


def gather_candidates(inverted_file, bins):
    candidates = set()
    for b in bins:
        if b in inverted_file:
            candidates.update(inverted_file[b])
    return list(candidates)


def exact_search_over_candidates(q, data, candidates, N):
    if len(candidates) == 0:
        return [], []

    candidate_points = data[candidates]
    dists = np.linalg.norm(candidate_points - q, axis=1)
    nearest_indices = np.argsort(dists)[:N]
    nearest_ids = [candidates[i] for i in nearest_indices]
    nearest_dists = dists[nearest_indices]
    return nearest_ids, nearest_dists

def range_search_over_candidates(q, data, candidates, R):
    if len(candidates) == 0:
        return []

    candidate_points = data[candidates]
    dists = np.linalg.norm(candidate_points - q, axis=1)
    range_indices = np.where(dists <= R)[0]
    range_ids = [candidates[i] for i in range_indices]
    return range_ids