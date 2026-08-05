import os
from typing import Dict, List

import numpy as np
import torch

from NLP_model.build import build


def save_index(index_path: str,
               model,
               inverted_file: Dict[int, List[int]],
               labels: np.ndarray,
               args):

    os.makedirs(index_path, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(index_path, "model.pth"))
    metadata = {
        "data_type": args.data_type,
        "layers": args.layers,
        "nodes": args.nodes,
        "kahip_blocks": args.kahip_blocks,
        "imbalance": args.imbalance,
        "kahip_mode": args.kahip_mode,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "knn_backend": args.knn_backend,
        "knn": args.knn,
        "seed": args.seed
    }

    np.savez(os.path.join(index_path, "index.npz"), inverted_file=inverted_file, labels=labels, metadata=metadata)

def load_index(index_path, device):
    model_path = os.path.join(index_path, "model.pth")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")

    state_dict = torch.load(model_path, map_location=device)
    index_file = os.path.join(index_path, "index.npz")
    if not os.path.exists(index_file):
        raise FileNotFoundError(f"Index file not found: {index_file}")

    npz = np.load(index_file, allow_pickle=True)
    inverted_file = npz["inverted_file"].item()
    labels = npz["labels"]
    metadata = npz["metadata"].item()

    layers = metadata["layers"]
    nodes = metadata["nodes"]
    data_type = metadata["data_type"]
    kahip_blocks = metadata["kahip_blocks"]
    if data_type == "mnist":
        input_dim = 784
    elif data_type == "sift":
        input_dim = 128
    elif data_type == "protein":
        input_dim = 320
    else:
        raise ValueError(f"Unknown data type: {data_type}")

    model = build(input_dim=input_dim, layers=layers, nodes=nodes, num_parts=kahip_blocks)
    model.to(device)
    model.load_state_dict(state_dict)
    model.eval()

    return model, inverted_file, metadata
