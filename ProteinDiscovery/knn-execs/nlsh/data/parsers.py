import argparse
import os
import subprocess
import numpy as np
import struct

# Parse the binary file and return an array of shape (n_points, dim).
def load_dataset(filename: str, data_type: str) -> np.ndarray:
    if data_type == "sift":
        return load_sift(filename)
    elif data_type == "mnist":
        return load_mnist(filename)
    elif data_type == "protein":
        return load_protein(filename)
    else:
        raise ValueError(f"Unknown data type: {data_type}")

def load_mnist(images_path: str) -> np.ndarray:
    with open(images_path, 'rb') as f:
        magic, num, rows, cols = struct.unpack(">IIII", f.read(16))
        if magic != 2051:
            raise ValueError(f"Invalid magic number {magic} in MNIST image file")
        
        images = np.frombuffer(f.read(), dtype=np.uint8)
        images = images.reshape(num, rows * cols)
        images = images.astype(np.float32) / 255.0

        return images
   
def load_sift(file_path: str) -> np.ndarray:
    vectors = []

    with open(file_path, "rb") as f:
        while True:
            dim_bytes = f.read(4)
            if not dim_bytes:
                break  # EOF

            dim = struct.unpack("<i", dim_bytes)[0]

            vec_bytes = f.read(4 * dim)
            if len(vec_bytes) < 4 * dim:
                break  # corrupt
            vec = struct.unpack("<" + "f" * dim, vec_bytes)

            vectors.append(np.asarray(vec, dtype=np.float32).reshape(-1))  

    return np.vstack(vectors).astype(np.float32)

def load_protein(file_path: str) -> np.ndarray:
    vectors = []

    with open(file_path, "rb") as f:
        while True:
            raw = f.read(4)
            if not raw:
                break
            if len(raw) < 4:
                break 
            (L,) = struct.unpack("<I", raw)
            pid_bytes = f.read(L)
            if len(pid_bytes) < L:
                break
            vec_bytes = f.read(320 * 4)
            if len(vec_bytes) < 320 * 4:
                break
            vec = np.frombuffer(vec_bytes, dtype=np.float32).copy()
            vectors.append(vec.reshape(1, -1))

    if not vectors:
        return np.empty((0, 320), dtype=np.float32)

    return np.vstack(vectors).astype(np.float32)

def get_args_build():
    
    parser = argparse.ArgumentParser(
        description="Neural LSH build script"
    )

    parser.add_argument(
        "-d",
        "--data",
        required=True,
        metavar="input_file",
        help="(Req) Input Dataset (input.dat)",
    )
    parser.add_argument(
        "-i",
        "--index_path",
        required=True,
        metavar="index_path",
        help="(Req) Path to save Model / INF",
    )
    parser.add_argument(
        "-type",
        "--data_type",
        required=True,
        choices=["sift", "mnist", "protein"],
        help="(Req) Type of Input Dataset",
    )
    parser.add_argument(
        "--knn",
        type=int,
        default=10,
        help="# of k for for building knnGraph (Default: 10)",
    )
    parser.add_argument(
        "-m",
        "--kahip_blocks",
        type=int,
        default=100,
        metavar="parts",
        help=" # of m for KaHIP blocks (Default 100)",
    )
    parser.add_argument(
        "--imbalance",
        type=float,
        default=0.03,
        help="Imbalance ration for KaHIP (Default: 0.03).",
    )
    parser.add_argument(
        "--kahip_mode",
        type=int,
        choices=[0, 1, 2],
        default=2,
        help="KaHIP Mode: 0=FAST, 1=ECO, 2=STRONG (Default: 2).",
    )

    parser.add_argument(
        "--layers",
        type=int,
        default=3,
        help="# of MLP layers (Default: 3).",
    )

    parser.add_argument(
        "--nodes",
        type=int,
        default=64,
        help="# of layer nodes (Default: 64).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=10,
        help="Epochs (Default: 10).",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=128,
        help="Batch size (Default: 128).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=0.001,
        help="Learning Ratio (Default: 0.001).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1,
        help="Rand Seed (Default: 1).",
    )
    parser.add_argument(
        "--knn_backend",
        choices=["sklearn", "lsh", "hypercube", "ivfflat", "ivfpq"],
        default="ivfflat",
        help="k-NN backend to use (Default: ivfflat).",
    )
    parser.add_argument(
        "--knn_exec",
        type=str,
        default="",
        help="Path to k-NN executable (if not using sklearn).",
    )
    parser.add_argument(
        "--dcount",
        type=int,
        default=-1,
        help="Number of data points to use from the dataset (Default: -1, use all).",
    )

    return parser.parse_args()

def parse_argsTD():
    parser = argparse.ArgumentParser(
        description="Precompute true distances between queries and dataset"
    )

    parser.add_argument(
        "-d", "--data", required=True,
        help="Input dataset file."
    )
    parser.add_argument(
        "-q", "--query", required=True,
        help="Query file."
    )
    parser.add_argument(
        "-qcount", "--query_count",
        default=-1, type=int,
        help="Number of queries."
    )
    parser.add_argument(
        "-o", "--output", required=True,
        help="Output .npz file to store true distances."
    )
    parser.add_argument(
        "-type", choices=["sift", "mnist", "protein"], required=True,
        help="Dataset type."
    )
    parser.add_argument(
        "--metric", default="euclidean",
        help="Distance metric for sklearn.pairwise_distances (default: euclidean)."
    )

    parser.add_argument(
        "--knn", type=int, default=10,
        help="Number of nearest neighbors to consider (default: 10)."
    )

    return parser.parse_args()

def parse_args_search():
    parser = argparse.ArgumentParser(description="Neural LSH search")

    parser.add_argument("-d", "--data", required=True,
                        help="Input dataset file (e.g., input.dat)")
    parser.add_argument("-q", "--query", required=True,
                        help="Query file (e.g., query.dat)")
    parser.add_argument("-i", "--index_path", required=True,
                        help="Path to Neural LSH index (from nlsh_build.py)")
    parser.add_argument("-o", "--output", required=True,
                        help="Output file")
    parser.add_argument("-type", choices=["sift", "mnist", "protein"], required=True,
                        help="Dataset type")
    parser.add_argument("-N", type=int, default=10,
                        help="Number of nearest neighbors to report (Default: 1)")
    parser.add_argument("-R", type=float, default=None,
                        help="Range search radius (Default: 2000 MNIST, 2800 SIFT)")
    parser.add_argument("-T", type=int, default=5,
                        help="Number of bins (parts) to probe (Default: 5)")
    parser.add_argument("-range", dest="do_range", type=bool, default=False,
                        help="Whether to perform range search (true/false, Default: false)")
    parser.add_argument("--true_dists", type=str, default=None,
                        help="Path to true distances .npz file (if already computed)")

    return parser.parse_args()

def load_or_compute_true_dists(args):
    if args.true_dists is not None:
        true_dists_path = args.true_dists
    else:
        true_dists_path = os.path.join(args.index_path, "true_dists.npz")

    if not os.path.exists(true_dists_path):
        print(f"True distances file not found at {true_dists_path}.")
        print("Calling precompute_true_distances.py to create it...")

        cmd = [
            ".venv/bin/python",
            "precompute_true_distances.py",
            "-d", args.data,
            "-q", args.query,
            "-type", args.type,
            "-o", true_dists_path,
            "--knn", str(args.N)
        ]
        print("Running:", " ".join(cmd))
        subprocess.run(cmd, check=True)

    print(f"Loading true distances from {true_dists_path} ...")
    npz = np.load(true_dists_path)
    indices_true=npz["indices_true"]
    dists_true=npz["dists_true"]
    K=npz["K"]
    qps_brute=npz["qps"].item()


    return indices_true, dists_true, qps_brute