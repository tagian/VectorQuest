from typing import Literal


AlgorithmName = Literal["lsh", "hypercube", "ivfflat", "ivfpq"]
DataType = Literal["protein"]

KNN_PROFILES: dict[AlgorithmName, dict[DataType, list[str]]] = {
    "lsh": {
        "protein": [
            "-lsh",
            "-L", "8",
            "-w", "1",
            "-k", "6",
            "-type", "protein",
            "-range", "false",
            "-seed", "1",
        ]
    },
    "hypercube": {
        "protein": [
            "-hypercube",
            "-w", "1.5",
            "-M", "5000",
            "-kproj", "12",
            "-probes", "2",
            "-type", "protein",
            "-range", "false",
        ]
    },
    "ivfflat": {
        "protein": [
            "-ivfflat",
            "-nprobe", "50",
            "-kclusters", "1000",
            "-type", "protein",
            "-range", "false",
            "-seed", "1",
        ]
    },
    "ivfpq": {
        "protein": [
            "-ivfpq",
            "-nprobe", "5",
            "-M", "16",
            "-nbits", "8",
            "-kclusters", "1000",
            "-type", "protein",
            "-range", "false",
            "-seed", "1",
        ]
    },
    "nlsh_build": {
        "protein": [
            "-type", "protein",
            "--kahip_blocks", "100",
            "--imbalance", "0.03",
            "--kahip_mode", "2",
            "--layers", "3",
            "--nodes", "64",
            "--epochs", "10",
            "--batch_size", "128",
            "--lr", "0.001",
            "--seed", "1",
            "--knn_backend", "sklearn",
            
        ]
    },
    "nlsh_search": {
        "protein": [
            "-type", "protein",
            "-T", "5"
        ]
    }
    ,
}

# KNN_PROFILES: dict[AlgorithmName, dict[DataType, list[str]]] = {
#     "lsh": {
#         "protein": [
#             "-lsh",
#             "-L", "5",
#             "-w", "4",
#             "-k", "4",
#             "-type", "protein",
#             "-range", "false",
#             "-seed", "1",
#         ]
#     },
#     "hypercube": {
#         "protein": [
#             "-hypercube",
#             "-w", "4.0",
#             "-M", "16",
#             "-kproj", "14",
#             "-probes", "2",
#             "-type", "protein",
#             "-range", "false",
#         ]
#     },
#     "ivfflat": {
#         "protein": [
#             "-ivfflat",
#             "-nprobe", "5",
#             "-kclusters", "50",
#             "-type", "protein",
#             "-range", "false",
#             "-seed", "1",
#         ]
#     },
#     "ivfpq": {
#         "protein": [
#             "-ivfpq",
#             "-nprobe", "5",
#             "-M", "16",
#             "-nbits", "8",
#             "-kclusters", "50",
#             "-type", "protein",
#             "-range", "false",
#             "-seed", "1",
#         ]
#     },
# }