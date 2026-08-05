from pathlib import Path
from typing import Dict, List, Literal

AlgorithmName = Literal["lsh", "hypercube", "ivfflat", "ivfpq"]
DataType = Literal["mnist", "sift"]

KNN_PROFILES: dict[AlgorithmName, dict[DataType, list[str]]] = {
    "lsh": {
        "mnist": [
            "-lsh",
            "-L", "14",
            "-w", "2000",
            "-k", "3",
            "-R", "30000",
            "-type", "mnist",
            "-range", "false",
            "-seed", "1",
        ],
        "sift": [
            "-lsh",
            "-L", "70",
            "-w", "2.0",
            "-k", "10",
            "-R", "10000",
            "-type", "sift",
            "-range", "false",
            "-seed", "1",
        ],
    },
    "hypercube": {
        "mnist": [
            "-hypercube",
            "-w", "4.0",
            "-M", "10",
            "-kproj", "14",
            "-probes", "2",
            "-R", "30000",
            "-type", "mnist",
            "-range", "false",
        ],
        "sift": [
            "-hypercube",
            "-w", "2.0",
            "-M", "20",
            "-kproj", "14",
            "-probes", "4",
            "-R", "10000",
            "-type", "sift",
            "-range", "false",
        ],
    },
    "ivfflat": {
        "mnist": [
            "-ivfflat",
            "-nprobe", "8",
            "-R", "30000",
            "-kclusters", "256",
            "-type", "mnist",
            "-range", "false",
            "-seed", "1",
        ],
        "sift": [
            "-ivfflat",
            "-nprobe", "16",
            "-R", "10000",
            "-kclusters", "1024",
            "-type", "sift",
            "-range", "false",
            "-seed", "1",
        ],
    },
    "ivfpq": {
        "mnist": [
            "-ivfpq",
            "-nprobe", "5",
            "-M", "16",
            "-nbits", "8",
            "-kclusters", "50",
            "-R", "30000",
            "-type", "mnist",
            "-range", "false",
            "-seed", "1",
        ],
        "sift": [
            "-ivfpq",
            "-nprobe", "5",
            "-M", "16",
            "-nbits", "8",
            "-kclusters", "50",
            "-R", "30000",
            "-type", "sift",
            "-range", "false",
            "-seed", "1",
        ],
    },
}


def _args_list_to_dict(args: List[str]) -> Dict[str, str]:
    """
    Convert ['-N', '10', '-R', '30000', '-lsh', '-range', 'false', ...]
    into a dict like {'-N': '10', '-R': '30000', '-lsh': 'true', '-range': 'false'}.
    """
    result: Dict[str, str] = {}
    i = 0
    while i < len(args):
        flag = args[i]
        if not flag.startswith("-"):
            # Shouldn't really happen if profiles are well-formed, skip.
            i += 1
            continue

        # If this is the last element OR the next element looks like another flag,
        # treat this as a boolean flag with value "true".
        if i + 1 == len(args) or args[i + 1].startswith("-"):
            result[flag] = "true"
            i += 1
        else:
            result[flag] = args[i + 1]
            i += 2
    return result

def _build_output_filename(data_file: str, query_file: str, algorithm: AlgorithmName, data_type: DataType, knn: int, profile_args: List[str]) -> str:
    
    data_stem = Path(data_file).stem
    query_stem = Path(query_file).stem

    profile_dict = _args_list_to_dict(profile_args)

    exclude_flags = {"-type", "-range", "-seed", "-R"}

    parts = [
        f"alg-{algorithm}",
        f"dt-{data_type}",
        f"kNN-{knn}",
    ]

    for flag, value in profile_dict.items():
        if flag in exclude_flags:
            continue

        clean_flag = flag.lstrip("-")
        parts.append(f"{clean_flag}-{value}")

    suffix = "__".join(parts)

    out_dir = Path(query_file).parent
    out_name = f"{data_stem}__{query_stem}__{suffix}.txt"
    return str(out_dir / out_name)
