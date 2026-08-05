from pathlib import Path
import subprocess
from protein_search_helpers.profiles import KNN_PROFILES
from protein_search_helpers.types import KNN_DIR


def run_neural_method(db_file, queries_file, neural_index_dir, method_output, knn):
    repo_dir = Path("knn-execs/nlsh2").resolve()
    python_path = repo_dir / ".venv" / "bin" / "python"

    build_args = KNN_PROFILES["nlsh_build"]["protein"]
    search_args = KNN_PROFILES["nlsh_search"]["protein"]
    
    index = Path(neural_index_dir) #papatziliki
    if not any(index.iterdir()):
        print("Running Neural LSH build")
        subprocess.run(
            [str(python_path), "-m", "nlsh_build",
             "-d", Path(db_file).resolve(),
            #  "--knn", str(knn),
            "--knn", str(10),
             "-i", Path(neural_index_dir).resolve(),
             *build_args],
            cwd=str(repo_dir),
            check=True,
        )

    print("Running Neural LSH search")
    subprocess.run(
        [str(python_path), "-m", "nlsh_search",
         "-d", Path(db_file).resolve(),
         "-q", Path(queries_file).resolve(),
         "-o", Path(method_output).resolve(),
         "-i", Path(neural_index_dir).resolve(),
         "-N", str(knn),
         *search_args],
        cwd=str(repo_dir),
        check=True,
    )


def run_classic_method(method, db_file, queries_file, method_out, knn, extra_args=None):

    exec_path = str(KNN_DIR / "search")

    try:
        profile_args = KNN_PROFILES[method]["protein"]
    except KeyError:
        raise ValueError(f"No profile defined for algorithm={method}")


    cmd = [
        exec_path,
        "-d", db_file,
        "-q", queries_file,
        "-o", method_out,
    ]

    algo_knn_part = ["-N", str(knn)]

    cmd += algo_knn_part
    cmd += profile_args

    if extra_args:
        cmd += list(extra_args)

    print("Running k-NN executable:", " ".join(map(str, cmd)))
    subprocess.run(cmd, check=True)
    
    return 0
