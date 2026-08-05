import struct
import numpy as np

def read_dat(path, max_entries=3):
    with open(path, "rb") as f:
        for i in range(max_entries):
            raw = f.read(4)
            if not raw:
                break

            (L,) = struct.unpack("<I", raw)
            pid = f.read(L).decode("utf-8")
            vec = np.frombuffer(f.read(320 * 4), dtype=np.float32)

            print(f"Entry {i}")
            print("  ID:", pid)
            print("  Embedding shape:", vec.shape)
            print("  First 5 values:", vec[:5])
            print("  L2 norm:", np.linalg.norm(vec))
            print()

read_dat("protein_embeddings.dat", max_entries=6)
print("****************************************")
read_dat("queries.dat", max_entries=12)


