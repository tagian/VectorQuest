import torch
import esm
import numpy as np

def read_fasta(path, limit=None):
    out = []
    pid, parts = None, []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line: 
                continue
            if line.startswith(">"):
                if pid is not None:
                    out.append((pid, "".join(parts)))
                    if limit and len(out) >= limit:
                        return out
                pid = line[1:].split()[0]
                parts = []
            else:
                parts.append(line)
        if pid is not None and (not limit or len(out) < limit):
            out.append((pid, "".join(parts)))
    return out

def process_batch(batch, batch_converter, model, pad_idx, cls_idx, eos_idx, out_file):

    labels, strs, tokens = batch_converter(batch)

    with torch.no_grad():
        results = model(tokens, repr_layers=[6])

    token_embeddings = results["representations"][6] # (B,L,D)

    mask = (tokens != pad_idx) & (tokens != cls_idx) & (tokens != eos_idx)
    mask_f = mask.unsqueeze(-1).type_as(token_embeddings) # (B,L,1)

    summed = (token_embeddings * mask_f).sum(dim=1)      # (B,D)
    denom = mask_f.sum(dim=1).clamp(min=1.0)             # (B,1)
    pooled = summed / denom                               # (B,D)

    pooled = pooled.cpu().numpy().astype(np.float32)

    for i, (pid, _) in enumerate(batch):
        pid_bytes = pid.encode("utf-8")
        out_file.write(len(pid_bytes).to_bytes(4, "little"))
        out_file.write(pid_bytes)
        out_file.write(pooled[i].tobytes())

def main():
    FASTA_FILE = "datasets/targets.fasta"
    OUT_FILE = "queries.dat"
    MAX_LEN = 1022
    BATCH_SIZE = 1

    model, alphabet = esm.pretrained.esm2_t6_8M_UR50D()
    model.eval()
    batch_converter = alphabet.get_batch_converter()

    pad_idx = alphabet.padding_idx
    cls_idx = alphabet.cls_idx
    eos_idx = alphabet.eos_idx

    out = open(OUT_FILE, "wb")

    batch = []

    for pid, seq in read_fasta(FASTA_FILE):
        if len(seq) > MAX_LEN:
            seq = seq[:MAX_LEN]

        batch.append((pid, seq))

        if len(batch) == BATCH_SIZE:
            process_batch(batch, batch_converter, model, pad_idx, cls_idx, eos_idx, out)
            batch = []

    if batch:
        process_batch(batch, batch_converter, model, pad_idx, cls_idx, eos_idx, out)

    out.close()
    print(f"Embeddings saved to {OUT_FILE}")

if __name__ == "__main__":
    main()


