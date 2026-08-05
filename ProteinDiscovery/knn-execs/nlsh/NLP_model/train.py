import numpy as np
from NLP_model.build import build
import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader

def train_classifier(data: np.ndarray,
                     labels: np.ndarray,
                     args) -> nn.Module:

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    N, dim = data.shape
    num_parts = int(labels.max()) + 1  # labels are 0..m-1

    model = build(
        input_dim=dim,
        num_parts=num_parts,
        layers=args.layers,
        nodes=args.nodes,
    ).to(device)

    x_tensor = torch.from_numpy(data.astype(np.float32))
    y_tensor = torch.from_numpy(labels.astype(np.int64))

    dataset = TensorDataset(x_tensor, y_tensor)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
    )

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    model.train()
    for epoch in range(args.epochs):
        epoch_loss = 0.0
        correct = 0
        total = 0

        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item() * xb.size(0)

            with torch.no_grad():
                preds = logits.argmax(dim=1)
                correct += (preds == yb).sum().item()
                total += yb.size(0)

        avg_loss = epoch_loss / total
        acc = correct / total if total > 0 else 0.0
        print(f"[Epoch {epoch+1}/{args.epochs}] loss={avg_loss:.4f} acc={acc:.4f}")

    model.to("cpu")
    return model
