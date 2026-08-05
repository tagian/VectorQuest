from torch import nn


def build(input_dim: int, num_parts: int, layers: int, nodes: int) -> nn.Module:

    class MLP(nn.Module):
        def __init__(self, in_dim, out_dim, num_layers, hidden_size):
            super().__init__()
            blocks = []
            d_in = in_dim

            for _ in range(num_layers - 1):
                blocks.append(nn.Linear(d_in, hidden_size))
                blocks.append(nn.ReLU())
                d_in = hidden_size

            blocks.append(nn.Linear(d_in, out_dim))
            self.net = nn.Sequential(*blocks)

        def forward(self, x):
            return self.net(x)

    return MLP(input_dim, num_parts, layers, nodes)
