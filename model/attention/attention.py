import torch
import math

class Attention(torch.nn.Module):
    def __init__(self, seq_len: int, ddim: int, masked: bool = False, debug: bool = False):
        super().__init__()

        self.seq_len = seq_len
        self.ddim = ddim
        self.masked = masked

        dqk = dv = int(ddim / 1) # Not implementing multi-head, maybe later.

        self.wQ = torch.nn.Linear(ddim, dqk)
        self.wK = torch.nn.Linear(ddim, dqk)
        self.wV = torch.nn.Linear(ddim, dv)

        self.scale = math.sqrt(dqk)
        self.softmax = torch.nn.Softmax(dim=-1)

        self.debug = debug

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        Q = self.wQ(x)
        K = self.wK(x)
        V = self.wV(x)

        QK = Q.matmul(K.T) / self.scale
        if self.masked:
            mask = torch.triu(
                torch.ones_like(QK, dtype=torch.bool),
                diagonal=1
            )
            QK = QK.masked_fill(mask, float("-inf"))

        QKV = self.softmax(QK).matmul(V)

        if self.debug:
            import pdb; pdb.set_trace()
        return QKV

if __name__ == "__main__":
    attn_module = Attention(2, 2, masked=True, debug=True)
    x = torch.randn(2, 2)
    attn_module.forward(x)