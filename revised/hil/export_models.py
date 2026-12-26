import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SOURCE = Path(__file__).resolve().parent / "inputs"


class Policy(nn.Module):
    def __init__(self, weights, agent):
        super().__init__()

        def linear(name, part=slice(None)):
            w = weights[name + ".w"][agent, :, part].T.contiguous()
            layer = nn.Linear(w.shape[1], w.shape[0])
            layer.load_state_dict({"weight": w, "bias": weights[name + ".b"][agent, part]})
            return layer

        def norm(name):
            layer = nn.LayerNorm(64)
            layer.load_state_dict({"weight": weights[name + ".scale"][agent], "bias": weights[name + ".bias"][agent]})
            return layer

        self.first, self.second = linear("local.first"), linear("local.second")
        self.embed_norm = norm("local.norm")
        self.q, self.k, self.v = [linear("local.attention.qkv", slice(i, i + 64)) for i in (0, 64, 128)]
        self.attn_norm = norm("local.attention.norm")
        self.hidden, self.norm, self.head = linear("hidden"), norm("norm"), linear("head")

    def forward(self, a_prev, objects):
        x = self.embed_norm(self.second(self.first(objects).relu()).relu())
        attention = ((self.q(x) @ self.k(x).transpose(-2, -1)) / 8).softmax(-1)
        y = self.attn_norm((attention @ self.v(x) + x).mean(1))
        return .1 * self.head(self.norm(self.hidden(torch.cat((y, a_prev), -1)).relu())).tanh()


def calibration(source, agent, slots):
    with np.load(source/'calibration.npz') as batch:
        x=batch['objects'][:,agent,5-slots:]
        prev=batch['previous'][:,agent]
    return [[torch.tensor(a[None]),torch.tensor(obj[None])] for a,obj in zip(prev,x)]


if __name__ == "__main__":
    from esp_ppq.api import espdl_quantize_onnx

    torch.set_num_threads(1)
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    source = Path(sys.argv[2]) if len(sys.argv)>2 else SOURCE
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(762001)
    np.random.seed(762001)
    weights = torch.load(source / "actor_100.pt", map_location="cpu", weights_only=True)
    for agent in range(4):
        policy = Policy(weights, agent).eval()
        for slots in (5, 4):
            base = out / f"actor{agent}_{slots}"
            data = calibration(source, agent, slots)
            torch.onnx.export(policy, tuple(data[0]), str(base.with_suffix(".onnx")), input_names=["a_prev", "objects"],
                              output_names=["action"], opset_version=17, dynamo=False)
            espdl_quantize_onnx(str(base.with_suffix(".onnx")), str(base.with_suffix(".espdl")), data, len(data),
                                [list(x.shape) for x in data[0]], inputs=data[0], target="esp32p4", num_of_bits=16,
                                device="cpu", collate_fn=lambda x: x, error_report=False, export_config=False)
