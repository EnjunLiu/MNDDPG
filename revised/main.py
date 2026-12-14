import json
from pathlib import Path

import numpy as np
import torch

from evaluate_reference import load_policy, rollout, tracking_errors
from reference_env import layouts
from train_reference import train


ROOT = Path(__file__).resolve().parent
SETTINGS = json.loads((ROOT / "settings.json").read_text(encoding="utf-8"))


def fit(n, method, seeds, directory, save_learning_curve=False):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(41)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    options = SETTINGS["methods"][str(n)][method].copy()
    if "initial_command" in options:
        options["initial_command"] = np.array(options["initial_command"])
    train(n, method, device, seeds=seeds, out=directory, tracks=layouts(n, range(10000, 10100)),
          save_learning_curve=save_learning_curve, checkpoint_interval=1, **options)


if __name__ == "__main__":
    n, method = 4, "MNDDPG"
    seeds, cases = SETTINGS["seeds"][:1], SETTINGS["cases"]
    directory = ROOT / "results" / str(n) / method / str(seeds[0])
    fit(n, method, seeds, directory)
    actor = load_policy(n, method, seeds, directory)
    record = rollout(actor, n, method, case_ids=cases, tracks=layouts(n, cases))
    print("Episode 100 mean base return per ASV", record["base"].sum(axis=(1, 2)).mean() / n)
    print("Episode 100 mean nearest-target distance", tracking_errors(record)[0].mean())
