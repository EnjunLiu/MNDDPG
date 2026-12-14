from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest

from evaluate_reference import load_policy, rollout, tracking_errors
from main import SETTINGS, fit
from reference_env import layouts


if __name__ == "__main__":
    cases = SETTINGS["cases"]
    rows, pairs = [], []
    for size, methods in SETTINGS["methods"].items():
        n = int(size)
        tracks = layouts(n, cases)
        threshold = SETTINGS["thresholds"][size]
        returns, distances = {}, {}
        for method in methods:
            scores, gaps = [], []
            for j in (0, 5):
                seeds = SETTINGS["seeds"][j:j+5]
                with TemporaryDirectory() as tmp:
                    directory = Path(tmp)
                    fit(n, method, seeds, directory, save_learning_curve=True)
                    torch.set_num_threads(2)
                    base, nearest = [], []
                    for episode in range(1, 101):
                        actor = load_policy(n, method, seeds, directory, episode)
                        record = rollout(actor, n, method, case_ids=cases, tracks=tracks)
                        base.append(record["base"].sum(axis=(1, 2)).reshape(len(seeds), len(cases)) / n)
                        nearest.append(tracking_errors(record)[0].reshape(len(seeds), len(cases)))
                    scores.append(np.stack(base))
                    gaps.append(np.mean(nearest, axis=(0, 2)))
            returns[method] = np.concatenate(scores, axis=1)
            distances[method] = np.concatenate(gaps)
        for method, score in returns.items():
            avg = score.mean(axis=(0, 2))
            wins = np.mean([np.sign(score - other).mean(axis=(0, 2))
                            for key, other in returns.items() if key != method], axis=0)
            tail = np.sort(score, axis=2)[:, :, :8].mean(axis=(0, 2))
            attainment = 100 * (score.mean(axis=2) >= threshold).mean(axis=0)
            rows.append(pd.DataFrame(dict(boats=n, method=method, seed=SETTINGS["seeds"], base=avg,
                                          nearest=distances[method], tail=tail, win=50*(1+wins),
                                          attainment=attainment)))
            if method != "MNDDPG":
                diff = returns["MNDDPG"].mean(axis=(0, 2)) - avg
                k = (diff > 0).sum()
                pairs.append(dict(boats=n, baseline=method, difference=diff.mean(), positive=k,
                                  p=binomtest(k, np.count_nonzero(diff)).pvalue))
    profile = pd.concat(rows)
    print(profile.drop(columns="seed").groupby(["boats", "method"]).agg(["mean", "std"]).round(5).to_string())
    paired = pd.DataFrame(pairs).sort_values("p")
    paired["holm_p"] = (paired.p * np.arange(len(paired), 0, -1)).cummax().clip(upper=1)
    print(paired.sort_index().to_string(index=False))
