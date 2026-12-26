"""Additional evaluations of the same trained policies. No new training settings."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from configuration import CASES, EP, METHODS, OUT, SEEDS, SETTINGS, SIZES, loc
from metrics import NAMES, SIGN, rank, save_csv
from runner import generate_tracks, get_actor, init, reftrain, rollout
import cuda_sim as sim

EXTRA = OUT.parent / "additional"


def conditions():
    """Vary one factor at a time. The first entry is the nominal evaluation."""
    yield "v100", 1., 1.
    for i in range(80, 121):
        if i != 100:
            yield f"v{i:03d}", i / 100, 1.
    for i in range(10, 31):
        yield f"r{i:03d}", 1., i / 100


def score(snapshots, method, speed, radius):
    class Evaluation(sim.Task):
        def geometry(self, boats, targets):
            positions, relative, visible = super().geometry(boats, targets)
            if radius != 1.:
                visible = sim.length(relative) < radius * self.radius
            return positions, relative, visible

        def reward(self, rel, mask, move, prev, flat=True, base=False):
            # Keep the nominal reward visibility and spacing across all sensor ranges.
            if radius != 1.:
                mask = sim.length(rel) < self.radius
            return super().reward(rel, mask, move, prev, flat, base)

        def advance(self, targets, boats):
            updated = super().advance(targets, boats)
            return updated if speed == 1. else targets + speed * (updated - targets)

    with patch.object(sim, "Task", Evaluation):
        return sim.gpu_score(snapshots, 6, method, SETTINGS[method], SEEDS, EP, CASES)


def per_seed(scores):
    # Axes are episode (1 to 100), seed, layout, metric.
    values = np.asarray(scores)
    if values.shape != (len(EP)-1, len(SEEDS), len(CASES), 2) or not np.isfinite(values).all():
        raise ValueError("Invalid sensitivity scores")
    reward, nearest = values[..., 0], values[..., 1]
    k = len(CASES) // 5
    lower = np.partition(reward, k-1, axis=-1)[..., :k]
    return np.stack((reward.mean(-1), nearest.mean(-1), lower.mean(-1)), axis=-1).mean(0)


def summarize(results):
    summaries = []
    seeds = []
    for tag, speed, radius in conditions():
        data = np.stack([results[tag, m] for m in METHODS])
        means, sd = data.mean(1), data.std(1, ddof=1)
        ranks = rank(means * SIGN[:3])
        for j, method in enumerate(METHODS):
            meta = dict(condition=tag, target_step=round(.1 * speed, 3),
                        radius_fraction=radius, method=method)
            for k, metric in enumerate(NAMES[:3]):
                summaries.append(dict(**meta, metric=metric, mean=means[j, k],
                                      sd=sd[j, k], rank=int(ranks[j, k])))
            for index, seed in enumerate(SEEDS):
                seeds.append(dict(**meta, seed=seed, **dict(zip(NAMES[:3], data[j, index]))))
    return summaries, seeds


def sensitivity():
    init()
    results = {}
    for method in METHODS:
        folder = loc(6, method)
        print("Reconstructing checkpoints for", method, flush=True)
        with TemporaryDirectory() as cache:
            states = reftrain(Path(cache), 6, method, SETTINGS[method], SEEDS, EP)
        final = torch.load(folder / "actor_100.pt", map_location="cpu", weights_only=True)
        if final.keys() != states[100].keys() or not all(
                torch.equal(value, states[100][key].cpu()) for key, value in final.items()):
            raise RuntimeError(f"{method}: episode-100 weights differ from the main run")
        for tag, speed, radius in conditions():
            values = score(states, method, speed, radius)
            if tag == "v100":
                with np.load(folder / "scores.npz") as nominal:
                    np.testing.assert_array_equal(values, nominal["scores"])
            results[tag, method] = per_seed(values[1:, ..., :2])
        del states
        torch.cuda.empty_cache()
    summaries, seeds = summarize(results)
    save_csv(EXTRA / "sensitivity.csv", summaries)
    save_csv(EXTRA / "sensitivity_by_seed.csv", seeds)
    print("Saved the 62 six-ASV settings in", EXTRA)


def smoothness():
    torch.set_num_threads(1)
    summary, seeds = [], []
    for n in SIZES:
        tracks = generate_tracks(n, CASES)
        for method in METHODS:
            folder = loc(n, method)
            state = torch.load(folder / "actor_100.pt", map_location="cpu", weights_only=True)
            actor = get_actor({100: state}, n, method, len(SEEDS), 100)
            cfg = SETTINGS[method]
            trial = rollout(actor, n, method, case_ids=CASES, tracks=tracks, reactive_targets=True,
                            centroid_gain=cfg["centroid_gain"],
                            normalize_positions=cfg.get("normalize_positions", False),
                            history_scale=cfg.get("history_scale", 1.))
            actions = np.diff(trial["positions"], axis=1)
            change = np.linalg.norm(np.diff(actions, axis=1), axis=-1)
            assert change.shape == (len(SEEDS)*len(CASES), 29, n)
            per = change.mean((1, 2)).reshape(len(SEEDS), len(CASES)).mean(1)
            with np.load(folder / "endpoint.npz") as z:
                np.testing.assert_allclose(trial["base"].sum((1, 2)) / n,
                                           z["scores"][0, ..., 0].ravel(), atol=1e-6, rtol=1e-7)
            for seed, value in zip(SEEDS, per):
                seeds.append(dict(boats=n, method=method, seed=seed, control_change=value))
            summary.append(dict(boats=n, method=method, control_change=per.mean(),
                                sd=per.std(ddof=1), times1000=1000*per.mean()))
    save_csv(EXTRA / "smoothness.csv", summary)
    save_csv(EXTRA / "smoothness_by_seed.csv", seeds)
    print("Saved episode-100 command changes in", EXTRA)
