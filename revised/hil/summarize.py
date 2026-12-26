"""Aggregate the paired HIL logs. Pass the directory containing the 27 JSONL files."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import protocol as pair


def scores(boats,targets,active):
    idx=np.flatnonzero(active)
    p=boats[idx]
    closest=np.linalg.norm(targets[:,None]-p[None],axis=-1).min(axis=1)
    off=~np.eye(len(idx),dtype=bool)
    d=np.linalg.norm(p[:,None]-p[None],axis=-1)
    dev=(d-.2*(9+idx[:,None]))[off]
    return dict(tracking_distance=closest.mean(),spacing_error=np.abs(dev).mean(),
                mean_separation=d[off].mean(),worst_target_distance=closest.max(),
                centroid_radius=np.linalg.norm(p-p.mean(0),axis=-1).mean(),
                largest_spacing_deviation=dev.max(),smallest_spacing_deviation=dev.min())



def summarize(folder):
    lo, hi = pair.PLAN["score_samples"]
    observations = {}
    turnaround, inference, ready = [], [], []
    for case, j in pair.sequence():
        name = folder / f"{case}-{j}-p4.jsonl"
        records = [json.loads(line) for line in name.read_text().splitlines()]
        if len(records) != pair.N + 1:
            raise ValueError(f"Incomplete trial {name}")
        window = []
        for k, r in enumerate(records):
            active = pair.settings(case, k)[0]
            if (r["case"], r["repeat"], r["k"], r["active"]) != (case, j, k, active.tolist()):
                raise ValueError(f"Unexpected condition at {name}, step {k}")
            if lo <= k <= hi:
                window.append(scores(np.array(r["boats"]), np.array(r["targets"]), active))
            if k < pair.N:
                if len(r["boards"]) != active.sum():
                    raise ValueError(f"Missing board reply at {name}, step {k}")
                ready.append(1000 * (r["ready_s"] - r["host_s"]))
                for reply in r["boards"]:
                    inference.append(reply["inference_us"] / 1000)
                    turnaround.append(reply["rtt_ms"])
        observations[case, j] = window
    print(f"{len(observations)} trials, {len(inference)} calls. Median inference, median UART, "
          f"maximum ready time (ms): {np.median(inference):.3f}, {np.median(turnaround):.3f}, {max(ready):.3f}",
          file=sys.stderr)
    rows = []
    for key, condition in pair.TESTS.items():
        name = "Prediction" if condition["delay"] else "Convergence"
        row = dict(strategy=name, disturbance=condition["test"])
        for metric in ("tracking_distance", "worst_target_distance", "spacing_error"):
            for flag in ("off", "on"):
                means = [np.mean([r[metric] for r in observations[f"{key}_{flag}", j]])
                         for j in range(len(pair.PLAN["starting_phases_s"]))]
                row[f"{metric}_{flag}"] = f"{np.mean(means):.3f}"
        rows.append(row)
    return rows


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python revised/hil/summarize.py LOG_DIRECTORY")
    result = summarize(Path(sys.argv[1]))
    table = csv.DictWriter(sys.stdout, fieldnames=result[0], lineterminator="\n")
    table.writeheader()
    table.writerows(result)
