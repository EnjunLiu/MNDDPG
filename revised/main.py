"""Command line for the seven-method pursuit experiments."""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for command, help_text in {
        "settings": "Validate the shared configuration without loading PyTorch.",
        "run": "Train on CUDA if needed, then build and verify results.",
        "report": "Rebuild the tables and ten figures from local scores and actors.",
        "check": "Verify the local manifest, tables, statistical tests and plots.",
        "replay": "Replay the final actors on CPU.",
        "smoothness": "Measure changes in commanded displacement at episode 100.",
        "sensitivity": "Reconstruct six-ASV checkpoints on CUDA and evaluate 62 conditions.",
    }.items():
        commands.add_parser(command, help=help_text)
    action = parser.parse_args().action
    if not __debug__:
        parser.error("Use Python without -O so that the validation checks run.")
    os.environ.pop("MNDDPG_STAGE", None)
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(key, "1")
    os.environ.update(PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1", MPLBACKEND="Agg")
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))
    sys.dont_write_bytecode = True

    import configuration as cfg
    if action == "settings":
        print("Methods:", ", ".join(cfg.METHODS))
        print("Fleet sizes:", *cfg.SIZES)
        print("Seeds:", cfg.SEEDS[0], "to", cfg.SEEDS[-1])
        print("Training layouts:", cfg.TRAIN[0], "to", cfg.TRAIN[-1])
        print("Evaluation layouts:", cfg.CASES[0], "to", cfg.CASES[-1])
        print("Configuration SHA-256:", cfg.digest(cfg.C))
        return

    import workflow
    with workflow.lock():
        if action in ("run", "report"):
            workflow.update(action)
        elif action == "check":
            workflow.check()
        else:
            if not (cfg.ACTIVE / workflow.MANIFEST).is_file():
                parser.error("Generate results first with python revised/main.py run")
            workflow.verify_files(cfg.ACTIVE)
            if action == "replay":
                from replay import replay
                replay()
            else:
                import additional
                if action == "smoothness":
                    additional.smoothness()
                else:
                    additional.sensitivity()


if __name__ == "__main__":
    main()
