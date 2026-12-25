"""Score every method on the held-out test trials:  python -m imutilt.evaluate

Writes results/test_results.csv, results/summary.md and two figures.
Use --split val while developing. The test trials are for the final result only.
"""
import argparse
import csv
import json

import matplotlib
import numpy as np
import torch

from .data import TEST, VAL, load_trials
from .filters import accelerometer_only, complementary_filter, vqf_filter
from .metrics import tilt_error_deg, trial_rmse
from .model import TiltGRU
from .train import RESULTS, predict

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

LABELS = {
    "acc": "Accelerometer only", "gyro": "Gyroscope only",
    "cf": "Complementary filter (tuned)", "vqf": "VQF (default settings)",
    "gru": "GRU", "filter+gru": "Complementary filter + GRU",
    "vqf+gru": "VQF + GRU",
}


def load_models():
    models = {}
    for f in sorted(RESULTS.glob("*_seed*.pt")):
        c = torch.load(f, weights_only=True)
        m = TiltGRU(c["mode"], c["hidden"])
        m.load_state_dict(c["state"])
        models.setdefault(c["mode"], []).append(m)
    return models


def group(name):
    if "disturbed_" in name and "undisturbed" not in name:
        return "disturbed"
    return "slow" if "slow" in name else "fast"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["val", "test"], default="test")
    split = p.parse_args().split

    tau = json.loads((RESULTS / "tau.json").read_text())["tau"]
    trials = load_trials(TEST if split == "test" else VAL)
    models = load_models()
    methods = [m for m in LABELS if m in ("acc", "gyro", "cf", "vqf") or m in models]

    rows, estimates = [], []
    for t in trials:
        # one estimate per method, or one per seed for the networks
        est = {
            "acc": [accelerometer_only(t["acc"])],
            "gyro": [complementary_filter(t["acc"], t["gyr"], t["dt"], np.inf)],
            "cf": [complementary_filter(t["acc"], t["gyr"], t["dt"], tau)],
            "vqf": [vqf_filter(t["acc"], t["gyr"], t["dt"])],
        }
        for mode, ms in models.items():
            filt = est["vqf"][0] if mode == "vqf+gru" else est["cf"][0]
            est[mode] = [predict(m, {**t, "filt": filt}) for m in ms]
        estimates.append(est)
        rows.append({m: [trial_rmse(e, t) for e in est[m]] for m in methods})

    with open(RESULTS / f"{split}_results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["trial"] + methods)
        for t, r in zip(trials, rows):
            w.writerow([t["name"]] + [f"{np.mean(r[m]):.2f}" for m in methods])

    kinds = np.array([group(t["name"]) for t in trials])
    lines = ["| Method | All | Slow | Fast | Disturbed |", "|---|---|---|---|---|"]
    for m in methods:
        score = np.array([r[m] for r in rows])  # (trials, seeds)
        cells = []
        for k in ("all", "slow", "fast", "disturbed"):
            per_seed = score[kinds == k].mean(0) if k != "all" else score.mean(0)
            spread = f" ± {per_seed.std(ddof=1):.2f}" if len(per_seed) > 1 else ""
            cells.append(f"{per_seed.mean():.2f}{spread}")
        lines.append(f"| {LABELS[m]} | " + " | ".join(cells) + " |")
    table = "\n".join(lines)
    (RESULTS / f"{split}_summary.md").write_text(table + "\n", encoding="utf-8")
    print(table)

    shown = [m for m in methods if m not in ("acc", "gyro")]
    colors = {"cf": "#8a8a8a", "vqf": "#1b1b1b", "gru": "#d9822b", "filter+gru": "#2b6cb0",
              "vqf+gru": "#2f855a"}

    fig, ax = plt.subplots(figsize=(8, 5))
    y = np.arange(len(trials))
    for m in shown:
        ax.plot([np.mean(r[m]) for r in rows], y, "o", color=colors[m], label=LABELS[m])
    ax.set_yticks(y, [t["name"].replace("_", " ") for t in trials], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("RMS tilt error in the movement phase (degrees)")
    ax.set_xlim(left=0)
    ax.grid(axis="x", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / f"{split}_per_trial.png", dpi=150)

    # error over time, in the trial where the tuned filter has its largest error
    i = int(np.argmax([r["cf"][0] for r in rows]))
    t = trials[i]
    fig, ax = plt.subplots(figsize=(8, 3.5))
    time = np.arange(len(t["acc"])) * t["dt"]
    for m in shown:
        e = tilt_error_deg(estimates[i][m][0], t["up"])
        e[~t["valid"]] = np.nan
        ax.plot(time, e, color=colors[m], lw=0.8, label=LABELS[m])
    ax.set(xlabel="Time (s)", ylabel="Tilt error (degrees)",
           title=t["name"].replace("_", " "))
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / f"{split}_error_over_time.png", dpi=150)


if __name__ == "__main__":
    main()
