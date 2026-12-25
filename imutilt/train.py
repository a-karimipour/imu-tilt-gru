"""Train one network:  python -m imutilt.train --mode gru --seed 0"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .data import TRAIN, VAL, load_trials
from .filters import complementary_filter, vqf_filter
from .metrics import trial_rmse
from .model import MODES, TiltGRU

RESULTS = Path(__file__).resolve().parent.parent / "results"
KEYS = ("acc", "gyr", "filt", "up")


def random_rotations(n, rng):
    """n random rotation matrices (from random unit quaternions)."""
    q = rng.normal(size=(n, 4))
    w, x, y, z = (q / np.linalg.norm(q, axis=1, keepdims=True)).T
    return np.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ], axis=1).reshape(n, 3, 3)


def make_batch(trials, batch, length, rng):
    """Random windows. Longer trials are chosen more often.

    Augmentation: each window is turned by one random rotation. This is the same as
    mounting the sensor in another direction, so the physics stays correct.
    """
    n = np.array([len(t["acc"]) for t in trials], dtype=float)
    R = random_rotations(batch, rng)
    out = {k: np.empty((batch, length, 3), np.float32) for k in KEYS}
    mask = np.empty((batch, length), np.float32)
    for b, i in enumerate(rng.choice(len(trials), size=batch, p=n / n.sum())):
        t = trials[i]
        s = rng.integers(0, len(t["acc"]) - length)
        for k in KEYS:
            out[k][b] = t[k][s:s + length] @ R[b].T
        mask[b] = t["valid"][s:s + length]
    return {k: torch.from_numpy(v) for k, v in out.items()}, torch.from_numpy(mask)


def predict(model, trial):
    """Run the network once over a whole trial, from the first sample to the last."""
    x = [torch.tensor(trial[k], dtype=torch.float32)[None] for k in ("acc", "gyr", "filt")]
    model.eval()
    with torch.no_grad():
        y = model(*x)[0].numpy().astype(float)
    model.train()
    return y


def add_filter(trials, mode, tau):
    """Store the filter output that this kind of network needs in t["filt"]."""
    for t in trials:
        if mode == "vqf+gru":
            t["filt"] = vqf_filter(t["acc"], t["gyr"], t["dt"])
        else:  # "filter+gru"; the plain "gru" ignores it
            t["filt"] = complementary_filter(t["acc"], t["gyr"], t["dt"], tau)
    return trials


def mean_rmse(model, trials):
    return float(np.mean([trial_rmse(predict(model, t), t) for t in trials]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=MODES, default="gru")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--length", type=int, default=400, help="window, samples (400 = 4.2 s)")
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--threads", type=int, default=1)
    a = p.parse_args()

    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    tau = json.loads((RESULTS / "tau.json").read_text())["tau"]
    train = add_filter(load_trials(TRAIN), a.mode, tau)
    val = add_filter(load_trials(VAL), a.mode, tau)

    model = TiltGRU(a.mode, a.hidden)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps, eta_min=1e-5)
    warmup = 50  # the first half second is not scored: the network must first settle
    name = f"{a.mode.replace('+', '_')}_seed{a.seed}"
    best, history, start = np.inf, [], time.time()

    for step in range(1, a.steps + 1):
        x, mask = make_batch(train, a.batch, a.length, rng)
        y = model(x["acc"], x["gyr"], x["filt"])
        # squared distance between unit vectors = squared angle, for small angles
        err = ((y - x["up"]) ** 2).sum(-1) * mask
        loss = err[:, warmup:].sum() / mask[:, warmup:].sum()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        schedule.step()

        if step % 250 == 0 or step == a.steps:
            v = mean_rmse(model, val)
            history.append([step, loss.item(), v])
            print(f"{name} step {step} loss {loss.item():.5f} val {v:.2f} deg "
                  f"{time.time() - start:.0f}s", flush=True)
            if v < best:  # keep the network that is best on the validation trials
                best = v
                torch.save({"mode": a.mode, "hidden": a.hidden, "state": model.state_dict(),
                            "val": v, "step": step}, RESULTS / f"{name}.pt")
    (RESULTS / f"{name}.json").write_text(json.dumps({"args": vars(a), "history": history}))


if __name__ == "__main__":
    main()
