"""Choose tau of the complementary filter on the training + validation trials.

    python -m imutilt.tune_filter
"""
import json

import numpy as np

from .data import TRAIN, VAL, load_trials
from .filters import complementary_filter
from .metrics import trial_rmse
from .train import RESULTS

TAUS = (0.3, 1, 2, 3, 5, 8, 12, 20, 40)


def main():
    trials = load_trials(TRAIN + VAL)
    table = {}
    for tau in TAUS:
        table[tau] = float(np.mean([
            trial_rmse(complementary_filter(t["acc"], t["gyr"], t["dt"], tau), t)
            for t in trials]))
        print(f"tau {tau:5} s   mean RMSE {table[tau]:.2f} deg", flush=True)
    tau = min(table, key=table.get)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "tau.json").write_text(json.dumps({"tau": tau, "table": table}, indent=1))
    print("chosen tau:", tau)


if __name__ == "__main__":
    main()
