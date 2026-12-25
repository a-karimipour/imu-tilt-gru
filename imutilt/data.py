"""Load the BROAD trials and prepare them for the filters and the networks.

Every trial becomes a dictionary with
  acc   (T, 3)  accelerometer in m/s^2, sensor frame
  gyr   (T, 3)  gyroscope in rad/s, sensor frame
  up    (T, 3)  reference: the "up" direction seen from the sensor (unit vector)
  valid (T,)    True where the optical reference exists
  move  (T,)    True in the movement phase (errors are only computed there)
"""
import os
from pathlib import Path

import numpy as np
from scipy.io import loadmat

DATA_DIR = Path(os.environ.get("BROAD_DIR", Path.home() / "imu-data" / "broad"))

# The split is by whole trial, so no part of a test recording is seen in training.
# It was fixed before any model was trained. Each part has slow, fast, rotation,
# translation, combined and disturbed trials.
TEST = (3, 5, 7, 9, 12, 14, 16, 18, 20, 21, 25, 27, 31, 39)
VAL = (2, 8, 11, 17, 22, 24, 30, 37)
TRAIN = tuple(i for i in range(1, 40) if i not in TEST + VAL)

STEP = 3  # average 3 samples: 285.7 Hz -> 95.2 Hz, which makes training faster


def up_from_quat(q):
    """Up direction in the sensor frame, from a sensor-to-earth quaternion (w, x, y, z).

    This is the third row of the rotation matrix, so it does not depend on heading.
    """
    w, x, y, z = q.T
    return np.stack(
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], axis=1
    )


def block_mean(x, step=STEP):
    """Average every `step` samples (samples left over at the end are dropped)."""
    n = len(x) // step
    return x[: n * step].reshape(n, step, *x.shape[1:]).mean(axis=1)


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def load_trial(number, data_dir=DATA_DIR):
    files = sorted(Path(data_dir).glob(f"{number:02d}_*.mat"))
    if len(files) != 1:
        raise FileNotFoundError(f"trial {number:02d} not found in {data_dir}")
    m = loadmat(files[0], squeeze_me=True)

    up = block_mean(up_from_quat(m["opt_quat"]))  # stays NaN if a sample is missing
    valid = ~np.isnan(up).any(axis=1)
    up[valid] = unit(up[valid])
    up[~valid] = 0.0
    return {
        "name": files[0].stem,
        "dt": STEP / float(m["sampling_rate"]),
        "acc": block_mean(m["imu_acc"]),
        "gyr": block_mean(m["imu_gyr"]),
        "up": up,
        "valid": valid,
        "move": block_mean(m["movement"].astype(float)) > 0.5,
    }


def load_trials(numbers, data_dir=DATA_DIR):
    return [load_trial(n, data_dir) for n in numbers]
