# IMU tilt estimation: classical filters and a small GRU

Can a small neural network estimate the tilt of an IMU from raw accelerometer and
gyroscope signals, and can it improve a good sensor-fusion filter?

**Short answer, for this dataset and this small network: no.** The published filter VQF had
the lowest average error on the test trials. A GRU that corrects VQF looked slightly better
on the validation trials, but the gain disappeared on the test trials.

## Task

- **Input:** 3-axis accelerometer and 3-axis gyroscope. No magnetometer.
- **Output:** the "up" direction seen from the sensor (its tilt, without heading), at every
  time step, using only past samples.
- **Reference:** optical motion capture.
- **Error:** the angle between the estimated and the true up direction. RMS over the
  movement phase of each trial, then the average over trials.

At rest the accelerometer shows directly where "up" is. When the sensor moves, its own
acceleration is added to gravity. The gyroscope can bridge this, but its error grows with
time. Sensor fusion combines the two.

## Data

[BROAD](https://github.com/dlaidig/broad) (Laidig, Caruso, Cereatti, Seel, 2021,
[doi:10.3390/data6070072](https://doi.org/10.3390/data6070072), CC BY 4.0): 39 trials of one
IMU moved **by hand**, not worn on a body. The data is not included here.

The split is by whole trial and was fixed before any training: 17 training, 8 validation,
14 test. The signals are averaged from 286 Hz to 95 Hz, and all methods get the same input.

## Methods

| Method | What it does |
|---|---|
| Accelerometer only, gyroscope only | show why fusion is needed |
| Complementary filter | follows the gyroscope, pulled slowly to the accelerometer; time constant 5 s, tuned on training and validation trials |
| [VQF](https://github.com/dlaidig/vqf) | published filter that also estimates the gyroscope bias; default settings |
| GRU | 64 hidden units, estimates the up direction from the raw signals |
| Filter + GRU | the GRU also gets the filter output and learns only a correction |

For training, each 4.2 s window is turned by a random rotation. This is the same as mounting
the sensor in another direction, so the signals stay physically correct.

## Results on the 14 test trials

Mean RMS tilt error in degrees. For the networks: mean ± standard deviation over three seeds.

| Method | All | Slow | Fast | Disturbed |
|---|---|---|---|---|
| Accelerometer only | 27.49 | 5.46 | 49.42 | 27.61 |
| Gyroscope only | 29.77 | 30.76 | 20.18 | 40.53 |
| Complementary filter (tuned) | 3.49 | 1.53 | 5.50 | 3.44 |
| VQF (default settings) | 0.60 | 0.38 | 0.78 | 0.67 |
| GRU | 6.88 ± 0.90 | 1.76 ± 0.40 | 13.26 ± 2.22 | 5.31 ± 0.39 |
| Complementary filter + GRU | 3.42 ± 0.01 | 1.57 ± 0.05 | 5.42 ± 0.03 | 3.24 ± 0.06 |
| VQF + GRU | 0.63 ± 0.01 | 0.38 ± 0.00 | 0.91 ± 0.04 | 0.61 ± 0.04 |

![Error per trial](results/test_per_trial.png)

- **The GRU alone did poorly in fast movement** (13.3°). It was close to the simple filter
  in slow movement.
- **The GRU hardly improved the simple filter** (3.42° against 3.49°).
- **VQF + GRU did not beat VQF.** On validation it was better (0.78° against 0.86°), on test
  it was not (0.63° against 0.60°). It was better in only 3 of the 14 test trials.
- The correction helped in some trials where VQF had a larger error (21, 31). It made fast
  translation worse (16, 18). Only one fast translation trial is in the training set, which
  may be the reason; I did not test this.

## Limits

- One IMU, one lab and hand-made motion. The results say nothing yet about other sensors or
  about sensors worn on a body.
- The default settings of VQF were chosen by its authors on six datasets that include all
  39 BROAD trials ([paper](https://arxiv.org/abs/2203.17024), section 3.2). So the test trials
  are not fully new for VQF.
- Little training data and one small network. The settings were not searched. A larger network
  trained on more data can do better: the VQF paper reports that the network RIANN comes
  close to VQF.
- The complementary filter does not estimate the gyroscope bias, so it is a weak baseline.

## Next steps

Train on several datasets with different sensors, add simulated gyroscope bias to the
training data, and test on sensors worn on the body.

## Run it

```
git clone https://github.com/dlaidig/broad
set BROAD_DIR=path\to\broad\data_mat        (Linux: export BROAD_DIR=...)
pip install -r requirements.txt

python -m pytest                             # no dataset needed
python -m imutilt.tune_filter
python -m imutilt.train --mode vqf+gru --seed 0      # also: gru, filter+gru
python -m imutilt.evaluate
```

One training run took 11 to 15 minutes on a laptop CPU. The trained networks are in `results/`.
Used: Python 3.11, PyTorch 2.10, BROAD commit `7e2f818`.

AI coding tools were used to write this project.

## Licence

Code: MIT. The BROAD data has its own licence (CC BY 4.0).
