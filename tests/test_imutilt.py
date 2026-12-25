"""Checks on made-up signals with a known answer. No dataset needed."""
import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from imutilt import data, filters, metrics, train
from imutilt.model import TiltGRU

DT = 0.01


def simulate(gyr):
    """True up direction and ideal accelerometer for a sensor turning with rate gyr."""
    R = Rotation.identity()          # sensor-to-earth
    up = []
    for t, w in enumerate(gyr):
        if t > 0:
            R = R * Rotation.from_rotvec(w * DT)
        up.append(R.inv().apply([0, 0, 1]))
    up = np.array(up)
    return up, 9.81 * up


@pytest.fixture
def motion():
    t = np.arange(2000) * DT
    return np.stack([np.sin(t), 0.5 * np.cos(2 * t), 0.3 * np.ones_like(t)], axis=1)


def test_up_from_quat_matches_scipy():
    R = Rotation.random(50, random_state=0)
    q = R.as_quat()[:, [3, 0, 1, 2]]  # scipy uses x y z w
    assert np.allclose(data.up_from_quat(q), R.inv().apply([0, 0, 1]))


def test_gyroscope_only_follows_a_perfect_gyroscope(motion):
    up, acc = simulate(motion)
    est = filters.complementary_filter(acc, motion, DT, tau=np.inf)
    assert metrics.tilt_error_deg(est, up).max() < 1e-6


def test_filter_limits_the_drift_of_a_biased_gyroscope(motion):
    up, acc = simulate(motion)
    biased = motion + np.radians(1.0)
    drift = metrics.tilt_error_deg(filters.complementary_filter(acc, biased, DT, np.inf), up)
    fused = metrics.tilt_error_deg(filters.complementary_filter(acc, biased, DT, 1.0), up)
    assert drift[-1] > 5
    assert fused.max() < 2.5


def test_vqf_uses_the_same_frame(motion):
    up, acc = simulate(motion)
    est = filters.vqf_filter(acc, motion, DT)
    assert metrics.tilt_error_deg(est, up)[500:].max() < 1


def test_tilt_error_of_a_known_angle():
    a = np.radians(0.01)
    est = np.array([[0, np.sin(a), np.cos(a)], [1.0, 0, 0]])
    up = np.array([[0, 0, 1.0], [0, 0, 1.0]])
    assert np.allclose(metrics.tilt_error_deg(est, up), [0.01, 90])


def test_split_has_no_overlap_and_covers_all_trials():
    parts = data.TRAIN + data.VAL + data.TEST
    assert sorted(parts) == list(range(1, 40))


def test_rotated_window_is_still_a_valid_recording(motion):
    """After augmentation the filter must still find the rotated reference."""
    up, acc = simulate(motion)
    t = {"acc": acc, "gyr": motion, "up": up, "filt": up, "valid": np.ones(len(up), bool)}
    x, _ = train.make_batch([t], 4, 400, np.random.default_rng(0))
    for b in range(4):
        est = filters.complementary_filter(
            x["acc"][b].numpy().astype(float), x["gyr"][b].numpy().astype(float), DT, np.inf)
        assert metrics.tilt_error_deg(est, x["up"][b].numpy()).max() < 0.01


@pytest.mark.parametrize("mode", ["gru", "filter+gru", "vqf+gru"])
def test_network_is_causal_and_gives_unit_vectors(mode):
    torch.manual_seed(0)
    model = TiltGRU(mode)
    if mode != "gru":
        torch.nn.init.normal_(model.out.weight)
    x = [torch.randn(1, 60, 3) for _ in range(3)]
    y = model(*x)
    changed = [v.clone() for v in x]
    for v in changed:
        v[:, 40:] += 1.0  # changing the future must not change the past
    y2 = model(*changed)
    assert torch.allclose(y[:, :40], y2[:, :40])
    assert not torch.allclose(y[:, 40:], y2[:, 40:])
    assert torch.allclose(y.norm(dim=-1), torch.ones(1, 60))


def test_untrained_hybrid_equals_the_filter():
    filt = torch.nn.functional.normalize(torch.randn(1, 20, 3), dim=-1)
    y = TiltGRU("filter+gru")(torch.randn(1, 20, 3), torch.randn(1, 20, 3), filt)
    assert torch.allclose(y, filt, atol=1e-6)
