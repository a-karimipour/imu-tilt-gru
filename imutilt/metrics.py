"""The error measure: the angle between the estimated and the true up direction."""
import numpy as np


def tilt_error_deg(estimate, up):
    # arctan2 is accurate for very small angles, where arccos is not
    cross = np.linalg.norm(np.cross(estimate, up), axis=1)
    dot = (estimate * up).sum(axis=1)
    return np.degrees(np.arctan2(cross, dot))


def trial_rmse(estimate, trial):
    """RMS tilt error in degrees over the movement phase of one trial."""
    use = trial["valid"] & trial["move"]
    return float(np.sqrt(np.mean(tilt_error_deg(estimate[use], trial["up"][use]) ** 2)))
