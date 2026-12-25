"""Classical tilt estimates. All return the up direction in the sensor frame, (T, 3)."""
import numpy as np

from .data import unit, up_from_quat


def rotate_step(u, w, dt):
    """Turn the up vector over one time step, given the angular rate w (rad/s).

    The sensor turns by angle |w| dt, so a direction fixed to the earth turns by the
    opposite angle when seen from the sensor (Rodrigues' formula).
    """
    rate = np.sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2])
    if rate < 1e-12:
        return u
    a = w / rate
    angle = -rate * dt
    c, s = np.cos(angle), np.sin(angle)
    a_cross_u = np.array(
        [a[1] * u[2] - a[2] * u[1], a[2] * u[0] - a[0] * u[2], a[0] * u[1] - a[1] * u[0]]
    )
    return u * c + a_cross_u * s + a * (a @ u) * (1 - c)


def accelerometer_only(acc):
    """At rest the accelerometer measures only gravity, so it points up."""
    return unit(acc)


def complementary_filter(acc, gyr, dt, tau):
    """Follow the gyroscope, and pull slowly towards the accelerometer.

    tau (seconds) is the time constant of the correction. A large tau trusts the
    gyroscope more. tau = inf means gyroscope only.
    """
    gain = dt / (tau + dt)
    acc_up = unit(acc)
    out = np.empty_like(acc_up)
    u = acc_up[0]
    out[0] = u
    for t in range(1, len(acc)):
        u = rotate_step(u, gyr[t], dt)            # predict
        u = u + gain * (acc_up[t] - u)            # correct
        u = u / np.sqrt(u @ u)
        out[t] = u
    return out


def vqf_filter(acc, gyr, dt):
    """VQF (Laidig & Seel, 2023), a strong published filter, with default settings."""
    from vqf import VQF

    result = VQF(dt).updateBatch(
        np.ascontiguousarray(gyr, dtype=float), np.ascontiguousarray(acc, dtype=float)
    )
    return up_from_quat(result["quat6D"])
