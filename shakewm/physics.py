"""Physical supervision on the 200 Hz acquisition clock inside a 100 ms tubelet."""

import numpy as np

AXES = ("ax", "ay", "az", "wx", "wy", "wz")
FEATURES = (
    *(f"integral_{half}_{axis}" for half in (1, 2) for axis in AXES),
    *(f"rms_{axis}" for axis in AXES),
    "peak_acceleration",
    "peak_jerk",
    "rms_acceleration_norm",
    "rms_angular_speed",
    "power_0_5",
    "power_5_15",
    "power_15_nyquist",
)
PEAK_JERK = FEATURES.index("peak_jerk")


def physics_targets(samples, hz=200):
    """Return signed half-window integrals and once-log1p-compressed envelope/power."""
    x = np.asarray(samples, dtype=np.float64)
    if x.shape[-2:] != (20, 6) or hz != 200 or not np.isfinite(x).all():
        raise ValueError("expected finite 100 ms tubelets of 200 Hz six-axis IMU")
    impulse = x.reshape(*x.shape[:-2], 2, 10, 6).sum(-2).reshape(*x.shape[:-2], 12) / hz
    rms = np.sqrt(np.mean(x**2, axis=-2))
    accel = x[..., :3]
    peak = np.linalg.norm(accel, axis=-1).max(-1)
    jerk = np.linalg.norm(np.diff(accel, axis=-2) * hz, axis=-1).max(-1)
    # Sum axis periodograms, preserving frequency even for signed or rotating acceleration.
    power = (np.abs(np.fft.rfft(accel, axis=-2)) ** 2).sum(-1) / 20**2
    power[..., 1:-1] *= 2  # one-sided Parseval normalization; retain DC and Nyquist once
    freq = np.fft.rfftfreq(20, 1 / hz)
    bands = [power[..., mask].sum(-1) for mask in (freq < 5, (freq >= 5) & (freq < 15), freq >= 15)]
    envelope = np.stack(
        (peak, jerk, np.linalg.norm(rms[..., :3], axis=-1), np.linalg.norm(rms[..., 3:], axis=-1), *bands), axis=-1
    )
    return np.concatenate((impulse, np.log1p(rms), np.log1p(envelope)), axis=-1).astype(np.float32)
