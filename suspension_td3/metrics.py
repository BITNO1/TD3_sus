import numpy as np


def rms(values) -> float:
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(values**2)))


def summarize_rollout(history: dict[str, list[float]], dt: float) -> dict[str, float]:
    drive_power = np.asarray(history["drive_power"], dtype=np.float64)
    regen_power = np.asarray(history["regen_power"], dtype=np.float64)
    elec_power = np.asarray(history["elec_power"], dtype=np.float64)
    return {
        "acc_rms": rms(history["acc"]),
        "def_rms": rms(history["deflection"]),
        "tire_rms": rms(history["tire_deflection"]),
        "force_rms": rms(history["force"]),
        "force_rate_rms": rms(history["force_rate"]),
        "energy_drive": float(drive_power.sum() * dt),
        "energy_regen": float(regen_power.sum() * dt),
        "energy_net": float(elec_power.sum() * dt),
        "peak_drive_power": float(drive_power.max(initial=0.0)),
        "constraint_total": float(np.asarray(history["constraint_cost"], dtype=np.float64).sum() * dt),
        "comfort_violation_total": float(
            np.asarray(history["comfort_violation"], dtype=np.float64).sum() * dt
        ),
    }

