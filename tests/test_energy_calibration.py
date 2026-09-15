from __future__ import annotations

import pytest

from sanitation_vision.energy_calibration import EnergyTrial, fit_energy_model, integrate_energy_wh, parse_trial


TRUE = (0.42, 0.16, 32.0, 145.0)


def trial(identifier: str, distance: float, turn_deg: float, duration: float, cleaning: float) -> EnergyTrial:
    turn_rad = abs(turn_deg) * 3.141592653589793 / 180.0
    energy = TRUE[0] * distance + TRUE[1] * turn_rad + TRUE[2] * duration / 3600 + TRUE[3] * cleaning / 3600
    return EnergyTrial(identifier, distance, turn_rad, duration, cleaning, energy)


def test_trapezoid_integrates_voltage_current() -> None:
    samples = [
        {"timestamp_s": 0, "voltage_v": 24, "current_a": 2},
        {"timestamp_s": 10, "voltage_v": 24, "current_a": 2},
    ]
    assert integrate_energy_wh(samples) == pytest.approx(48 * 10 / 3600)


def test_parse_trial_infers_duration_from_samples() -> None:
    result = parse_trial({
        "trial_id": "idle", "samples": [
            {"timestamp_s": 2, "power_w": 30},
            {"timestamp_s": 12, "power_w": 30},
        ]
    })
    assert result.duration_s == 10
    assert result.energy_wh == pytest.approx(30 * 10 / 3600)


def test_nonnegative_model_recovers_known_coefficients_and_validates() -> None:
    calibration = [
        trial("c0", 0, 0, 30, 0), trial("c1", 0, 0, 60, 0),
        trial("c2", 10, 0, 12, 0), trial("c3", 20, 0, 22, 0),
        trial("c4", 0, 90, 4, 0), trial("c5", 0, 180, 7, 0),
        trial("c6", 0, 0, 20, 20), trial("c7", 5, 45, 15, 8),
    ]
    validation = [
        trial("v0", 8, 30, 14, 4), trial("v1", 15, 120, 24, 10),
        trial("v2", 2, 270, 12, 0), trial("v3", 0, 0, 45, 25),
    ]
    report = fit_energy_model(calibration, validation)
    assert report["qualified"]
    for name, expected in zip(report["coefficients"], TRUE):
        assert report["coefficients"][name] == pytest.approx(expected, rel=1e-7, abs=1e-7)
    assert report["validation"]["metrics"]["mape"] < 1e-8


def test_rank_deficient_trials_are_rejected() -> None:
    calibration = [trial(f"c{i}", i + 1, 0, i + 2, 0) for i in range(8)]
    with pytest.raises(ValueError, match="not identifiable"):
        fit_energy_model(calibration, [])


def test_missing_independent_validation_cannot_qualify() -> None:
    calibration = [
        trial("c0", 0, 0, 30, 0), trial("c1", 0, 0, 60, 0),
        trial("c2", 10, 0, 12, 0), trial("c3", 20, 0, 22, 0),
        trial("c4", 0, 90, 4, 0), trial("c5", 0, 180, 7, 0),
        trial("c6", 0, 0, 20, 20), trial("c7", 5, 45, 15, 8),
    ]
    report = fit_energy_model(calibration)
    assert not report["qualified"]
    assert not report["checks"]["validation_trial_count"]
