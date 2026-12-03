import pytest

from pinky_docking.infrared import BlackTapeDetector


def calibrated_detector(**changes):
    options = {
        "calibration_samples": 3,
        "baseline_alpha": 0.1,
        "absolute_delta": 300.0,
        "relative_delta": 0.25,
        "required_sensors": 2,
        "required_samples": 3,
    }
    options.update(changes)
    detector = BlackTapeDetector(**options)
    detector.update([2000, 2100, 1900])
    detector.update([2010, 2090, 1910])
    detector.update([1990, 2110, 1890])
    assert detector.ready
    assert detector.activate()
    return detector


def test_two_channels_must_change_for_three_consecutive_samples():
    detector = calibrated_detector()
    assert not detector.update([900, 2100, 1900])
    assert detector.consecutive_samples == 0
    assert not detector.update([900, 1000, 1900])
    assert not detector.update([900, 1000, 1900])
    assert detector.update([900, 1000, 1900])
    assert detector.detected


def test_short_reflectance_change_does_not_trigger():
    detector = calibrated_detector()
    assert not detector.update([900, 1000, 1900])
    assert not detector.update([2000, 2100, 1900])
    assert detector.consecutive_samples == 0


def test_invalid_channel_count_is_rejected():
    detector = BlackTapeDetector()
    with pytest.raises(ValueError):
        detector.update([100, 200])
