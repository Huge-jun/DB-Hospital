"""Black floor-tape detection using Pinky's three infrared ADC channels."""

from __future__ import annotations


class BlackTapeDetector:
    """Learn the current floor, then debounce a large reflectance change."""

    def __init__(
        self,
        *,
        calibration_samples: int = 10,
        baseline_alpha: float = 0.10,
        absolute_delta: float = 300.0,
        relative_delta: float = 0.25,
        required_sensors: int = 2,
        required_samples: int = 3,
    ) -> None:
        if calibration_samples <= 0:
            raise ValueError("IR calibration_samples는 0보다 커야 합니다.")
        if not 0.0 < baseline_alpha <= 1.0:
            raise ValueError("IR baseline_alpha는 0보다 크고 1 이하여야 합니다.")
        if absolute_delta <= 0.0 or relative_delta <= 0.0:
            raise ValueError("IR 감지 변화량은 0보다 커야 합니다.")
        if not 1 <= required_sensors <= 3:
            raise ValueError("IR required_sensors는 1~3이어야 합니다.")
        if required_samples <= 0:
            raise ValueError("IR required_samples는 0보다 커야 합니다.")

        self.calibration_samples = calibration_samples
        self.baseline_alpha = baseline_alpha
        self.absolute_delta = absolute_delta
        self.relative_delta = relative_delta
        self.required_sensors = required_sensors
        self.required_samples = required_samples
        self.baseline: list[float] | None = None
        self.values: list[int] | None = None
        self.changed: list[bool] = [False, False, False]
        self.active = False
        self.detected = False
        self._baseline_samples = 0
        self._consecutive_samples = 0

    @property
    def ready(self) -> bool:
        return (
            self.baseline is not None
            and self._baseline_samples >= self.calibration_samples
        )

    @property
    def consecutive_samples(self) -> int:
        return self._consecutive_samples

    def activate(self) -> bool:
        if not self.ready:
            return False
        self.active = True
        self.detected = False
        self.changed = [False, False, False]
        self._consecutive_samples = 0
        return True

    def deactivate(self) -> None:
        self.active = False
        self.detected = False
        self.changed = [False, False, False]
        self._consecutive_samples = 0

    def update(self, values) -> bool:
        samples = [int(value) for value in values]
        if len(samples) != 3:
            raise ValueError("IR 센서 값은 정확히 3개여야 합니다.")
        self.values = samples

        if self.baseline is None:
            self.baseline = [float(value) for value in samples]
            self._baseline_samples = 1
            return False

        if not self.active:
            alpha = self.baseline_alpha
            self.baseline = [
                old + alpha * (value - old)
                for old, value in zip(self.baseline, samples)
            ]
            self._baseline_samples += 1
            return False

        self.changed = [
            abs(value - reference)
            >= max(self.absolute_delta, abs(reference) * self.relative_delta)
            for value, reference in zip(samples, self.baseline)
        ]
        if sum(self.changed) >= self.required_sensors:
            self._consecutive_samples += 1
        else:
            self._consecutive_samples = 0
        self.detected = self._consecutive_samples >= self.required_samples
        return self.detected

