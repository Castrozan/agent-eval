from pathlib import Path

import yaml

from agent_eval.metrics import MetricName


PRESETS_DIRECTORY = Path(__file__).parent.parent / "presets"

FALLBACK_THRESHOLD = 0.80

HALLUCINATION_METRIC_DEFAULT_THRESHOLD = 0.15


def _is_lower_is_better_metric(metric_name: str) -> bool:
    return "hallucination" in metric_name


class ThresholdConfig:
    def __init__(self, thresholds: dict[str, float]):
        self._thresholds = thresholds

    @classmethod
    def from_preset_name(cls, preset_name: str) -> "ThresholdConfig":
        preset_path = PRESETS_DIRECTORY / f"{preset_name}.yaml"
        if not preset_path.exists():
            available = [p.stem for p in PRESETS_DIRECTORY.glob("*.yaml")]
            raise ValueError(
                f"Preset '{preset_name}' not found. Available: {', '.join(sorted(available))}"
            )
        return cls.from_yaml_file(preset_path)

    @classmethod
    def from_yaml_file(cls, yaml_path: Path) -> "ThresholdConfig":
        with open(yaml_path) as threshold_file:
            raw = yaml.safe_load(threshold_file)
        return cls(raw or {})

    @classmethod
    def from_dict(cls, thresholds: dict[str, float]) -> "ThresholdConfig":
        return cls(dict(thresholds))

    @classmethod
    def standard(cls) -> "ThresholdConfig":
        return cls.from_preset_name("standard")

    def get(self, metric_name: str) -> float:
        if metric_name in self._thresholds:
            return self._thresholds[metric_name]
        metric_enum_value = metric_name.replace("-", "_")
        if metric_enum_value in self._thresholds:
            return self._thresholds[metric_enum_value]
        return FALLBACK_THRESHOLD

    def set(self, metric_name: str, value: float) -> None:
        self._thresholds[metric_name] = value

    def save_to_yaml_file(self, yaml_path: Path) -> None:
        yaml_path.parent.mkdir(parents=True, exist_ok=True)
        with open(yaml_path, "w") as threshold_file:
            yaml.dump(self._thresholds, threshold_file, default_flow_style=False, sort_keys=True)

    def as_dict(self) -> dict[str, float]:
        return dict(self._thresholds)

    def list_available_presets(self) -> list[str]:
        return sorted(p.stem for p in PRESETS_DIRECTORY.glob("*.yaml"))
