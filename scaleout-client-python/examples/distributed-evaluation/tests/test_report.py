import contextlib
import io
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "client"))

import report  # noqa: E402
import startup  # noqa: E402

SCHEMA_KEYS = {
    "map_50",
    "map_50_95",
    "precision",
    "recall",
    "f1",
    "latency_ms",
    "per_class",
    "hardware_profile",
    "model_framework",
    "eval_duration_s",
}


class FakeModel:
    """Mirrors ScaleoutModel: has_inference_model is a property; the stream is a context manager."""

    def __init__(self, fmt="onnx", stream=b"x"):
        self._fmt, self._stream = fmt, stream

    @property
    def has_inference_model(self):
        return self._stream is not None

    def get_inference_model_format(self):
        return self._fmt

    @contextlib.contextmanager
    def get_inference_model_stream(self):
        yield io.BytesIO(self._stream)


def test_latency_percentiles_median():
    assert report.compute_latency_percentiles([1, 2, 3, 4, 5])["p50"] == 3


def test_latency_percentiles_empty_raises():
    with pytest.raises(ValueError, match="at least one"):
        report.compute_latency_percentiles([])


def test_build_metric_schema_has_arena_keys():
    out = report.build_metric_schema(
        map_50=0.5,
        map_50_95=0.4,
        precision=0.6,
        recall=0.7,
        f1=0.65,
        per_class={"a": {"precision": 1.0, "recall": 1.0, "ap_50": 1.0}},
        latency_ms={"p50": 1.0, "p95": 2.0, "p99": 3.0},
        hardware_profile="cpu-baseline",
        model_framework="onnx",
        eval_duration_s=1.5,
    )
    assert set(out) == SCHEMA_KEYS


def test_validate_returns_report_and_passes_existing_file(monkeypatch):
    monkeypatch.setenv("ARENA_EVAL_DATASET_YAML", "/data/val.yaml")
    seen = {}

    def fake_eval(path, dataset, hardware):
        seen.update(path=path, exists=os.path.exists(path), dataset=dataset, hardware=hardware)
        return {"sentinel": True}

    monkeypatch.setattr(report, "evaluate_file", fake_eval)
    assert startup.validate(FakeModel()) == {"sentinel": True}
    assert seen["path"].endswith(".onnx")
    assert seen["exists"]
    assert seen["dataset"] == "/data/val.yaml"
    assert seen["hardware"] == "cpu-baseline"


def test_validate_requires_dataset_env(monkeypatch):
    monkeypatch.delenv("ARENA_EVAL_DATASET_YAML", raising=False)
    with pytest.raises(RuntimeError, match="ARENA_EVAL_DATASET_YAML"):
        startup.validate(FakeModel())


def test_validate_requires_inference_model(monkeypatch):
    monkeypatch.setenv("ARENA_EVAL_DATASET_YAML", "/data/val.yaml")
    with pytest.raises(RuntimeError, match="inference model"):
        startup.validate(FakeModel(stream=None))


def _write(path, text):
    path.write_text(text)
    return str(path)


def test_resolve_dataset_yaml_makes_relative_path_absolute(tmp_path):
    import yaml

    src = _write(tmp_path / "dataset.yaml", "path: .\ntrain: images/train\nval: images/val\nnames:\n  0: a\n")
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    resolved = report.resolve_dataset_yaml(src, str(out_dir))

    with open(resolved) as f:
        data = yaml.safe_load(f)
    assert data["path"] == str(tmp_path)
    assert data["val"] == "images/val"
    assert data["names"] == {0: "a"}


def test_resolve_dataset_yaml_defaults_path_to_the_yaml_folder(tmp_path):
    import yaml

    src = _write(tmp_path / "dataset.yaml", "train: images/train\nval: images/val\nnames:\n  0: a\n")

    resolved = report.resolve_dataset_yaml(src, str(tmp_path))

    with open(resolved) as f:
        data = yaml.safe_load(f)
    assert data["path"] == str(tmp_path)


def test_resolve_dataset_yaml_keeps_an_absolute_path(tmp_path):
    import yaml

    src = _write(tmp_path / "dataset.yaml", "path: /data/elsewhere\nval: images/val\nnames:\n  0: a\n")

    resolved = report.resolve_dataset_yaml(src, str(tmp_path))

    with open(resolved) as f:
        data = yaml.safe_load(f)
    assert data["path"] == "/data/elsewhere"


def test_resolve_dataset_yaml_rejects_a_non_mapping(tmp_path):
    src = _write(tmp_path / "dataset.yaml", "- just\n- a list\n")

    with pytest.raises(ValueError, match="dataset"):
        report.resolve_dataset_yaml(src, str(tmp_path))
