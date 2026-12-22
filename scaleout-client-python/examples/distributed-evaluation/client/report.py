"""Evaluation and report schema for the distributed-evaluation example.

``build_metric_schema`` and ``compute_latency_percentiles`` are copies of
Arena's ``arena/evaluator/schema.py`` and ``evaluate_file`` is a copy of
``arena/evaluator/cv_evaluator.py::evaluate``. Keep them in step with Arena so
that a client's report has exactly the structure of a central evaluation.
"""

from __future__ import annotations

import math
import os
import tempfile
import time


def compute_latency_percentiles(latencies_ms: list[float]) -> dict:
    if not latencies_ms:
        raise ValueError("compute_latency_percentiles requires at least one measurement")
    s = sorted(latencies_ms)

    def percentile(p: float) -> float:
        if len(s) == 1:
            return s[0]
        rank = p / 100 * (len(s) - 1)
        lo, hi = math.floor(rank), math.ceil(rank)
        if lo == hi:
            return s[lo]
        return s[lo] + (rank - lo) * (s[hi] - s[lo])

    return {"p50": percentile(50), "p95": percentile(95), "p99": percentile(99)}


def build_metric_schema(
    map_50: float,
    map_50_95: float,
    precision: float,
    recall: float,
    f1: float,
    per_class: dict,
    latency_ms: dict,
    hardware_profile: str,
    model_framework: str,
    eval_duration_s: float,
) -> dict:
    return {
        "map_50": map_50,
        "map_50_95": map_50_95,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "latency_ms": latency_ms,
        "per_class": per_class,
        "hardware_profile": hardware_profile,
        "model_framework": model_framework,
        "eval_duration_s": eval_duration_s,
    }


def _model_framework(model_path: str) -> str:
    if model_path.endswith(".onnx"):
        return "onnx"
    if model_path.endswith((".torchscript", ".pt")):
        return "torchscript"
    return "unknown"


def _measure_inference_latencies_ms(model, num_samples: int = 20) -> list[float]:
    import numpy as np  # noqa: PLC0415  (lazy: heavy dependency, absent in unit tests)

    image = np.zeros((640, 640, 3), dtype=np.uint8)
    out = []
    for _ in range(num_samples):
        start = time.perf_counter()
        model.predict(source=image, verbose=False)
        out.append((time.perf_counter() - start) * 1000)
    return out


def resolve_dataset_yaml(dataset_yaml: str, out_dir: str) -> str:
    """Write a copy of the dataset yaml whose ``path`` is absolute.

    Ultralytics resolves a relative ``path`` (such as ``.``) against the
    process's working directory, not against the yaml's own folder, so a yaml
    that lives next to its images only works from that folder. A missing or
    relative ``path`` is made absolute relative to the yaml's folder.
    """
    import yaml  # noqa: PLC0415  (installed with ultralytics; lazy so tests load without it)

    with open(dataset_yaml) as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"dataset yaml {dataset_yaml} must contain a mapping")
    base = os.path.dirname(os.path.abspath(dataset_yaml))
    path = data.get("path") or "."
    data["path"] = path if os.path.isabs(path) else os.path.normpath(os.path.join(base, path))
    out = os.path.join(out_dir, "dataset.resolved.yaml")
    with open(out, "w") as f:
        yaml.safe_dump(data, f, sort_keys=False)
    return out


def evaluate_file(model_path: str, dataset_yaml: str, hardware_profile: str) -> dict:
    """Ultralytics validation plus a latency benchmark, returned as Arena's report."""
    from ultralytics import YOLO  # noqa: PLC0415  (lazy so the module loads without it)

    start = time.perf_counter()
    model = YOLO(model_path)
    with tempfile.TemporaryDirectory() as tmp:
        val = model.val(data=resolve_dataset_yaml(dataset_yaml, tmp), verbose=False)
    box = val.box
    per_class = {}
    for i, class_index in enumerate(box.ap_class_index):
        per_class[val.names[class_index]] = {
            "precision": float(box.p[i]),
            "recall": float(box.r[i]),
            "ap_50": float(box.ap50[i]),
        }
    precision, recall = float(box.mp), float(box.mr)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return build_metric_schema(
        map_50=float(box.map50),
        map_50_95=float(box.map),
        precision=precision,
        recall=recall,
        f1=f1,
        per_class=per_class,
        latency_ms=compute_latency_percentiles(_measure_inference_latencies_ms(model)),
        hardware_profile=hardware_profile,
        model_framework=_model_framework(model_path),
        eval_duration_s=time.perf_counter() - start,
    )
