"""Client that answers Edge validation requests with an Arena-schema report.

Environment:
  ARENA_EVAL_DATASET_YAML       (required) Ultralytics dataset yaml for this client's local validation data
  ARENA_EVAL_HARDWARE_PROFILE   (optional, default "cpu-baseline")
"""

from __future__ import annotations

import os
import tempfile
from typing import TYPE_CHECKING

import report

if TYPE_CHECKING:
    from scaleout import EdgeClient, ScaleoutModel


def startup(client: "EdgeClient"):
    client.set_validate_callback(validate)


def validate(scaleout_model: "ScaleoutModel") -> dict:
    dataset = os.environ.get("ARENA_EVAL_DATASET_YAML")
    if not dataset:
        raise RuntimeError("ARENA_EVAL_DATASET_YAML is not set")
    hardware = os.environ.get("ARENA_EVAL_HARDWARE_PROFILE", "cpu-baseline")

    if not scaleout_model.has_inference_model:
        raise RuntimeError("the model has no inference model to evaluate")
    fmt = scaleout_model.get_inference_model_format() or "pt"
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, f"model.{fmt}")
        with scaleout_model.get_inference_model_stream() as stream, open(path, "wb") as f:
            f.write(stream.read())
        return report.evaluate_file(path, dataset, hardware)
