Distributed evaluation client
=============================

A client that answers Edge validation requests by evaluating the model on its
own local validation data and returning a report in the structure used by
Scaleout Model Arena's central evaluation (``map_50``, ``map_50_95``,
``precision``, ``recall``, ``f1``, ``per_class``, ``latency_ms`` and a few
descriptive fields). Arena collects the per-client reports and shows them
side by side.

Environment
-----------

``ARENA_EVAL_DATASET_YAML``
    Required. Path to the Ultralytics dataset yaml for this client's local
    validation data.

``ARENA_EVAL_HARDWARE_PROFILE``
    Optional, default ``cpu-baseline``.

Running
-------

Start the client from the ``client`` directory (see
``client/scaleout.yaml``) and enroll it as for any other example client. The model
sent for validation must contain an inference model (ONNX or TorchScript).

Keep ``client/report.py`` in step with Arena's ``arena/evaluator`` modules: the
report structure must match exactly.

Timeouts
--------

Arena tells Edge how long the clients may take (15 minutes by default). Edge
cancels tasks that have not started when that time runs out and may abort
running ones that check for aborts (for example by logging metrics through the
client). This example does neither, so an evaluation that is running when the
time is up still finishes and reports. If you add abort checks to your own
evaluation, make sure it can finish within the timeout.
