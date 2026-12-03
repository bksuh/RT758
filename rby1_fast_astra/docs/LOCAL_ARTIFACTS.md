# Git snapshot and local runtime artifacts

The Astra Git snapshot includes policy/evaluator code, tools, tests, CAD and robot
assets, experiment code snapshots, reports, and compact benchmark evidence.
The small `models/shape_cnn_20261128_epoch33.pt` test fixture is included.

Large inference checkpoints, ONNX exports, GPU-specific TensorRT engines, the
`.venv_ffs` environment link, raw observation/GT streams, videos and per-frame
debug images remain local. Committing does not remove these files. Model paths,
sizes and SHA256 hashes are recorded in `local_artifact_manifest.json`.

A fresh checkout therefore requires the inference artifacts and runtime
environment to be restored before running the simulation. Restore files to the
same relative paths from an artifact archive or this workspace's existing copy,
and check their hashes against the manifest. The setup and model inventory in
`UPSTREAM_README.md` describe the dependencies; TensorRT engines may need to be
rebuilt for a different GPU/runtime.

The current environment link points to `../rby1_stereo_precision/.venv_ffs`.
Recreate it only when that environment is available, or install an equivalent
environment at `.venv_ffs`. The relative `models` and `third_party` links inside
`validation/` refer to the Astra copies.

Committed benchmark evidence includes aggregate JSON, per-run `truth.json` and
`gt_audit.json`, GT analysis summaries, and regression-test logs. Re-running
`tools/analyze_gt.py` additionally requires the local `pose_gt.jsonl` and
`policy_events.jsonl` streams; already computed audits are included for review.
