# Verified Quality Report

Run date: 2026-08-14  
Environment: CPython 3.12.13, Linux  
Fixed seed: `20260814`

## Commands and outcomes

| Check | Command | Outcome |
|---|---|---|
| Reproducible training | `python -m soguknobet.cli train` | Passed; artifact and metrics regenerated |
| Lint | `ruff check .` | Passed |
| Format | `ruff format --check .` | Passed |
| Static typing | `mypy src` with strict mode | Passed; 9 source files |
| Automated tests | `pytest --cov=soguknobet --cov-fail-under=80` | 13 passed |
| Core coverage | coverage.py | 92.93% |
| Runtime lock | clean virtual environment install + `pip check` | Passed; no broken requirements |
| Runtime imports | FastAPI, NumPy, pandas, Pydantic, sklearn, Uvicorn, PyYAML | Passed |
| CLI inference | bundled 600-row sample | Passed; 3 shipments scored |
| API smoke test | `/health` and `/v1/triage` with bundled request | HTTP 200 / HTTP 200 |
| Artifact integrity | SHA-256 verification and tamper test | Passed |

## Evaluation snapshot

- Synthetic data: 43,200 rows, 180 shipments, 100 incident shipments.
- Group split: 126 train, 27 validation, 27 test shipments; groups disjoint.
- Threshold: 0.53, selected on validation only.
- Model: AP 0.9485, ROC-AUC 0.9756, F1 0.9112, precision 0.9558, recall 0.8706.
- Baseline: AP 0.4005, ROC-AUC 0.6569, F1 0.4777, precision 1.0000, recall 0.3138.
- Known weak slice: synthetic sensor-drift recall 0.2970.

Exact values and confusion matrices are in `reports/evaluation.json`. Docker could not be built in
this validation environment because a Docker daemon/CLI was not available; the Dockerfile and
Compose hardening are included and CI validates the Python application independently.

