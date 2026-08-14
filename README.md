# SoğukNöbet

**Explainable cold-chain incident triage and sensor-reliability AI**

[![CI](https://github.com/onurozaydin/soguk-nobet/actions/workflows/ci.yml/badge.svg)](https://github.com/onurozaydin/soguk-nobet/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

SoğukNöbet turns cold-chain telemetry into one of four auditable decisions: `NORMAL`, `WATCH`,
`ESCALATE`, or `SENSOR_CHECK`. It is designed for operations teams that need to distinguish a
possible process excursion from unreliable sensor data without treating a model score as a final
product-safety or regulatory decision.

> **Data disclosure:** every training and evaluation record in this repository is synthetic. The
> generator creates labelled scenarios for engineering validation; reported metrics do not prove
> performance on real shipments.

## Problem and target user

Cold-chain teams can receive many threshold alarms, but an out-of-range value, a disconnected
probe, a stuck sensor, and a door event do not require the same response. Raw alerts can create
alarm fatigue and hide the evidence behind a decision. SoğukNöbet targets cold-chain operations,
quality, and IoT platform teams that need a reproducible triage layer before qualified human review.

## Original value and concrete differences

The open-source scan included cold-chain IoT simulators, dashboard-first systems, and generic
Isolation Forest demonstrations. Representative examples are
[IoT-Data-Simulation](https://github.com/joembolinas/IoT-Data-Simulation),
[Cold-Chain-AI](https://github.com/Rajiv6165/Cold-Chain-AI), and
[Real_time_IFML_Anomaly_Detection](https://github.com/IdahoLabResearch/Real_time_IFML_Anomaly_Detection).
SoğukNöbet differs in at least four testable ways:

1. **Two failure domains, not one alert:** it separates `SENSOR_CHECK` from a possible cold-chain
   excursion using missingness and flatline evidence.
2. **Decision policy above the model:** risk probability, configured product profile, data quality,
   and abstention rules produce an operational state and action—not a raw anomaly flag.
3. **Leakage-resistant evaluation:** entire shipment IDs are disjoint across train, validation, and
   test; the decision threshold is selected on validation only and then frozen for test.
4. **Artifact and drift controls:** the API verifies the model SHA-256 before loading; a tested PSI
   utility is included for monitoring feature-distribution change.

This is not a compliance engine, medical-device component, or automated product-release system.

## Architecture

```mermaid
flowchart LR
    A[IoT telemetry batch] --> B[Pydantic schema + data-quality gate]
    B --> C[Shipment-safe rolling features]
    C --> D[Extra Trees probability model]
    C --> E[Sensor reliability rules]
    D --> F[Decision policy]
    E --> F
    F --> G[NORMAL / WATCH / ESCALATE / SENSOR_CHECK]
    H[Model manifest + SHA-256] --> D
    C --> I[PSI drift monitor]
```

The model learns from rolling thermal, humidity, door, battery, missingness, and flatline signals.
The policy layer can override a probability when the evidence says the sensor itself is unreliable.
This makes model behaviour inspectable and gives operations teams an explicit human-review action.

## Reproducible quick start

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m soguknobet.cli train
make quality
uvicorn soguknobet.api:app --host 0.0.0.0 --port 8000
```

Windows PowerShell activation: `.venv\Scripts\Activate.ps1`.

The fixed seed is `20260814`. Training generates the full synthetic dataset in memory, commits only
a 600-row sample, and writes the fitted model, integrity manifest, and verified evaluation report.
The generated binary model is intentionally excluded from Git; run the training command before the
API or Docker build. The downloadable release archive may include the locally verified artifact.

## Example API request

```bash
curl -X POST http://localhost:8000/v1/triage \
  -H "Content-Type: application/json" \
  --data @data/samples/request.json
```

Example response:

```json
{
  "synthetic_training_data": true,
  "shipments_scored": 1,
  "decisions": [
    {
      "shipment_id": "DEMO-001",
      "state": "ESCALATE",
      "risk_score": 0.923569,
      "evidence": ["repeated_door_open", "rapid_temperature_change"],
      "action": "Open an incident and request a qualified cold-chain review."
    }
  ],
  "disclaimer": "Decision support only; not a regulatory release or product-safety decision."
}
```

This response was reproduced from the bundled request and fitted artifact. Measured evaluation
results are stored in [`reports/evaluation.json`](reports/evaluation.json).

## Evaluation protocol

- **Baseline:** static configured temperature range plus missing-value and five-reading flatline rules.
- **Candidate:** Extra Trees on 15 current and causal rolling features.
- **Split:** deterministic 70% train / 15% validation / 15% test by shipment, never by row.
- **Threshold:** chosen only on validation to maximize F1 while requiring at least 0.80 recall.
- **Metrics:** average precision, ROC-AUC, F1, precision, recall, confusion matrix, and incident-type recall.
- **Error analysis:** recall is reported separately for cooling failure, open door, sensor drift,
  stuck sensor, and dropout when each type appears in the holdout.

### Verified results

The checked run generated **43,200 rows across 180 synthetic shipments** and used 126/27/27
shipments for train/validation/test (30,240/6,480/6,480 rows). Shipment groups were fully disjoint.
At the validation-selected threshold of `0.53`, the untouched synthetic test set produced:

| Metric | Extra Trees | Static baseline |
|---|---:|---:|
| Average precision | 0.9485 | 0.4005 |
| ROC-AUC | 0.9756 | 0.6569 |
| F1 | 0.9112 | 0.4777 |
| Precision | 0.9558 | 1.0000 |
| Recall | 0.8706 | 0.3138 |

The model improved F1 by **0.4335 absolute** over the baseline. Holdout recall by generated
incident was 0.9381 cooling failure, 0.9659 door-left-open, 0.9600 dropout, 0.9458 stuck sensor,
and only **0.2970 sensor drift**. That weak drift slice is a material limitation, not hidden by the
aggregate score. Confusion matrix and exact unrounded values are in the evaluation report.

All **13 tests passed** with **91.92% core-module coverage**; Ruff and strict MyPy also passed.

## Repository layout

```text
src/soguknobet/
  api.py          # validated HTTP boundary
  config.py       # typed configuration and product profiles
  data.py         # deterministic synthetic scenario generator and quality gate
  features.py     # causal, shipment-isolated rolling features
  model.py        # group split, baseline, training, evaluation, artifact integrity
  policy.py       # abstention/triage states, evidence, PSI drift statistic
  service.py      # application orchestration
  cli.py          # reproducible train and score commands
configs/          # versioned thresholds and seed
models/           # fitted model, manifest, measured metrics
reports/          # reproducible evaluation output
tests/            # data, leakage, model, policy, API, and integrity tests
docs/             # data card, model card, architecture, and threat model
```

## Engineering and quality controls

- Type hints, strict MyPy, Ruff lint/format, pytest coverage gate, and Python 3.11/3.12 CI.
- Fully pinned runtime and development dependencies; deterministic generator and model seeds.
- Input bounds, forbidden extra fields, 1,000-reading request limit, safe identifier pattern, and
  duplicate timestamp rejection.
- Non-root, read-only Docker runtime with dropped Linux capabilities.
- SHA-256 model integrity verification before deserialization.
- No secrets, personal data, external data, network calls, or user-provided model artifacts.

## Limitations

- Synthetic scenarios are simpler than real refrigeration systems, route changes, probe placement,
  calibration drift, seasonal effects, and product-specific thermal inertia.
- Event labels are generated rather than independently adjudicated by cold-chain experts.
- The policy profiles are examples, not legal or product-specific storage instructions.
- PSI detects distribution change but does not diagnose its cause.
- Before production use, teams need legally sourced real telemetry, expert labels, temporal and route
  holdouts, probability calibration, monitoring ownership, incident playbooks, and shadow deployment.

See [Data Card](docs/DATA_CARD.md), [Model Card](docs/MODEL_CARD.md),
[Architecture](docs/ARCHITECTURE.md), and [Threat Model](docs/THREAT_MODEL.md).

## Responsible use

SoğukNöbet supports prioritization; it must not autonomously declare a product safe, discard a
shipment, or replace qualified quality and regulatory personnel. Configure profiles using the
applicable product specification and local rules. Preserve raw telemetry and human decisions for
audit, and evaluate performance across sensor types, routes, products, and operating environments.

## License

Code is released under the [MIT License](LICENSE). The bundled telemetry is generated by this
repository and is synthetic; it contains no personal data.
