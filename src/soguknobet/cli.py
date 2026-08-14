from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

from soguknobet.config import load_settings
from soguknobet.data import generate_synthetic_shipments, validate_telemetry
from soguknobet.features import build_features
from soguknobet.model import save_bundle, train_and_evaluate
from soguknobet.service import TriageService

LOGGER = logging.getLogger("soguknobet")


def _configure_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def train(config: str, output: str, sample: str, report: str) -> None:
    settings = load_settings(config)
    frame, summary = generate_synthetic_shipments(settings)
    errors = validate_telemetry(frame)
    if errors:
        raise ValueError(f"Data quality gate failed: {errors}")
    sample_path = Path(sample)
    sample_path.parent.mkdir(parents=True, exist_ok=True)
    frame.head(600).to_csv(sample_path, index=False)
    LOGGER.info(
        "generated synthetic telemetry rows=%s shipments=%s",
        summary.rows,
        summary.shipments,
    )
    features = build_features(frame, settings)
    pipeline, metrics = train_and_evaluate(features, settings)
    metrics["data"] = {
        "rows": summary.rows,
        "shipments": summary.shipments,
        "incident_shipments": summary.incident_shipments,
        "incident_counts": summary.incident_counts,
    }
    save_bundle(pipeline, metrics, output)
    report_path = Path(report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    LOGGER.info(
        "model saved threshold=%.3f test_f1=%.3f",
        metrics["threshold"],
        metrics["model"]["f1"],
    )


def score(input_path: str, model_dir: str, config: str) -> None:
    frame = pd.read_csv(input_path)
    service = TriageService(model_dir=model_dir, config_path=config)
    records = [{str(key): value for key, value in row.items()} for row in frame.to_dict("records")]
    result = service.score(records)
    print(json.dumps(result, indent=2, default=str))


def main() -> None:
    _configure_logging()
    parser = argparse.ArgumentParser(description="SoğukNöbet cold-chain incident triage")
    subparsers = parser.add_subparsers(dest="command", required=True)
    train_parser = subparsers.add_parser("train")
    train_parser.add_argument("--config", default="configs/default.yml")
    train_parser.add_argument("--output", default="models")
    train_parser.add_argument("--sample", default="data/samples/telemetry_sample.csv")
    train_parser.add_argument("--report", default="reports/evaluation.json")
    score_parser = subparsers.add_parser("score")
    score_parser.add_argument("input")
    score_parser.add_argument("--model-dir", default="models")
    score_parser.add_argument("--config", default="configs/default.yml")
    args = parser.parse_args()
    if args.command == "train":
        train(args.config, args.output, args.sample, args.report)
    else:
        score(args.input, args.model_dir, args.config)


if __name__ == "__main__":
    main()
