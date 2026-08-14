# Model Card — SoğukNöbet Extra Trees Incident Detector

## Purpose

The model estimates the probability that a telemetry reading is inside an injected incident window.
It is one input to a separate policy that can abstain and request a sensor check. It is not a
product-safety classifier.

## Model and features

An `ExtraTreesClassifier` uses current values and causal rolling features: temperature/humidity,
battery, door state, temperature delta and target distance, rolling mean and standard deviation,
slope, recent door count, recent missingness, and flatline length. Numeric missing values are
median-imputed inside the saved sklearn pipeline with missingness indicators.

## Evaluation design

Shipments are disjoint across train, validation, and test. The classification threshold is selected
on validation only under a minimum-recall constraint and evaluated once on test. A static threshold,
missingness, and flatline rule is the baseline. The generated `models/metrics.json` contains exact
metrics and confusion matrices.

## Ethical and operational risks

False negatives can delay review; false positives can increase alarm fatigue. Correlated synthetic
patterns can inflate apparent performance. Different sensors or routes may shift feature
distributions. The API therefore returns evidence and a decision-support disclaimer; unreliable
telemetry produces `SENSOR_CHECK` instead of forced model certainty.

## Production requirements

Collect consented and legally controlled telemetry, define retention and access rules, obtain expert
labels, evaluate by route/equipment/product/time, calibrate probabilities, set cost-aware thresholds,
run in shadow mode, monitor latency/data quality/drift/outcomes, and maintain a human escalation path.

