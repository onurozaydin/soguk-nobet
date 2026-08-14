# Data Card — Synthetic Cold-Chain Telemetry

## Status and provenance

The dataset is generated locally by `soguknobet.data.generate_synthetic_shipments`. It is entirely
synthetic, contains no real company, shipment, location, customer, or patient information, and is
released with this MIT-licensed code. No external dataset is downloaded.

## Generation

The fixed seed is `20260814`. Each synthetic shipment has 240 one-minute readings. Product profiles
rotate deterministically across chilled food, frozen food, and a medicine demonstration profile.
Normal temperature is mean-reverting around a configured target with Gaussian process noise.
Humidity, door state, and battery level have separate simulated dynamics.

At most one scenario is assigned to a shipment:

- cooling failure: sustained positive thermal drift;
- door left open: door signal plus temperature/humidity rise;
- sensor drift: gradual measurement offset;
- sensor stuck: repeated identical temperature;
- dropout: intermittent missing temperature and humidity;
- none: no injected incident.

Labels apply only inside the injected incident interval. Missingness is intentional for dropout
scenarios and is not silently imputed before feature generation.

## Quality checks

The automated gate verifies required columns, non-empty data, unique shipment/timestamp keys,
non-null shipment IDs, valid timestamps, and 0–100 bounds for humidity and battery. Train,
validation, and test are split on shipment IDs so rolling windows and correlated rows do not leak.

## Intended and prohibited uses

Intended for software engineering, reproducibility, API, monitoring, and model-evaluation demos.
Not intended for product disposition, regulatory compliance, safety certification, scientific
claims, or estimating field performance.

## Limitations and bias

The generator encodes its authors' simplified assumptions. It lacks geography, equipment types,
maintenance histories, weather, packaging, thermal mass, calibration regimes, and label ambiguity.
Its balanced scenario diversity does not represent real incident prevalence. Any high metric is
therefore an internal simulation result, not evidence of production accuracy.

