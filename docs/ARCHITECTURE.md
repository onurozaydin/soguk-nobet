# Architecture and Data Flow

1. **Boundary:** FastAPI/Pydantic rejects extra fields, invalid ranges, unsafe IDs, duplicate keys,
   and oversized batches.
2. **Quality gate:** schema-level checks protect downstream feature generation.
3. **Feature pipeline:** telemetry is sorted by shipment and time; all rolling windows are causal and
   isolated inside a shipment.
4. **Model:** the persisted sklearn pipeline performs imputation and Extra Trees inference.
5. **Reliability layer:** missingness and flatline evidence can trigger abstention.
6. **Policy:** risk and evidence become `NORMAL`, `WATCH`, `ESCALATE`, or `SENSOR_CHECK` plus a human
   action.
7. **Monitoring hook:** Population Stability Index can compare training and live feature windows.

The model file is coupled to a manifest containing feature order, threshold, seed, and SHA-256. The
service refuses to load a modified artifact. Stateless batch scoring makes retries deterministic;
a production event sink should add request IDs and idempotency before side effects.

