# Threat Model

## Assets

Model artifact and threshold, configured product profiles, telemetry integrity, decision audit trail,
and API availability.

## Main threats and controls

- **Malicious payloads:** strict schema, bounded numeric values, forbidden extra fields, safe shipment
  ID pattern, duplicate rejection, and maximum 1,000 readings.
- **Artifact substitution:** SHA-256 verified before `joblib.load`; model directory must be writable
  only by the deployment pipeline. Hashing is integrity detection, not signature-based authenticity.
- **Resource exhaustion:** request-size bound and container healthcheck; production still needs gateway
  body limits, authentication, rate limits, timeouts, and concurrency controls.
- **Sensitive identifiers:** the demo accepts opaque shipment IDs only and logs aggregate counts. Do
  not embed customer, patient, driver, or location data in the identifier.
- **Privilege escalation:** container runs as UID 10001 with read-only filesystem, all Linux
  capabilities dropped, and `no-new-privileges` in Compose.
- **Model evasion or drift:** preserve raw inputs, monitor data quality and PSI, shadow-test changes,
  and keep human review for decisions.

## Out of scope

TLS termination, identity provider integration, a signed model registry, event storage, and
organization-specific audit retention must be provided by the deployment environment.

