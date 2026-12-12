# Future InkCircuit host contract (v1)

This is a design contract only. No HTTP listener, port, or host integration is active in Phase 1.

## Request

The host stages files in an isolated artifact store and sends JSON conforming to `circuit-input.schema.json`:

```json
{
  "schema_version": "1.0",
  "circuit_id": "host-owned-id",
  "image_artifact": "artifact:opaque-image-id",
  "nodes": [],
  "components": [],
  "observations": [],
  "constraints": [],
  "metadata": {"host_contract": "v1"}
}
```

`image_artifact` is an opaque handle resolved by a future adapter. Never pass an arbitrary absolute path or allow this service to write into the host project.

## Response

Return an object conforming to `diagnosis-output.schema.json`, including:

- `diagnosis_id` and terminal status (`analyzed`, `proposed`, `validated`, `requires_review`, or `blocked`).
- Structured diagnostics with evidence references and confidence.
- Proposed graph patches with explicit `before`, `after`, rationale, and evidence.
- Validation outcomes and a simulation status. Measurements are present only when returned by a real simulator.
- Optional opaque artifact references for corrected schematics and logs.

## Proposed future operations

- `POST /v1/diagnoses`: accept a staged circuit input; return a diagnosis ID and initial response.
- `GET /v1/diagnoses/{diagnosis_id}`: fetch diagnostics, proposals, and artifact handles.
- `POST /v1/diagnoses/{diagnosis_id}/validate`: validate selected patch IDs against a candidate copy and, when supported, simulate it.
- `POST /v1/diagnoses/{diagnosis_id}/apply`: host-authorized commit request. The host owns the approval step and the actual write.

## Operational guarantees

- Version schemas independently from model providers.
- Require a request/trace ID and idempotency key for state-changing operations.
- Bound request size, runtime, tool count, and artifact lifetime.
- Return explicit unsupported/failed states instead of guessing.
- The service must not connect to or mutate a running InkCircuit application in the standalone phase.
