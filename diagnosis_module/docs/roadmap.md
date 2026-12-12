# Development roadmap

## Phase 1 — contracts and isolation (current)

- Establish project-local environment and modules.
- Define provider-neutral circuit, tool-call, diagnostic, patch, validation, simulation, and output schemas.
- Define a future host communication contract and standalone testing CLI.
- Record architecture, trust boundaries, and isolation rules.

## Phase 2 — deterministic graph core

- Implement graph copy/patch operations with patch preconditions and rollback.
- Add electrical unit normalization and deterministic constraint checks.
- Add synthetic unit fixtures for duplicate boxes, ambiguous OCR, topology errors, and supported/unsupported analyses.
- Keep simulator output fields absent until a real simulator adapter runs.

## Phase 3 — perception adapter evaluation

- Review model license, hardware budget, and privacy constraints.
- Compare a small local VLM candidate on a deliberately small, reviewed circuit set; do not treat model confidence as correctness.
- Require image evidence references for component/value claims and mark uncertain associations for review.
- Add a provider adapter behind the existing protocol; do not change schemas to match model output.

## Phase 4 — bounded agent tools and simulation

- Add a typed allowlisted tool registry, call limits, timeouts, and trace capture.
- Implement candidate-only tool operations for evidence lookup, graph edits, constraint checks, Ngspice execution, and SVG rendering.
- Reject patches that fail structural or electrical validation; retain original and candidate graphs.

## Phase 5 — independent test interface

- Add a local-only UI or service on an independently selected port after checking availability.
- Show evidence, diagnostics, before/after graph, validation, actual simulation results, and user approval controls.
- Test end-to-end with synthetic circuits and a small manually reviewed image set.

## Phase 6 — optional host integration

- Implement the v1 contract in a separate adapter only after standalone behavior is reliable.
- Stage artifacts, use idempotency and version negotiation, and keep commit approval and host writes on the InkCircuit side.
- Integrate only with explicit project authorization; do not couple to existing apps by filesystem writes or shared process state.
