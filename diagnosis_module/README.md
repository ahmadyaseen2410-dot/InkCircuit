# InkCircuit Diagnosis Engine

Standalone Phase 1 scaffold for multimodal circuit diagnosis and correction. This project is isolated from all existing InkCircuit apps and does not load models, run a web server, or modify another project.

## Quick start

From this directory, validate the example circuit with the project environment:

```powershell
.\.venv\Scripts\python.exe -m inkcircuit_diagnosis validate examples\valid-circuit.json
```

The CLI is an independent schema/structure smoke check. It does not claim electrical correctness or simulate the example.

## Phase 1 contents

- Provider-neutral circuit and diagnosis JSON Schemas under `src/inkcircuit_diagnosis/schemas/`.
- Python protocol definitions for future VLM, tool, simulator, and renderer adapters.
- A versioned host communication contract and an explicit isolation strategy.
- A small standard-library CLI and illustrative input fixture.
- A staged development roadmap.

No model weights or third-party Python packages are installed. See `docs/architecture.md` and `docs/roadmap.md`.
