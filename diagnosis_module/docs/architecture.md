# Architecture overview

## Pipeline

1. **Input normalization:** accept a host-staged image artifact and optional recognized circuit graph. Keep source artifacts read only.
2. **Vision-language perception:** emit candidate components, terminal locations, OCR/value candidates, wire/junction observations, confidence, and image evidence references. The adapter is replaceable; its model identifier is metadata, not part of the schema.
3. **Agent/tool loop:** a bounded controller may call only allowlisted tools described by `tool-call.schema.json`. Calls and results are recorded in `agent_trace`. The model proposes; deterministic code validates.
4. **Structured diagnosis:** report issue codes, severities, affected component references, evidence references, confidence, and suggested patch IDs.
5. **Graph correction:** apply proposals to a deep copy of the input graph. Preserve the original graph and record before/after values for each patch.
6. **Electrical validation:** check terminal counts, node references, component units/ranges, source presence, graph connectivity, and supported analysis/model requirements. A failed or unsupported check blocks simulation.
7. **Simulation:** call an adapter and record actual engine, analysis, measurements, logs/artifact references, and result status. Never synthesize measurements when simulation did not run.
8. **Schematic/rendering:** render only a validated candidate and attach an artifact reference plus renderer diagnostics.
9. **Independent test surface:** Phase 1 provides a local CLI for contract validation. A separate UI/service may be added later without using existing InkCircuit ports.

## Trust boundaries

- VLM output is untrusted evidence and a proposal, not an authoritative circuit graph.
- Tool arguments and tool results are schema-checked; tools are registered explicitly, not selected through arbitrary Python evaluation.
- A correction is applied to a candidate copy. The future host integration must obtain user approval before replacing a host circuit.
- Simulation output is labeled by engine/status and is absent or explicitly `not_run` if no simulator result exists.
- Artifact handles are opaque identifiers. The engine does not accept arbitrary paths into another application's workspace.

## Phase 1 model/runtime choice

No VLM is installed or invoked in Phase 1. The initial evaluation candidate is **Qwen3-VL-4B-Instruct** behind `VisionLanguageAdapter`; use Hugging Face Transformers as the first inference adapter if local hardware and license review permit. This is a candidate for evaluation, not a benchmark claim. Keep tool selection and electrical validation in deterministic Python code rather than delegating safety checks to the VLM.

The initial agent loop should be a small project-owned, typed tool registry. Do not add a general orchestration framework until there is a tested need. Ngspice and a schematic renderer are future adapters; neither is bundled or invoked in Phase 1.
