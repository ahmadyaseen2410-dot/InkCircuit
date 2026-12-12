"""Local contract smoke-check CLI; no server port or model required."""
import argparse
import json
import sys
from pathlib import Path

from .engine.validation import diagnose_circuit
from .schema_validation import validate as validate_schema
from .engine.workflow import run_correction_workflow
from .engine.spice import NgspiceAdapter
from .agent.orchestrator import DiagnosisAgent
from .agent.vlm import Qwen3VL4BAdapter
from .verification.root_cause import RootCauseVerifier


def main(argv=None):
    parser = argparse.ArgumentParser(prog="inkcircuit-diagnosis")
    sub = parser.add_subparsers(dest="command", required=True)
    validate = sub.add_parser("validate", help="check circuit contract structure")
    validate.add_argument("input", type=Path, help="path to a circuit-input JSON document")
    output = sub.add_parser("validate-output", help="check a diagnosis-output JSON document")
    output.add_argument("input", type=Path)
    correct = sub.add_parser("correct", help="apply corrections, render SVG previews, and run Ngspice")
    correct.add_argument("input", type=Path, help="circuit-input JSON")
    correct.add_argument("corrections", type=Path, help="JSON array of correction records")
    correct.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    correct.add_argument("--result", type=Path, default=None, help="optional path for structured diagnosis JSON")
    correct.add_argument("--ngspice", type=Path, default=None, help="independent ngspice executable path")
    agent = sub.add_parser("agent", help="run evidence-first local multimodal diagnosis")
    agent.add_argument("input", type=Path, help="circuit-input JSON")
    agent.add_argument("--image", type=Path, default=None, help="project-local original circuit image")
    agent.add_argument("--crop", type=Path, action="append", default=[], help="project-local image crop (repeatable)")
    agent.add_argument("--model-dir", type=Path, default=None, help="project-local Qwen weights directory")
    agent.add_argument("--artifacts", type=Path, default=Path("artifacts/agent"))
    agent.add_argument("--result", type=Path, default=None)
    verify = sub.add_parser("verify", help="attribute error source from existing and supplied evidence; runs no VLM")
    verify.add_argument("input", type=Path, help="circuit-input JSON")
    verify.add_argument("--visual-observations", type=Path, default=None, help="provider-independent visual observation array JSON")
    verify.add_argument("--simulation", type=Path, default=None, help="existing simulation result JSON")
    verify.add_argument("--correction-proposal", type=Path, default=None, help="evidence-backed proposal JSON; candidate only")
    verify.add_argument("--artifacts", type=Path, default=Path("artifacts/verification"))
    args = parser.parse_args(argv)
    try:
        payload = json.loads(args.input.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(json.dumps({"valid": False, "errors": [str(exc)]}, indent=2))
        return 2
    if args.command == "verify":
        try:
            visual = json.loads(args.visual_observations.read_text(encoding="utf-8")) if args.visual_observations else []
            simulation = json.loads(args.simulation.read_text(encoding="utf-8")) if args.simulation else None
            proposal = json.loads(args.correction_proposal.read_text(encoding="utf-8")) if args.correction_proposal else None
            result = RootCauseVerifier().verify(payload, visual, simulation, proposal, args.artifacts)
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            print(json.dumps({"status": "failed", "error": str(exc)}, indent=2)); return 2
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    elif args.command == "agent":
        try:
            result = DiagnosisAgent(model=Qwen3VL4BAdapter(model_dir=args.model_dir), artifacts_dir=args.artifacts).run(
                payload, image_path=args.image, crop_paths=args.crop)
            if args.result:
                args.result.parent.mkdir(parents=True, exist_ok=True)
                args.result.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        except (OSError, ValueError) as exc:
            print(json.dumps({"status": "failed", "error": str(exc)}, indent=2)); return 2
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0 if result["status"] not in {"model_response_invalid"} else 1
    elif args.command == "correct":
        try:
            corrections = json.loads(args.corrections.read_text(encoding="utf-8"))
            if not isinstance(corrections, list): raise ValueError("corrections file must contain a JSON array")
            result = run_correction_workflow(payload, corrections, NgspiceAdapter(args.ngspice), args.artifacts)
            if args.result:
                args.result.parent.mkdir(parents=True, exist_ok=True)
                args.result.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            print(json.dumps({"valid": False, "error": str(exc)}, indent=2)); return 2
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0 if result["status"] == "validated" else 1
    elif args.command == "validate-output":
        errors = validate_schema(payload, "diagnosis-output.schema.json")
        result = {"valid": not errors, "errors": errors}
    else:
        diagnostics = diagnose_circuit(payload)
        errors = [d for d in diagnostics if d["severity"] in ("error", "critical")]
        result = {"valid": not errors, "schema_version": payload.get("schema_version") if isinstance(payload, dict) else None,
                  "component_count": len(payload.get("components", [])) if isinstance(payload, dict) else 0,
                  "diagnostics": diagnostics}
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
