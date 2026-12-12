"""End-to-end transactional correction, validation, preview, and simulation."""
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

from . import operations as ops
from .schematic import render_pair
from .spice import NgspiceAdapter
from .validation import diagnose_circuit
from ..schema_validation import validate as validate_schema

OPERATION_MAP = {name: getattr(ops, name) for name in (
    "add_component", "remove_component", "modify_type", "set_value", "connect_terminal",
    "disconnect_terminal", "merge_nets", "split_terminal", "assign_ground")}


def run_correction_workflow(original, corrections, simulator=None, output_dir=None):
    """Apply correction records transactionally and return schema-shaped results.

    Correction records have `operation`, optional positional `args`, and `kwargs`.
    Artifacts are saved only under the caller-provided output directory.
    """
    diagnosis_id = "diag-" + uuid.uuid4().hex[:12]
    original_diagnostics = diagnose_circuit(original)
    result = {"schema_version": "1.0", "diagnosis_id": diagnosis_id,
              "input_circuit_id": original.get("circuit_id", ""), "status": "blocked",
              "diagnostics": [], "proposed_patches": [], "validation": {"schema_valid": True,
              "electrical_constraints": [], "simulation_ready": False},
              "simulation": {"status": "not_run", "engine": "ngspice", "analysis": "op", "measurements": [], "diagnostics": []}}
    candidate = original
    try:
        for record in corrections:
            name = record.get("operation")
            if name not in OPERATION_MAP: raise ops.CorrectionError("unsupported correction operation: " + str(name))
            args, kwargs = record.get("args", []), record.get("kwargs", {})
            before = _before(candidate, name, args, kwargs)
            candidate = OPERATION_MAP[name](candidate, *args, **kwargs)
            after = _after(candidate, name, args, kwargs)
            result["proposed_patches"].append({"patch_id": "patch-%d" % (len(result["proposed_patches"])+1),
                "operation": _patch_name(name), "target": _target(name, args, kwargs), "before": before,
                "after": after, "rationale": record.get("rationale", "Requested candidate correction")})
        diagnostics = diagnose_circuit(candidate)
        result["diagnostics"] = diagnostics
        errors = [d for d in diagnostics if d["severity"] in ("error", "critical")]
        result["validation"]["schema_valid"] = not any(d.get("code") == "SCHEMA_VALIDATION_FAILED" for d in diagnostics)
        result["validation"]["electrical_constraints"] = [{"rule_id": d["code"], "passed": d["severity"] not in ("error", "critical"), "message": d["message"]} for d in diagnostics]
        if errors:
            result["simulation"]["status"] = "not_run"
            return _complete(result)
        result["candidate_circuit"] = candidate
        result["validation"]["simulation_ready"] = True
        if output_dir is not None:
            out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
            changed_components, changed_nodes = _changed(original, candidate)
            original_svg, corrected_svg = render_pair(original, candidate, changed_components, changed_nodes)
            (out / (diagnosis_id + "-original.svg")).write_text(original_svg, encoding="utf-8")
            (out / (diagnosis_id + "-corrected.svg")).write_text(corrected_svg, encoding="utf-8")
            result["original_schematic_artifact"] = diagnosis_id + "-original.svg"
            result["schematic_artifact"] = diagnosis_id + "-corrected.svg"
        result["simulation"] = (simulator or NgspiceAdapter()).simulate(candidate)
        result["status"] = "validated" if result["simulation"]["status"] == "succeeded" else "requires_review"
        return _complete(result)
    except (ops.CorrectionError, ValueError, KeyError, TypeError) as exc:
        result["diagnostics"] = original_diagnostics + [{"code": "CORRECTION_REJECTED", "severity": "error", "message": str(exc)}]
        result["validation"]["schema_valid"] = not any(d.get("code") == "SCHEMA_VALIDATION_FAILED" for d in original_diagnostics)
        result["validation"]["electrical_constraints"] = [{"rule_id": d["code"], "passed": False, "message": d["message"]} for d in result["diagnostics"] if d["severity"] in ("error", "critical")]
        result["simulation"]["diagnostics"] = ["Simulation not run because the correction transaction was rejected."]
        return _complete(result)


def _complete(result):
    result["created_at"] = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    errors = validate_schema(result, "diagnosis-output.schema.json")
    if errors: raise ValueError("workflow produced invalid diagnosis output: " + "; ".join(e["message"] for e in errors))
    return result


def _patch_name(name):
    return {"modify_type": "replace_component", "remove_component": "delete_component",
            "connect_terminal": "rewire_terminal", "disconnect_terminal": "rewire_terminal",
            "merge_nets": "rewire_terminal", "split_terminal": "rewire_terminal",
            "assign_ground": "rewire_terminal"}.get(name, name)


def _target(name, args, kwargs):
    return {"component_id": args[0]} if args and name not in {"merge_nets", "add_component"} else {"node_ids": list(args[:2])} if name == "merge_nets" else {"component_id": (args[0].get("id") if args else None)} if name == "add_component" else {}


def _before(circuit, name, args, kwargs):
    if name in {"set_value", "modify_type", "remove_component"}:
        c = next((x for x in circuit.get("components", []) if x.get("id") == args[0]), None)
        return dict(c) if c else None
    return None


def _after(circuit, name, args, kwargs):
    if name in {"set_value", "modify_type", "add_component"}:
        cid = args[0] if name == "add_component" else args[0]
        cid = cid.get("id") if isinstance(cid, dict) else cid
        return next((dict(x) for x in circuit.get("components", []) if x.get("id") == cid), None)
    return None


def _changed(original, candidate):
    old = {c["id"]: c for c in original.get("components", [])}; new = {c["id"]: c for c in candidate.get("components", [])}
    changed = sorted(k for k in set(old) | set(new) if old.get(k) != new.get(k))
    old_nodes = {n["id"]: n for n in original.get("nodes", [])}; new_nodes = {n["id"]: n for n in candidate.get("nodes", [])}
    nodes = set(k for k in set(old_nodes) | set(new_nodes) if old_nodes.get(k) != new_nodes.get(k))
    for cid in changed:
        for c in (old.get(cid), new.get(cid)):
            if c:
                nodes.update(t.get("node_id") for t in c.get("terminals", []) if t.get("node_id"))
    return changed, sorted(nodes)
