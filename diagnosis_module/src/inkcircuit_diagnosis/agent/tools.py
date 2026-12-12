"""Schema-checked, fixed allowlist of deterministic circuit diagnosis tools."""
import hashlib
import json
import math
import time
from copy import deepcopy
from pathlib import Path

from ..engine import operations as ops
from ..engine.graph import CircuitGraph
from ..engine.schematic import render_pair
from ..engine.spice import NgspiceAdapter
from ..engine.validation import diagnose_circuit
from ..schema_validation import validate as validate_schema
from .context import PROJECT_DIR

CORRECTION_OPS = {name: getattr(ops, name) for name in (
    "add_component", "remove_component", "modify_type", "set_value", "connect_terminal",
    "disconnect_terminal", "merge_nets", "split_terminal", "assign_ground")}
TOOL_NAMES = {"get_diagnostics", "get_circuit_graph", "inspect_image_region", "inspect_component",
              "inspect_net", "propose_correction", "validate_candidate", "simulate_candidate", "render_candidate"}


class ToolCallRejected(ValueError): pass


class ToolRegistry:
    def __init__(self, circuit, context, artifacts_dir=None, simulator=None):
        self.original = deepcopy(circuit); self.context = context
        self.candidate = None; self.candidate_id = None
        self.artifacts_dir = Path(artifacts_dir or PROJECT_DIR / "artifacts" / "agent").resolve()
        self.simulator = simulator or NgspiceAdapter()
        self._simulation_cache = {}; self.timings = []
        self._dispatch = {
            "get_diagnostics": self._get_diagnostics, "get_circuit_graph": self._get_graph,
            "inspect_image_region": self._inspect_region, "inspect_component": self._inspect_component,
            "inspect_net": self._inspect_net, "propose_correction": self._propose,
            "validate_candidate": self._validate, "simulate_candidate": self._simulate,
            "render_candidate": self._render,
        }

    def invoke(self, call):
        errors = validate_schema(call, "tool-call.schema.json")
        if errors: raise ToolCallRejected("invalid tool call schema: " + "; ".join(e["message"] for e in errors))
        name, args = call["tool"], call["arguments"]
        if name not in TOOL_NAMES: raise ToolCallRejected("unknown tool: " + str(name))
        self._validate_arguments(name, args)
        start = time.perf_counter()
        try: result = self._dispatch[name](args)
        except (ops.CorrectionError, ValueError, KeyError, TypeError) as exc:
            result = {"ok": False, "error": str(exc)}
        elapsed = time.perf_counter() - start
        self.timings.append({"tool": name, "seconds": elapsed})
        return {"call_id": call["call_id"], "tool": name, "result": result, "execution_seconds": elapsed}

    @staticmethod
    def _validate_arguments(tool, args):
        fields = {
            "get_diagnostics": set(), "get_circuit_graph": set(),
            "inspect_image_region": {"region"}, "inspect_component": {"component_id"},
            "inspect_net": {"node_id"}, "propose_correction": {"proposal"},
            "validate_candidate": {"candidate_id"}, "simulate_candidate": {"candidate_id"},
            "render_candidate": {"candidate_id"},
        }[tool]
        if not isinstance(args, dict) or set(args) != fields:
            raise ToolCallRejected(f"invalid arguments for {tool}; required exact keys: {sorted(fields)}")
        for key in ("component_id", "node_id", "candidate_id"):
            if key in args and (not isinstance(args[key], str) or not args[key]):
                raise ToolCallRejected(f"{key} must be a non-empty string")
        if tool == "inspect_image_region":
            r = args["region"]
            if not isinstance(r, list) or len(r) != 4 or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in r) or r[2] <= r[0] or r[3] <= r[1]:
                raise ToolCallRejected("region must be [x1,y1,x2,y2] finite image coordinates")
        if tool == "propose_correction":
            errors = validate_schema(args["proposal"], "correction-proposal.schema.json")
            if errors: raise ToolCallRejected("invalid correction proposal schema: " + "; ".join(e["message"] for e in errors))

    def _get_diagnostics(self, _): return {"diagnostics": diagnose_circuit(self.original)}

    def _get_graph(self, _):
        graph = CircuitGraph(self.original)
        return {"nodes": list(graph.nodes.values()), "connected_groups": graph.connected_components(),
                "edges": [{"component_id": c.get("id"), "type": c.get("type"),
                           "terminals": [{"terminal_id": t.get("id"), "node_id": t.get("node_id")} for t in c.get("terminals", [])]}
                          for c in self.original.get("components", [])]}

    def _inspect_region(self, args):
        x1, y1, x2, y2 = args["region"]
        hits = []
        for observation in self.original.get("observations", []):
            box = observation.get("box_xyxy") if isinstance(observation, dict) else None
            if isinstance(box, list) and len(box) == 4 and max(x1, box[0]) < min(x2, box[2]) and max(y1, box[1]) < min(y2, box[3]):
                hits.append(observation)
        image = self.context.get("image")
        crop_path = None; crop_error = None
        if image:
            try:
                from PIL import Image
                with Image.open(image) as im:
                    bounds = (max(0, int(x1)), max(0, int(y1)), min(im.width, int(x2)), min(im.height, int(y2)))
                    if bounds[2] <= bounds[0] or bounds[3] <= bounds[1]: raise ValueError("requested region is outside the image")
                    self.artifacts_dir.mkdir(parents=True, exist_ok=True)
                    crop_file = self.artifacts_dir / ("inspection-%d-%d-%d-%d.png" % tuple(bounds))
                    im.crop(bounds).save(crop_file); crop_path = str(crop_file)
            except ImportError: crop_error = "Image crop unavailable: Pillow is not installed in the project environment."
            except (OSError, ValueError) as exc: crop_error = "Image crop failed: " + str(exc)
        return {"region": args["region"], "image_available": bool(image), "crop_artifact": crop_path,
                "matching_observations": hits, "diagnostic": crop_error or (None if crop_path else "No crop was produced; only existing image observations are returned.")}

    def _inspect_component(self, args):
        target = self._component(args["component_id"])
        return {"component": target, "diagnostics": [d for d in diagnose_circuit(self.original) if args["component_id"] in d.get("component_refs", [])],
                "evidence_refs": target.get("evidence_refs", [])}

    def _inspect_net(self, args):
        node_id = args["node_id"]
        node = next((n for n in self.original.get("nodes", []) if n.get("id") == node_id), None)
        if node is None: raise ToolCallRejected("unknown node: " + node_id)
        terminals = [{"component_id": c.get("id"), "terminal": t} for c in self.original.get("components", []) for t in c.get("terminals", []) if t.get("node_id") == node_id]
        return {"node": node, "terminals": terminals, "ground": node.get("ground", False)}

    def _propose(self, args):
        proposal = args["proposal"]
        known = set(self.context.get("known_evidence_refs", []))
        if not known: raise ToolCallRejected("no image/electrical evidence is available to ground a correction")
        candidate = deepcopy(self.original)
        for item in proposal["corrections"]:
            operation = item["operation"]
            if operation not in CORRECTION_OPS: raise ToolCallRejected("correction operation is not allowlisted")
            if not set(item["evidence_refs"]).issubset(known):
                raise ToolCallRejected("correction cites evidence not present in the session context")
            if item["confidence"] < 0.65: raise ToolCallRejected("correction confidence is too low; request user confirmation with more evidence")
            args_list = item["args"]
            if not isinstance(args_list, list) or not _valid_arity(operation, args_list):
                raise ToolCallRejected(f"invalid argument count for {operation}")
            if item.get("kwargs"): raise ToolCallRejected("keyword arguments are disabled for model-generated operations")
            try: candidate = CORRECTION_OPS[operation](candidate, *args_list)
            except (TypeError, ValueError, KeyError) as exc: raise ToolCallRejected(f"correction rejected: {exc}") from exc
        schema_errors = validate_schema(candidate, "circuit-input.schema.json")
        if schema_errors: raise ToolCallRejected("candidate fails circuit schema: " + "; ".join(e["message"] for e in schema_errors))
        before = _error_keys(diagnose_circuit(self.original)); after = _error_keys(diagnose_circuit(candidate))
        added = after - before
        if added: raise ToolCallRejected("candidate introduces electrical/structural errors: " + "; ".join(sorted(added)))
        self.candidate = candidate; self.candidate_id = "candidate-1"; self._simulation_cache.clear()
        return {"candidate_id": self.candidate_id, "explanation": proposal["explanation"],
                "needs_review": True, "proposed_corrections": proposal["corrections"],
                "diagnostics": diagnose_circuit(candidate), "original_preserved": True}

    def _validate(self, args):
        candidate = self._require_candidate(args["candidate_id"])
        diagnostics = diagnose_circuit(candidate)
        errors = [d for d in diagnostics if d["severity"] in {"error", "critical"}]
        return {"valid": not errors, "diagnostics": diagnostics, "simulation_ready": not errors}

    def _simulate(self, args):
        candidate = self._require_candidate(args["candidate_id"])
        errors = [d for d in diagnose_circuit(candidate) if d["severity"] in {"error", "critical"}]
        if errors: return {"status": "not_run", "measurements": [], "diagnostics": [d["message"] for d in errors]}
        key = hashlib.sha256(json.dumps(candidate, sort_keys=True).encode("utf-8")).hexdigest()
        if key not in self._simulation_cache: self._simulation_cache[key] = self.simulator.simulate(candidate)
        return deepcopy(self._simulation_cache[key])

    def _render(self, args):
        candidate = self._require_candidate(args["candidate_id"])
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        changed = sorted(c["id"] for c in candidate.get("components", []) if c not in self.original.get("components", []))
        old = {c.get("id"): c for c in self.original.get("components", [])}
        changed = sorted(set(changed) | {c.get("id") for c in candidate.get("components", []) if old.get(c.get("id")) != c})
        changed.extend(sorted(set(old) - {c.get("id") for c in candidate.get("components", [])}))
        old_nodes = {n.get("id"): n for n in self.original.get("nodes", [])}; new_nodes = {n.get("id"): n for n in candidate.get("nodes", [])}
        changed_nodes = sorted(k for k in set(old_nodes) | set(new_nodes) if old_nodes.get(k) != new_nodes.get(k))
        original_svg, corrected_svg = render_pair(self.original, candidate, changed, changed_nodes)
        original_path = self.artifacts_dir / "agent-original.svg"; corrected_path = self.artifacts_dir / "agent-corrected.svg"
        original_path.write_text(original_svg, encoding="utf-8"); corrected_path.write_text(corrected_svg, encoding="utf-8")
        return {"original_schematic_artifact": str(original_path), "schematic_artifact": str(corrected_path), "changed_components": changed, "changed_nodes": changed_nodes}

    def _component(self, component_id):
        component = next((c for c in self.original.get("components", []) if c.get("id") == component_id), None)
        if component is None: raise ToolCallRejected("unknown component: " + component_id)
        return component

    def _require_candidate(self, candidate_id):
        if self.candidate is None or candidate_id != self.candidate_id: raise ToolCallRejected("unknown candidate; propose a correction first")
        return self.candidate


def _valid_arity(operation, args):
    limits = {"add_component": (1, 1), "remove_component": (1, 1), "modify_type": (2, 4), "set_value": (2, 3),
              "connect_terminal": (3, 3), "disconnect_terminal": (2, 2), "merge_nets": (2, 2),
              "split_terminal": (3, 4), "assign_ground": (1, 1)}
    low, high = limits[operation]
    if not low <= len(args) <= high: return False
    if operation == "add_component": return isinstance(args[0], dict)
    if operation == "set_value": return isinstance(args[0], str) and isinstance(args[1], (int, float)) and not isinstance(args[1], bool) and math.isfinite(args[1]) and (len(args) < 3 or isinstance(args[2], str))
    if operation == "modify_type":
        return isinstance(args[0], str) and isinstance(args[1], str) and (len(args) < 3 or isinstance(args[2], (int, float)) and not isinstance(args[2], bool) and math.isfinite(args[2])) and (len(args) < 4 or isinstance(args[3], str))
    if operation in {"remove_component", "disconnect_terminal", "connect_terminal", "merge_nets", "split_terminal", "assign_ground"}:
        return all(isinstance(arg, str) and bool(arg) for arg in args)
    return False


def _error_keys(diagnostics):
    return {"%s:%s:%s" % (d["code"], ",".join(d.get("component_refs", [])), d["message"])
            for d in diagnostics if d["severity"] in {"error", "critical"}}
