"""Conservative evidence comparison, root-cause attribution, and correction routing."""
import re
import time
import uuid

from ..agent.tools import ToolRegistry
from ..schema_validation import validate as validate_schema
from .evidence import EvidenceCollector

CONFIDENCE_THRESHOLD = 0.75


class RootCauseVerifier:
    def __init__(self, collector=None): self.collector = collector or EvidenceCollector()

    def verify(self, circuit, visual_observations=(), simulation=None, correction_proposal=None, artifacts_dir=None):
        total_start = time.perf_counter()
        started = time.perf_counter(); bundle = self.collector.collect(circuit, visual_observations, simulation)
        collection_s = time.perf_counter() - started
        started = time.perf_counter(); findings, causes = self._compare(circuit, bundle, simulation or {})
        comparison_s = time.perf_counter() - started
        started = time.perf_counter(); classification = self._classify(causes)
        classification_s = time.perf_counter() - started
        started = time.perf_counter(); routing = _route(classification)
        correction_result = None
        if correction_proposal is not None:
            correction_result = self._route_correction(circuit, bundle, classification, correction_proposal, artifacts_dir)
            if correction_result.get("accepted"):
                routing["candidate_status"] = correction_result.get("candidate_status")
        routing_s = time.perf_counter() - started
        nested = correction_result.get("stage_latencies", {}) if correction_result else {}
        refs = sorted({ref for finding in findings for ref in finding.get("evidence_refs", [])})
        explanation = _explain(classification, findings)
        result = {"classification": classification,
            "confidence": _confidence(classification, findings, simulation or {}), "explanation": explanation,
            "evidence": bundle["items"], "findings": findings, "routing": routing,
            "approval_required": bool(correction_result and correction_result.get("accepted")),
            "latencies": {"evidence_collection_seconds": collection_s, "comparison_seconds": comparison_s,
                "classification_seconds": classification_s, "routing_seconds": routing_s,
                "correction_proposal_seconds": nested.get("proposal_seconds", 0.0),
                "candidate_validation_seconds": nested.get("validation_seconds", 0.0),
                "simulation_seconds": nested.get("simulation_seconds", 0.0),
                "render_seconds": nested.get("render_seconds", 0.0),
                "total_seconds": time.perf_counter() - total_start},
            "evidence_refs": refs, "correction_workflow": correction_result}
        errors = validate_schema(result, "root-cause-result.schema.json")
        if errors: raise ValueError("invalid root-cause result: " + "; ".join(e["message"] for e in errors))
        return result

    def _compare(self, circuit, bundle, simulation):
        findings = []; causes = set()
        recognized = {str(c.get("id")): c for c in circuit.get("components", [])}
        strong_visual = [v for v in bundle["visual_items"] if (v.get("confidence") or 0) >= CONFIDENCE_THRESHOLD]
        for visual in strong_visual:
            attrs = visual.get("data", {}); targets = visual.get("target_refs", [])
            component_id = next((str(ref) for ref in targets if str(ref) in recognized), None)
            if not component_id: continue
            component = recognized[component_id]
            visual_type = attrs.get("component_type", attrs.get("type")) if visual["kind"] in {"component", "value"} else None
            if visual_type and component.get("type") and visual_type != component.get("type"):
                causes.add("recognition")
                findings.append(_finding("VISUAL_RECOGNITION_TYPE_MISMATCH", f"Visual evidence identifies {component_id} as {visual_type}, while recognition recorded {component.get('type')}.", visual["evidence_refs"] + component.get("evidence_refs", []), [component_id], visual.get("confidence")))
            if "value" in attrs and component.get("value") is not None:
                visual_value = _canonical(attrs.get("value"), attrs.get("unit"), component.get("type"))
                recognized_value = _canonical(component.get("value"), component.get("unit"), component.get("type"))
                if visual_value is not None and recognized_value is not None and visual_value != recognized_value:
                    causes.add("recognition")
                    findings.append(_finding("VISUAL_RECOGNITION_VALUE_MISMATCH", f"Visual value evidence for {component_id} conflicts with the recognized value.", visual["evidence_refs"] + component.get("evidence_refs", []), [component_id], visual.get("confidence")))
            terminal_nodes = attrs.get("terminal_nodes", attrs.get("terminal_connections"))
            if isinstance(terminal_nodes, dict):
                for terminal in component.get("terminals", []):
                    key = "%s.%s" % (component_id, terminal.get("id"))
                    observed_node = terminal_nodes.get(key, terminal_nodes.get(str(terminal.get("id"))))
                    if observed_node is not None and observed_node != terminal.get("node_id"):
                        causes.add("recognition")
                        findings.append(_finding("VISUAL_RECOGNITION_CONNECTION_MISMATCH", f"Visual connection evidence for {key} conflicts with recognized node {terminal.get('node_id')}.", visual["evidence_refs"] + component.get("evidence_refs", []), [component_id], visual.get("confidence")))
        # OCR is considered only when its record explicitly names the reference
        # designator; it cannot be used to guess an unassociated nearby label.
        for observation in circuit.get("observations", []):
            if not isinstance(observation, dict): continue
            text = str(observation.get("text") or ""); ref = str(observation.get("evidence_ref") or "")
            for component_id, component in recognized.items():
                if component_id.lower() not in text.lower(): continue
                parsed = _read_value_for_component(text, component_id, component.get("type"))
                if parsed is None or component.get("value") is None: continue
                recognized_value = _canonical(component.get("value"), component.get("unit"), component.get("type"))
                if recognized_value is not None and parsed != recognized_value:
                    causes.add("recognition")
                    findings.append(_finding("OCR_RECOGNITION_VALUE_MISMATCH", f"OCR text explicitly associated with {component_id} conflicts with its recognized value.", [ref] + component.get("evidence_refs", []), [component_id], observation.get("confidence")))
        # A drawing error requires a cited design-intent constraint and an
        # observation of what is actually drawn. Agreement between recognition
        # and the observed drawing is required before attributing the mismatch.
        for constraint in circuit.get("constraints", []):
            if not isinstance(constraint, dict): continue
            component_id = constraint.get("component_id")
            expected = constraint.get("expected_value", constraint.get("value"))
            expected_unit = constraint.get("unit")
            ref = constraint.get("evidence_ref")
            if not component_id or expected is None or not ref: continue
            component = recognized.get(str(component_id))
            visual = next((v for v in strong_visual if str(component_id) in v.get("target_refs", []) and "value" in v.get("data", {})), None)
            if not component or not visual: continue
            expected_value = _canonical(expected, expected_unit or component.get("unit"), component.get("type"))
            drawn_value = _canonical(visual["data"].get("value"), visual["data"].get("unit"), component.get("type"))
            recognized_value = _canonical(component.get("value"), component.get("unit"), component.get("type"))
            if None not in (expected_value, drawn_value, recognized_value) and expected_value != drawn_value:
                causes.add("drawing")
                confidence = min(visual.get("confidence", 0.0), constraint.get("confidence", visual.get("confidence", 0.0)))
                if drawn_value == recognized_value:
                    message = f"The drawing evidence and recognized circuit agree on {component_id}, but both conflict with cited design intent."
                else:
                    message = f"The drawing value for {component_id} conflicts with cited design intent, and recognition also disagrees with the drawing."
                findings.append(_finding("DRAWING_CONFLICTS_WITH_DESIGN_INTENT", message, visual["evidence_refs"] + [str(ref)], [str(component_id)], confidence))
        # Cross-check the simulator's own voltage/current vectors against
        # Ohm's law for recognized two-terminal resistors. This identifies an
        # internally inconsistent result without using it to infer drawing intent.
        sim_values = {(m.get("kind"), str(m.get("reference"))): m.get("value") for m in simulation.get("measurements", []) if isinstance(m, dict)}
        sim_refs = {str(item.get("data", {}).get("reference")): item["evidence_id"] for item in bundle["items"]
                    if item.get("source") == "ngspice" and item.get("kind") in {"node_voltage", "branch_current"}}
        node_refs = {str(item.get("data", {}).get("reference")): item["evidence_id"] for item in bundle["items"]
                     if item.get("source") == "ngspice" and item.get("kind") == "node_voltage"}
        if simulation.get("status") == "succeeded":
            for cid, component in recognized.items():
                if component.get("type") != "resistor" or len(component.get("terminals", [])) != 2: continue
                resistance = _canonical(component.get("value"), component.get("unit"), "resistor")
                a, b = (t.get("node_id") for t in component["terminals"])
                va, vb = sim_values.get(("node_voltage", str(a))), sim_values.get(("node_voltage", str(b)))
                actual = sim_values.get(("branch_current", cid))
                if resistance is None or resistance <= 0 or va is None or vb is None or actual is None: continue
                expected = (va - vb) / resistance
                if abs(expected - actual) > max(1e-9, abs(expected) * 1e-3):
                    causes.add("simulation")
                    refs = [x for x in (component.get("evidence_refs", []) + [sim_refs.get(cid, ""), node_refs.get(str(a), ""), node_refs.get(str(b), "")]) if x]
                    findings.append(_finding("SIMULATOR_VOLTAGE_CURRENT_INCONSISTENCY", f"Ngspice's reported resistor current for {cid} does not agree with its node voltages and recognized resistance under Ohm's law.", refs, [cid], 0.98))
        blocking_errors = [d for d in bundle["diagnostics"] if d.get("severity") in {"error", "critical"}]
        if blocking_errors and simulation.get("status") not in {None, "not_run", "unsupported"}:
            diagnostic_refs = [item["evidence_id"] for item in bundle["items"] if item.get("source") == "electrical_validation" and item.get("data", {}).get("severity") in {"error", "critical"}]
            findings.append(_finding("CIRCUIT_VALIDATION_BLOCKS_SIMULATION", "Electrical validation reports blocking circuit issues; simulator outcome cannot isolate a simulator root cause.", diagnostic_refs, [] ,0.0))
        sim_finding = _simulator_failure_finding(simulation, bundle)
        if sim_finding:
            causes.add("simulation"); findings.append(sim_finding)
        if not findings:
            findings.append(_finding("INSUFFICIENT_ATTRIBUTION_EVIDENCE", "Available evidence does not establish whether the drawing, recognition, or simulation is the source.", [], []))
        return findings, causes

    @staticmethod
    def _classify(causes):
        if len(causes) > 1: return "MIXED_ERROR"
        if causes == {"drawing"}: return "DRAWING_ERROR"
        if causes == {"recognition"}: return "RECOGNITION_ERROR"
        if causes == {"simulation"}: return "SIMULATION_ERROR"
        return "UNCERTAIN"

    def _route_correction(self, circuit, bundle, classification, proposal, artifacts_dir):
        if classification not in {"RECOGNITION_ERROR", "MIXED_ERROR"}:
            return {"accepted": False, "message": "Corrections are routed only for evidence-supported recognition errors; drawing/simulation errors require their own review."}
        registry = ToolRegistry(circuit, {"known_evidence_refs": bundle["known_evidence_refs"]}, artifacts_dir=artifacts_dir)
        call = {"call_id": "verify-" + uuid.uuid4().hex[:8], "tool": "propose_correction", "arguments": {"proposal": proposal}}
        try: proposed = registry.invoke(call)
        except (ValueError, TypeError) as exc: return {"accepted": False, "message": str(exc)}
        candidate_id = proposed.get("result", {}).get("candidate_id")
        if not candidate_id: return {"accepted": False, "proposal_result": proposed["result"]}
        validation_call = registry.invoke({"call_id": "verify-validate", "tool": "validate_candidate", "arguments": {"candidate_id": candidate_id}})
        validation = validation_call["result"]
        simulation_call = registry.invoke({"call_id": "verify-simulate", "tool": "simulate_candidate", "arguments": {"candidate_id": candidate_id}}) if validation.get("simulation_ready") else None
        simulation = simulation_call["result"] if simulation_call else {"status": "not_run", "measurements": [], "diagnostics": []}
        render_call = registry.invoke({"call_id": "verify-render", "tool": "render_candidate", "arguments": {"candidate_id": candidate_id}})
        schematic = render_call["result"]
        stages = {"proposal_seconds": proposed.get("execution_seconds", 0.0), "validation_seconds": validation_call.get("execution_seconds", 0.0),
                  "simulation_seconds": simulation_call.get("execution_seconds", 0.0) if simulation_call else 0.0,
                  "render_seconds": render_call.get("execution_seconds", 0.0)}
        return {"accepted": True, "candidate_id": candidate_id, "proposal_result": proposed["result"],
                "validation": validation, "simulation": simulation, "schematic": schematic,
                "candidate_status": "requires_user_approval", "stage_latencies": stages}


def _finding(code, message, refs, components, confidence=0.9):
    return {"code": code, "message": message, "evidence_refs": sorted(set(str(x) for x in refs if x)), "component_refs": list(components), "confidence": confidence}


def _canonical(value, unit, component_type):
    if isinstance(value, bool) or not isinstance(value, (float, int)): return None
    kind_units = {
        "resistor": {"ohm": 1, "ohms": 1, "Ω": 1, "Ω": 1, "kΩ": 1e3, "kohm": 1e3, "MΩ": 1e6, "Mohm": 1e6},
        "voltage.dc": {"V": 1, "mV": 1e-3, "kV": 1e3}, "voltage_source": {"V": 1, "mV": 1e-3, "kV": 1e3},
        "current.dc": {"A": 1, "mA": 1e-3, "uA": 1e-6, "µA": 1e-6}, "current_source": {"A": 1, "mA": 1e-3, "uA": 1e-6, "µA": 1e-6},
        "capacitor": {"F": 1, "mF": 1e-3, "uF": 1e-6, "µF": 1e-6, "nF": 1e-9}, "inductor": {"H": 1, "mH": 1e-3, "uH": 1e-6, "µH": 1e-6}}
    if not unit: return float(value)
    unit = str(unit).replace("Ω", "Ω").replace("μ", "µ").strip()
    factor = kind_units.get(component_type, {}).get(unit)
    return float(value) * factor if factor is not None else None


def _read_value_for_component(text, component_id, component_type):
    match = re.search(re.escape(component_id) + r"\s*(?:=|:)?\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+))\s*([kKmMµμu]?\s*(?:Ω|Ω|ohms?|V|A|F|H))?", text, re.I)
    if not match: return None
    number = float(match.group(1)); suffix = (match.group(2) or "").replace(" ", "")
    if not suffix: return number
    # Normalize suffix with a table keyed by the detected component category.
    dimension_unit = {"resistor": "Ω", "voltage.dc": "V", "voltage_source": "V", "current.dc": "A", "current_source": "A", "capacitor": "F", "inductor": "H"}.get(component_type)
    if not dimension_unit: return None
    suffix = suffix.replace("ohm", "Ω").replace("Ohm", "Ω").replace("Ω", "Ω").replace("μ", "µ")
    prefix = suffix[:-len(dimension_unit)] if suffix.endswith(dimension_unit) else ""
    factors = {"": 1, "k": 1e3, "K": 1e3, "M": 1e6, "m": 1e-3, "u": 1e-6, "µ": 1e-6}
    factor = factors.get(prefix)
    return number * factor if factor is not None else None


def _simulator_failure_finding(simulation, bundle):
    if simulation.get("status") != "failed": return None
    messages = [str(x) for x in simulation.get("diagnostics", [])]
    explicit = any(any(term in msg.lower() for term in ("executable is unavailable", "could not be started", "timed out", "dll", "loader", "ngspice exited with code", "ngspice reported an analysis error")) for msg in messages)
    explicit = explicit or simulation.get("failure_source") == "engine"
    blocking = any(d.get("severity") in {"error", "critical"} for d in bundle["diagnostics"])
    if not explicit or blocking: return None
    refs = [item["evidence_id"] for item in bundle["items"] if item["source"] == "ngspice" and item["kind"] == "simulator_diagnostic"]
    return _finding("SIMULATOR_ENGINE_FAILURE", "Ngspice diagnostics identify an execution/engine failure while the input has no blocking circuit validation errors.", refs, [], 0.95)


def _route(classification):
    routes = {
        "DRAWING_ERROR": ("Review and correct the source drawing/specification; do not alter the recognized circuit automatically.", ["get_diagnostics", "get_circuit_graph", "inspect_component"], False),
        "RECOGNITION_ERROR": ("Review cited image/OCR mismatch and stage an evidence-backed candidate for approval.", ["inspect_component", "inspect_net", "propose_correction", "validate_candidate", "simulate_candidate", "render_candidate"], True),
        "SIMULATION_ERROR": ("Inspect the simulator/runtime diagnostics and rerun only after the engine fault is resolved.", ["get_diagnostics", "get_circuit_graph", "simulate_candidate"], False),
        "MIXED_ERROR": ("Review the drawing and recognition discrepancy separately; stage recognition edits for approval only.", ["get_diagnostics", "inspect_component", "propose_correction", "validate_candidate", "simulate_candidate", "render_candidate"], True),
        "UNCERTAIN": ("Collect higher-confidence image, OCR, topology, or design-intent evidence before attributing the cause.", ["get_diagnostics", "get_circuit_graph", "inspect_image_region", "inspect_component", "inspect_net"], False),
    }
    action, tools, allowed = routes[classification]
    return {"next_action": action, "available_tools": tools, "correction_allowed": allowed}


def _confidence(classification, findings, simulation):
    if classification == "UNCERTAIN": return 0.0
    supported = [float(f.get("confidence", 0.0)) for f in findings if f.get("evidence_refs") and f.get("confidence", 0.0) > 0]
    return min(supported, default=0.0)


def _explain(classification, findings):
    supported = [f["message"] for f in findings if f.get("evidence_refs")]
    if classification == "UNCERTAIN": return "The available evidence does not establish a root cause. No drawing or recognition correction is inferred."
    if not supported: return "The available structured evidence supports %s, but its source references are incomplete." % classification
    return "Classification %s is supported by: %s" % (classification, " ".join(supported))
