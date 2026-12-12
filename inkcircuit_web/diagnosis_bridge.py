"""JSON stdio bridge to InkCircuit_Diagnosis; invoked with its separate Python runtime."""
import json
import math
import sys
import time
from collections import defaultdict
from copy import deepcopy

from inkcircuit_diagnosis.adapters.inkcircuit_command import adapt_command_outputs
from inkcircuit_diagnosis.agent.tools import ToolRegistry
from inkcircuit_diagnosis.engine.spice import generate_netlist
from inkcircuit_diagnosis.engine.validation import diagnose_circuit
from inkcircuit_diagnosis.engine.schematic import render_svg
from inkcircuit_diagnosis.engine import operations as circuit_ops
from inkcircuit_diagnosis.verification.root_cause import RootCauseVerifier


def make_payload(data):
    return adapt_command_outputs(data.get("recognition"), data.get("circuit_graph"),
        data.get("review"), data.get("existing_simulation"), data.get("job"),
        circuit_id=data.get("job", {}).get("id"))


def command_graph_diagnostics(circuit, review=None):
    """Use the supplied logical graph/contact records; performs no image analysis."""
    contacts = defaultdict(list)
    for component in circuit.get("components", []):
        for terminal in component.get("terminals", []):
            node_id = terminal.get("node_id")
            if node_id is not None:
                contacts[str(node_id)].append({"component_id": component.get("id"),
                    "terminal_id": terminal.get("id"), "position": terminal.get("position")})
    issue_text = (review or {}).get("issues", []) if isinstance(review, dict) else []
    diagnostics = []
    for node_id, items in sorted(contacts.items()):
        if len(items) != 1:
            continue
        source_issue = next((str(issue) for issue in issue_text
            if str(issue).lower().startswith(str(node_id).lower() + ":") and "component contact" in str(issue).lower()), None)
        item = items[0]
        diagnostics.append({"code": "OPEN_WIRE_NODE", "severity": "error",
            "message": f"{node_id} has one recognized component-terminal contact; this may indicate an open wire.",
            "component_refs": [item["component_id"]], "node_ref": node_id,
            "terminal_refs": [item], "source_issue": source_issue})
    return diagnostics, contacts


def _diagnostic_key(item):
    return (item.get("code"), tuple(sorted(map(str, item.get("component_refs") or []))),
        str(item.get("node_ref") or ""), tuple(sorted(str(t.get("terminal_id")) for t in item.get("terminal_refs", []))))


def _preview_operation(circuit, operation, args, review=None, changed_components=(), changed_nodes=(), explanation=""):
    """Apply one allowlisted graph operation to a copy and render its preview."""
    _operation_started = time.perf_counter()
    candidate = getattr(circuit_ops, operation)(circuit, *args)
    before, _ = command_graph_diagnostics(circuit, review)
    after, _ = command_graph_diagnostics(candidate, review)
    before.extend(diagnose_circuit(circuit)); after.extend(diagnose_circuit(candidate))
    baseline = {_diagnostic_key(d) for d in before if d.get("severity") in {"error", "critical"}}
    introduced = [d for d in after if d.get("severity") in {"error", "critical"} and _diagnostic_key(d) not in baseline]
    _constraint_seconds = time.perf_counter() - _operation_started
    _render_started = time.perf_counter()
    preview_svg = render_svg(candidate, {"components": list(changed_components), "nodes": list(changed_nodes)},
        "Proposed repair preview")
    _render_seconds = time.perf_counter() - _render_started
    return {"eligible": not introduced, "constraint_errors": [d.get("message", d.get("code", "Electrical constraint")) for d in introduced],
        "preview_svg": preview_svg, "candidate_constraint_seconds": _constraint_seconds,
        "candidate_preview_render_seconds": _render_seconds,
        "candidate_graph_summary": {"components": [{"id": c.get("id"), "type": c.get("type"), "value": c.get("value"),
                "terminals": [{"id": t.get("id"), "node": t.get("node_id")} for t in c.get("terminals", [])]}
                for c in candidate.get("components", [])],
            "ground": next((n.get("id") for n in candidate.get("nodes", []) if n.get("ground") is True), None)},
        "explanation": explanation}


def suggestions(diagnostics, source_errors, circuit, contacts, review=None):
    result = []
    nodes = circuit.get("nodes", [])
    all_nodes = []
    for node in nodes:
        node_id = node.get("id")
        all_nodes.append({"id": node_id, "ground": node.get("ground", False),
            "contacts": contacts.get(str(node_id), [])})
    for item in diagnostics:
        refs = item.get("component_refs") or []
        code = item.get("code")
        if code in {"MISSING_OR_INVALID_VALUE", "NONPOSITIVE_PASSIVE_VALUE"}:
            for cid in refs:
                comp = next((c for c in circuit.get("components", []) if str(c.get("id")) == str(cid)), {})
                result.append({"kind": "set_value", "component_id": cid,
                    "text": item["message"] + " Enter its verified value and unit. No value was inferred.",
                    "requires_user_value": True, "required_unit": comp.get("unit"),
                    "preview_requires_user_value": True, "candidate_nodes": []})
        elif code == "MISSING_GROUND_REFERENCE":
            options = []
            for node in all_nodes:
                preview = _preview_operation(circuit, "assign_ground", [str(node["id"])],
                    review=review, changed_nodes=[str(node["id"])], explanation="Reference nodes are electrically interchangeable as a voltage datum; select the intended reference from the drawing.")
                if preview["eligible"]:
                    points = [contact.get("position") for contact in node["contacts"]
                        if isinstance(contact.get("position"), list) and len(contact["position"]) == 2]
                    target_position = ([sum(float(p[i]) for p in points) / len(points) for i in (0, 1)]
                        if points else None)
                    options.append({"node_id": str(node["id"]), "rank": len(options) + 1,
                        "target_position": target_position,
                        "evidence": "No explicit ground symbol/reference was supplied; this is a manual choice.", **preview})
            result.append({"kind": "assign_ground", "text": "Choose the intended reference node. Ground selection alone does not resolve other circuit errors.",
                "requires_user_value": True, "available_nodes": all_nodes, "candidate_nodes": options})
        elif code == "POSSIBLE_DUPLICATE_DETECTION":
            options = []
            for duplicate in refs:
                try:
                    preview = _preview_operation(circuit, "remove_component", [str(duplicate)],
                        review=review, changed_components=[str(duplicate)], explanation="This is one member of the reported duplicate pair; inspect the highlighted detection before choosing removal.")
                except (ValueError, KeyError):
                    continue
                if preview["eligible"]:
                    options.append({"component_id": str(duplicate), "rank": len(options) + 1,
                        "evidence": "Removal is suggested only because this ID is in the engine's suspected-duplicate pair.", **preview})
            result.append({"kind": "remove_component", "text": item["message"] + " Compare the alternative previews; removal always requires confirmation.",
                "candidate_components": options, "requires_confirmation": True})
        elif code in {"OPEN_WIRE_NODE", "DISCONNECTED_TERMINAL", "UNKNOWN_NODE_REFERENCE"}:
            affected = item.get("terminal_refs", [])
            if code == "DISCONNECTED_TERMINAL":
                cid = (refs or [None])[0]
                component = next((c for c in circuit.get("components", []) if c.get("id") == cid), None)
                affected = [{"component_id": cid, "terminal_id": t.get("id"),
                    "node_id": t.get("node_id"), "position": t.get("position")}
                    for t in (component or {}).get("terminals", []) if t.get("node_id") is None]
            connection_options = []
            for terminal_ref in affected:
                cid, tid = str(terminal_ref.get("component_id", (refs or [""])[0])), str(terminal_ref.get("terminal_id", ""))
                source_component = next((c for c in circuit.get("components", []) if str(c.get("id")) == cid), None)
                source_terminal = next((t for t in (source_component or {}).get("terminals", []) if str(t.get("id")) == tid), None)
                position = terminal_ref.get("position") or (source_terminal or {}).get("position")
                current_node = terminal_ref.get("node_id") or (source_terminal or {}).get("node_id") or item.get("node_ref")
                ranked = []
                for node in all_nodes:
                    node_id = str(node["id"])
                    if node_id == str(current_node):
                        continue
                    node_contacts = node["contacts"]
                    self_loop = any(str(x.get("component_id")) == cid for x in node_contacts)
                    points = [x.get("position") for x in node_contacts if isinstance(x.get("position"), list) and len(x["position"]) == 2]
                    distances = [math.hypot(float(position[0]) - float(p[0]), float(position[1]) - float(p[1]))
                        for p in points] if isinstance(position, list) and len(position) == 2 else []
                    distance = min(distances) if distances else None
                    ranked.append({"node_id": node_id, "distance_px": round(distance, 1) if distance is not None else None,
                        "target_position": points[distances.index(distance)] if distance is not None else None,
                        "contact_count": len(node_contacts), "self_loop": self_loop})
                ranked.sort(key=lambda x: (x["self_loop"], x["distance_px"] is None,
                    x["distance_px"] if x["distance_px"] is not None else float("inf"), -x["contact_count"]))
                for rank, option in enumerate(ranked, 1):
                    if option["self_loop"]:
                        option["eligible"] = False
                        option["explanation"] = "Excluded: this node already contains another terminal of the same component and would short that component."
                    elif option["distance_px"] is not None:
                        option["explanation"] = (f"Closest supplied terminal coordinate is "
                            f"{option['distance_px']} px away on a node with {option['contact_count']} contacts. "
                            "This is a weak proximity cue only; the exported data contains no routed wire path proving the connection.")
                    else:
                        option["explanation"] = "No terminal coordinate is available for geometric ranking; choose only after checking the drawing."
                    if not option["self_loop"] and source_terminal is not None:
                        preview = _preview_operation(circuit, "connect_terminal", [cid, tid, option["node_id"]],
                            review=review, changed_components=[cid], changed_nodes=[str(current_node), option["node_id"]],
                            explanation=option["explanation"])
                        option.update({k: preview[k] for k in ("eligible", "constraint_errors", "preview_svg", "candidate_graph_summary",
                            "candidate_constraint_seconds", "candidate_preview_render_seconds")})
                    else:
                        option.update({"eligible": False, "constraint_errors": ["Affected terminal is not present in the source graph."],
                            "preview_svg": None, "candidate_graph_summary": None})
                    option["candidate_operation"] = {"operation": "connect_terminal", "args": [cid, tid, option["node_id"]]}
                    if option["constraint_errors"]:
                        option["explanation"] += " Candidate is held back by graph constraints: " + "; ".join(option["constraint_errors"])
                    option["rank_score"] = (0 if option["eligible"] else 1000) + (option["distance_px"] if option["distance_px"] is not None else 1000000) - min(option["contact_count"], 8)
                ranked.sort(key=lambda x: (not x["eligible"], x["rank_score"], x["node_id"]))
                for rank, option in enumerate(ranked, 1):
                    option["rank"] = rank
                connection_options.append({"component_id": cid, "terminal_id": tid,
                    "current_node": current_node, "position": position,
                    "candidate_nodes": [x for x in ranked if x["eligible"]][:6]})
            candidate_nodes = connection_options[0]["candidate_nodes"] if connection_options else []
            result.append({"kind": "connect_terminal", "text": item["message"] +
                " Candidate nodes are ranked from existing terminal coordinates and graph constraints. Proximity is not proof; inspect the highlighted drawing and confirm the intended node.",
                "affected_terminals": affected, "connection_options": connection_options,
                "available_nodes": [n for n in all_nodes if n["id"] != item.get("node_ref")],
                "candidate_nodes": candidate_nodes, "geometry_available": bool(candidate_nodes and candidate_nodes[0].get("distance_px") is not None),
                "wire_geometry_available": False, "requires_confirmation": True})
        elif code == "DISCONNECTED_CIRCUIT_GROUPS":
            result.append({"kind": "manual_topology_review", "text": item["message"] +
                " Review the drawing and choose an existing node only if the connection is verified; no automatic reconnection is available.",
                "requires_user_value": False, "available_nodes": all_nodes})
        elif code == "UNSUPPORTED_COMPONENT_TYPE":
            result.append({"kind": "manual_component_review", "text": item["message"] + " This component is not automatically replaced.",
                "requires_user_value": False})
    if source_errors and not result:
        result.append({"kind": "review_simulator_diagnostics", "text": "Review the reported validation/Ngspice message and confirm circuit data before retrying.",
            "requires_user_value": False})
    return result


def diagnose(data):
    started = time.perf_counter()
    t = time.perf_counter()
    adapted = make_payload(data)
    adapter_s = time.perf_counter() - t
    circuit = adapted["circuit"]
    t = time.perf_counter(); diagnostics = diagnose_circuit(circuit); validation_s = time.perf_counter() - t
    graph_diagnostics, contacts = command_graph_diagnostics(circuit, data.get("review"))
    diagnostics.extend(graph_diagnostics)
    source_errors = data.get("failure", {}).get("diagnostics", [])
    simulation = {"status": "failed" if data.get("failure", {}).get("engine_failed") else "not_run",
        "engine": "InkCircuit_Command pipeline", "analysis": "op", "measurements": [],
        "diagnostics": source_errors}
    if simulation["status"] == "failed": simulation["failure_source"] = "engine"
    t = time.perf_counter()
    try:
        root_cause = RootCauseVerifier().verify(circuit, visual_observations=(), simulation=simulation)
    except Exception as exc:
        root_cause = {"classification": "UNCERTAIN", "confidence": 0.0,
            "explanation": "Root cause verification was unavailable; no source was inferred.",
            "evidence": [], "findings": [], "error": str(exc), "latencies": {}}
    verification_s = time.perf_counter() - t
    t = time.perf_counter()
    repair_suggestions = suggestions(diagnostics, source_errors, circuit, contacts, data.get("review"))
    repair_seconds = time.perf_counter() - t
    return {"status": "ready", "classification": root_cause.get("classification", "UNCERTAIN"),
        "explanation": root_cause.get("explanation", "UNCERTAIN"), "root_cause": root_cause,
        "diagnostics": diagnostics, "failure_messages": source_errors,
        "components": [{"id": c.get("id"), "type": c.get("type"), "value": c.get("value"),
            "unit": c.get("unit"), "bbox_xyxy": c.get("attributes", {}).get("bbox_xyxy"),
            "terminals": c.get("terminals", [])} for c in circuit.get("components", [])],
        "nodes": circuit.get("nodes", []),
        "image_dimensions": circuit.get("metadata", {}).get("image_dimensions"),
        "affected_components": sorted({x for d in diagnostics for x in d.get("component_refs", [])}
            | {x for f in root_cause.get("findings", []) for x in f.get("component_refs", [])}),
        "suggestions": repair_suggestions,
        "adapter_diagnostics": adapted["adapter_diagnostics"],
        "timings": {"adapter_seconds": adapter_s, "electrical_validation_seconds": validation_s,
            "root_cause_seconds": verification_s, "repair_candidate_generation_and_preview_seconds": repair_seconds,
            "total_seconds": time.perf_counter() - started}}


def orientation_blockers(circuit):
    expected = {"voltage.dc": ("positive", "negative"), "voltage_source": ("positive", "negative"),
        "current.dc": ("from", "to"), "current_source": ("from", "to"), "diode": ("anode", "cathode")}
    blockers = []
    for c in circuit.get("components", []):
        roles = expected.get(c.get("type"))
        if roles and tuple(t.get("role") for t in c.get("terminals", [])) != roles:
            blockers.append(c.get("id", "Component") + " source/diode terminal roles are missing or unverified.")
    return blockers


def corrected_results(circuit, simulation):
    nodes = {m["reference"]: m["value"] for m in simulation.get("measurements", [])
        if m.get("kind") == "node_voltage"}
    currents = {m["reference"]: m["value"] for m in simulation.get("measurements", [])
        if m.get("kind") == "branch_current"}
    powers = {m["reference"]: m["value"] for m in simulation.get("measurements", [])
        if m.get("kind") == "component_power"}
    components = []
    for c in circuit.get("components", []):
        terms = c.get("terminals", [])
        voltage = None
        if len(terms) == 2 and all(t.get("node_id") in nodes for t in terms):
            voltage = nodes[terms[0]["node_id"]] - nodes[terms[1]["node_id"]]
        record = {"id": c["id"], "type": c["attributes"].get("source_type", c["type"]),
            "value": c.get("value"), "unit": c.get("unit"), "connections": [
                {"id": t.get("id"), "role": t.get("role"), "node": t.get("node_id")} for t in terms]}
        if voltage is not None: record["voltage"] = voltage
        if c["id"] in currents: record["current"] = currents[c["id"]]
        if c["id"] in powers: record["power"] = powers[c["id"]]
        if "power" not in record and voltage is not None and c["id"] in currents:
            record["power"] = voltage * currents[c["id"]]
        components.append(record)
    ground = next((n["id"] for n in circuit.get("nodes", []) if n.get("ground") is True), None)
    return {"analysis": "op", "reference_node": ground, "nodes": nodes, "components": components,
        "measurements": simulation.get("measurements", [])}


def candidate(data):
    started = time.perf_counter()
    adapted = make_payload(data); circuit = adapted["circuit"]
    request = data.get("correction", {})
    component_id = str(request.get("component_id", ""))
    kind = request.get("kind", "set_value")
    corrections = []
    value, unit = request.get("value"), request.get("unit")
    user_ref = "user:explicit-correction"
    if kind == "set_value":
        if value in (None, ""):
            return {"ok": False, "error": "Enter a finite verified component value."}
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            return {"ok": False, "error": "Enter a finite verified component value."}
        if not isinstance(unit, str) or not unit.strip():
            return {"ok": False, "error": "Select or enter an explicit unit; no unit is inferred."}
        corrections.append({"operation": "set_value", "args": [component_id, value, unit.strip()],
            "rationale": "Value explicitly supplied by the user in the inline correction form.",
            "evidence_refs": [user_ref], "confidence": 1.0})
    elif kind == "assign_ground":
        ground_node = request.get("ground_node") or request.get("node_id")
        if str(ground_node) not in {str(n.get("id")) for n in circuit.get("nodes", [])}:
            return {"ok": False, "error": "Choose a reference node present in the recognized graph."}
        corrections.append({"operation": "assign_ground", "args": [str(ground_node)],
            "rationale": "Reference node explicitly selected by the user.",
            "evidence_refs": [user_ref], "confidence": 1.0})
    elif kind == "connect_terminal":
        terminal_id, node_id = str(request.get("terminal_id", "")), str(request.get("node_id", ""))
        known_nodes = {str(n.get("id")) for n in circuit.get("nodes", [])}
        target = next((c for c in circuit.get("components", []) if c.get("id") == component_id), None)
        terminal = next((t for t in (target or {}).get("terminals", []) if t.get("id") == terminal_id), None)
        if terminal is None: return {"ok": False, "error": "Choose an existing component terminal."}
        if node_id not in known_nodes: return {"ok": False, "error": "Choose an existing graph node; new nodes are not created."}
        if node_id == str(terminal.get("node_id")): return {"ok": False, "error": "Terminal already uses that node."}
        if any(t is not terminal and str(t.get("node_id")) == node_id for t in (target or {}).get("terminals", [])):
            return {"ok": False, "error": "That node already contains another terminal of this component; the reassignment would short the component."}
        corrections.append({"operation": "connect_terminal", "args": [component_id, terminal_id, node_id],
            "rationale": "Terminal reassignment explicitly selected and confirmed by the user.",
            "evidence_refs": [user_ref], "confidence": 1.0})
    elif kind == "remove_component":
        if request.get("confirmed_duplicate") is not True:
            return {"ok": False, "error": "Confirm removal of the suspected duplicate before applying."}
        base_diagnostics = diagnose_circuit(circuit)
        duplicate_ids = {cid for item in base_diagnostics if item.get("code") == "POSSIBLE_DUPLICATE_DETECTION"
            for cid in item.get("component_refs", [])}
        if component_id not in duplicate_ids:
            return {"ok": False, "error": "Component is not in a supported suspected-duplicate pair; it was preserved."}
        corrections.append({"operation": "remove_component", "args": [component_id],
            "rationale": "User confirmed removal of a component in a confidence/geometry-supported duplicate pair.",
            "evidence_refs": [user_ref], "confidence": 1.0})
    else:
        return {"ok": False, "error": "Unsupported correction option."}
    ground_node = request.get("ground_node") if kind != "assign_ground" else None
    if ground_node:
        if str(ground_node) not in {str(n.get("id")) for n in circuit.get("nodes", [])}:
            return {"ok": False, "error": "Choose a reference node present in the recognized graph."}
        corrections.append({"operation": "assign_ground", "args": [str(ground_node)],
            "rationale": "Reference node explicitly selected by the user.",
            "evidence_refs": [user_ref], "confidence": 1.0})
    proposal = {"explanation": "User-confirmed correction; not an automatic recognition change.",
        "evidence_refs": [user_ref], "corrections": corrections, "needs_review": True}
    known_evidence = {ref for c in circuit.get("components", []) for ref in c.get("evidence_refs", [])}
    known_evidence.add(user_ref)
    registry = ToolRegistry(circuit, {"known_evidence_refs": sorted(known_evidence)})
    t = time.perf_counter()
    proposal_result = registry.invoke({"call_id": "command-correction", "tool": "propose_correction",
        "arguments": {"proposal": proposal}})
    proposal_s = time.perf_counter() - t
    created = proposal_result.get("result", {}).get("candidate_id")
    if not created:
        return {"ok": False, "error": proposal_result.get("result", {}).get("error", "Candidate correction was rejected."),
            "timings": {"proposal_seconds": proposal_s, "total_seconds": time.perf_counter() - started}}
    corrected = registry.candidate
    t = time.perf_counter()
    validation = registry.invoke({"call_id": "command-validation", "tool": "validate_candidate",
        "arguments": {"candidate_id": created}})["result"]
    validation_s = time.perf_counter() - t
    command_diagnostics, _ = command_graph_diagnostics(corrected, data.get("review"))
    combined_diagnostics = validation.get("diagnostics", []) + command_diagnostics
    polarity_blockers = orientation_blockers(corrected)
    polarity_assumption_confirmed = request.get("confirm_polarity_assumption") is True
    blockers = [] if polarity_assumption_confirmed else polarity_blockers
    blockers.extend(d["message"] for d in combined_diagnostics if d.get("severity") in {"error", "critical"})
    if not validation.get("valid") or blockers:
        return {"ok": False, "error": "Simulation blocked while electrical errors remain: " + "; ".join(blockers),
            "diagnostics": combined_diagnostics, "blockers": blockers,
            "validation": validation,
            "timings": {"proposal_seconds": proposal_s, "validation_seconds": validation_s,
                "total_seconds": time.perf_counter() - started}}
    t = time.perf_counter()
    simulation = registry.invoke({"call_id": "command-simulation", "tool": "simulate_candidate",
        "arguments": {"candidate_id": created}})["result"]
    simulation_s = time.perf_counter() - t
    if simulation.get("status") != "succeeded":
        return {"ok": False, "error": "Ngspice simulation did not succeed; the original graph remains unchanged. " + "; ".join(simulation.get("diagnostics", [])),
            "simulation": simulation, "validation": validation,
            "timings": {"proposal_seconds": proposal_s, "validation_seconds": validation_s,
                "simulation_seconds": simulation_s, "total_seconds": time.perf_counter() - started}}
    t = time.perf_counter(); netlist, _, _ = generate_netlist(corrected); netlist_s = time.perf_counter() - t
    changed = sorted({str(op["args"][0]) for op in corrections
        if op["operation"] in {"set_value", "remove_component", "connect_terminal"}})
    changed_nodes = sorted({str(op["args"][-1]) for op in corrections
        if op["operation"] in {"assign_ground", "connect_terminal"}})
    svg = render_svg(corrected, {"components": changed, "nodes": changed_nodes}, "Corrected circuit preview")
    graph = deepcopy(data["circuit_graph"])
    updates = {c["id"]: c for c in corrected.get("components", [])}
    removed = {str(op["args"][0]) for op in corrections if op["operation"] == "remove_component"}
    graph["components"] = [c for c in graph.get("components", []) if str(c.get("id")) not in removed]
    for item in graph.get("components", []):
        if item.get("id") in updates:
            item["value"] = updates[item["id"]].get("value")
            item["unit"] = updates[item["id"]].get("unit")
            for operation in corrections:
                if operation["operation"] == "connect_terminal" and operation["args"][0] == item["id"]:
                    _, changed_terminal, changed_node = operation["args"]
                    for pin in item.get("connections", []):
                        if pin.get("id") == changed_terminal: pin["node"] = changed_node
    graph["ground"] = next((n["id"] for n in corrected.get("nodes", []) if n.get("ground") is True), None)
    return {"ok": True, "candidate_graph": graph, "circuit": corrected,
        "simulation": corrected_results(corrected, simulation), "raw_simulation": simulation,
        "schematic_svg": svg, "netlist": netlist,
        "assumptions": (["User explicitly accepted the existing ordered source-terminal/polarity assumption for this simulation; drawing polarity is not independently proven."]
            if polarity_assumption_confirmed and polarity_blockers else []),
        "validation": validation, "changed_components": changed,
        "timings": {"proposal_seconds": proposal_s, "validation_seconds": validation_s,
            "simulation_seconds": simulation_s, "netlist_seconds": netlist_s,
            "total_seconds": time.perf_counter() - started}}


def main():
    try:
        data = json.load(sys.stdin)
        result = candidate(data) if data.get("mode") == "candidate" else diagnose(data)
        sys.stdout.write(json.dumps(result, ensure_ascii=False, allow_nan=False))
    except Exception as exc:
        sys.stdout.write(json.dumps({"ok": False, "error": "Optional diagnosis unavailable: " + str(exc)},
            ensure_ascii=False))


if __name__ == "__main__": main()
