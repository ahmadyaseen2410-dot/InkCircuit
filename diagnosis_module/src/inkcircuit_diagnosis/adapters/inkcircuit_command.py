"""Loss-aware adapter for copied InkCircuit_Command JSON artifacts.

This module reads supplied JSON objects only. It never imports or calls
InkCircuit_Command, and it does not infer missing values or terminal nets.
"""
from copy import deepcopy

from ..schema_validation import validate as validate_schema

TYPE_MAP = {
    "resistor": "resistor", "capacitor.unpolarized": "capacitor",
    "capacitor": "capacitor", "inductor": "inductor", "inductor.ferrite": "inductor",
    "voltage.dc": "voltage.dc", "voltage.battery": "voltage.dc",
    "current.dc": "current.dc", "diode": "diode", "diode.light_emitting": "diode",
}
UNIT_MAP = {"ohm": "ohm", "Ω": "ohm", "Ω": "ohm", "v": "V", "a": "A",
            "f": "F", "h": "H", "mv": "mV", "ma": "mA", "uf": "uF", "µf": "uF"}


class CommandOutputError(ValueError): pass


def adapt_command_outputs(recognition, circuit_graph, review=None, simulation_results=None,
                          job=None, image_artifact=None, circuit_id=None):
    """Convert copied Command output dictionaries into circuit-input schema.

    Numeric electrical values are preserved as supplied (Command stores SI
    magnitudes); only unit spelling/case aliases are normalized. Unmapped
    component terminals remain explicit null connections.
    """
    if not isinstance(recognition, dict) or not isinstance(circuit_graph, dict):
        raise CommandOutputError("recognition and circuit_graph must be JSON objects")
    review = review if isinstance(review, dict) else {}
    job = job if isinstance(job, dict) else {}
    simulation_results = simulation_results if isinstance(simulation_results, dict) else None
    job_id = str(job.get("id") or "copied-job")
    detections = {str(c.get("id")): c for c in recognition.get("components", []) if isinstance(c, dict) and c.get("id") is not None}
    raw_graph_components = circuit_graph.get("components", [])
    graph_components = {str(c.get("id")): c for c in raw_graph_components if isinstance(c, dict) and c.get("id") is not None}
    adapter_diagnostics = []
    components = []
    node_ids = set()
    ordered_ids = list(graph_components)
    ordered_ids.extend(cid for cid in detections if cid not in graph_components)

    for cid in ordered_ids:
        graph_component = graph_components.get(cid, {})
        detection = detections.get(cid, {})
        source_type = graph_component.get("type") or detection.get("type") or "unknown"
        mapped_type = TYPE_MAP.get(str(source_type), str(source_type))
        value = graph_component.get("value")
        if value is None and "value" in detection:
            value = detection.get("value")
        source_unit = graph_component.get("unit") or detection.get("unit")
        unit = UNIT_MAP.get(str(source_unit).replace(" ", "").lower(), source_unit) if source_unit is not None else None
        refs = [f"inkcircuit-command:{job_id}:component:{cid}"]
        confidence = detection.get("confidence")
        bbox = detection.get("bbox") or graph_component.get("bbox")
        if not graph_component:
            adapter_diagnostics.append(_diag("GRAPH_COMPONENT_MISSING", "warning", f"{cid} was detected but has no matching graph entry; terminals are left unconnected.", cid))
        if not detection:
            adapter_diagnostics.append(_diag("DETECTION_COMPONENT_MISSING", "warning", f"{cid} exists in the graph without a matching detection record; visual confidence and box are unavailable.", cid))
        connections = graph_component.get("connections")
        if not isinstance(connections, list): connections = []
        terminals = []
        if len(connections) < 2:
            adapter_diagnostics.append(_diag("TERMINAL_MAPPING_MISSING", "warning", f"{cid} has fewer than two supplied graph terminals; placeholders remain disconnected.", cid))
        for index in range(max(2, len(connections))):
            source_terminal = connections[index] if index < len(connections) and isinstance(connections[index], dict) else {}
            terminal_id = source_terminal.get("id") or f"unmapped:{index + 1}"
            node_id = source_terminal.get("node")
            if node_id is not None:
                node_id = str(node_id); node_ids.add(node_id)
            position = None
            x, y = source_terminal.get("x"), source_terminal.get("y")
            if _finite_number(x) and _finite_number(y): position = [x, y]
            terminals.append({"id": str(terminal_id), "role": source_terminal.get("role") or None,
                              "node_id": node_id, "position": position,
                              "attributes": {"source_terminal_id": source_terminal.get("id"), "source_role": source_terminal.get("role")}})
        if len(connections) > 2:
            terminals = terminals[:len(connections)]
        attrs = {"source_type": source_type, "source_unit": source_unit,
                 "source_graph_component": deepcopy(graph_component), "source_detection": deepcopy(detection),
                 "bbox_xyxy": deepcopy(bbox), "image_dimensions": recognition.get("image_size"),
                 "ocr_texts": deepcopy(graph_component.get("ocr", detection.get("labels", []))),
                 "source_model": graph_component.get("model"), "terminal_mapping_status": "copied" if len(connections) >= 2 else "incomplete"}
        component = {"id": cid, "type": mapped_type, "value": value, "unit": unit,
                     "terminals": terminals, "confidence": confidence, "evidence_refs": refs, "attributes": attrs}
        components.append(component)
        if mapped_type == source_type and source_type not in TYPE_MAP:
            adapter_diagnostics.append(_diag("UNSUPPORTED_SOURCE_COMPONENT_TYPE", "warning", f"Source type {source_type!r} has no diagnosis-engine mapping and was preserved unchanged.", cid))
        if value is None:
            adapter_diagnostics.append(_diag("SOURCE_VALUE_MISSING", "warning", f"{cid} has no numeric value in the copied graph or recognition output; no value was supplied.", cid))

    ground = circuit_graph.get("ground")
    if ground is not None: node_ids.add(str(ground))
    nodes = [{"id": node_id, "label": node_id, "ground": ground is not None and node_id == str(ground)}
             for node_id in sorted(node_ids)]
    observations = []
    for index, text in enumerate(recognition.get("texts", [])):
        if not isinstance(text, dict): continue
        box = text.get("bbox")
        ref = f"inkcircuit-command:{job_id}:ocr:{index}"
        observations.append({"kind": "ocr", "text": text.get("text"), "box_xyxy": box,
            "confidence": text.get("ocr_confidence", text.get("confidence")), "evidence_ref": ref,
            "component_id": text.get("associated_with"), "parsed": deepcopy(text.get("parsed")),
            "source_record": deepcopy(text)})
    for index, structure in enumerate(recognition.get("structural", [])):
        if not isinstance(structure, dict): continue
        observations.append({"kind": str(structure.get("type", "structural")), "text": None,
            "box_xyxy": structure.get("bbox"), "confidence": structure.get("confidence"),
            "evidence_ref": f"inkcircuit-command:{job_id}:structure:{index}", "source_record": deepcopy(structure)})
    review_entries = []
    for key in ("issues", "notes", "assumptions"):
        for index, message in enumerate(review.get(key, [])):
            if not isinstance(message, str): continue
            ref = f"inkcircuit-command:{job_id}:review:{key}:{index}"
            review_entries.append({"kind": "upstream_diagnostic", "text": message, "evidence_ref": ref, "source_section": key})
            observations.append({"kind": "upstream_diagnostic", "text": message, "box_xyxy": None,
                "confidence": None, "evidence_ref": ref, "source_section": key})
    circuit = {"schema_version": "1.0", "circuit_id": str(circuit_id or job_id),
        "image_artifact": image_artifact,
        "nodes": nodes, "components": components, "observations": observations,
        "constraints": [], "metadata": {
            "adapter": "InkCircuit_Command read-only JSON adapter", "source_job_id": job_id,
            "source_graph": circuit_graph.get("source"), "source_image": recognition.get("image"),
            "image_dimensions": recognition.get("image_size"), "source_ground": ground,
            "source_review": deepcopy(review), "upstream_diagnostics": review_entries,
            "source_duplicate_detections": deepcopy(recognition.get("duplicate_detections", [])),
            "source_unassigned_texts": deepcopy(recognition.get("unassigned_texts", [])),
            "source_simulation_results": deepcopy(simulation_results), "source_job_status": job.get("status")}}
    schema_errors = validate_schema(circuit, "circuit-input.schema.json")
    if schema_errors:
        raise CommandOutputError("adapted circuit fails diagnosis input schema: " + "; ".join(e["message"] for e in schema_errors))
    upstream_simulation = _adapt_simulation(simulation_results, job)
    return {"circuit": circuit, "adapter_diagnostics": adapter_diagnostics,
            "upstream_simulation": upstream_simulation,
            "source_summary": {"job_id": job_id, "job_status": job.get("status"),
                "component_count": len(components), "node_count": len(nodes),
                "recognition_image_size": recognition.get("image_size"),
                "source_ground": ground, "upstream_simulation_available": bool(simulation_results)}}


def _adapt_simulation(raw, job):
    if not isinstance(raw, dict):
        return {"status": "not_run", "engine": None, "analysis": None, "measurements": [],
                "diagnostics": ["No copied InkCircuit_Command simulation_results.json was supplied."]}
    success = job.get("status") == "complete" and isinstance(raw.get("nodes"), dict)
    measurements = []
    for node, voltage in raw.get("nodes", {}).items():
        if _finite_number(voltage): measurements.append({"kind": "node_voltage", "reference": str(node), "value": voltage, "unit": "V"})
    for component in raw.get("components", []):
        if not isinstance(component, dict): continue
        cid = str(component.get("id", ""))
        for field, kind, unit in (("voltage", "component_voltage", "V"), ("current", "branch_current", "A"), ("power", "component_power", "W")):
            value = component.get(field)
            if cid and _finite_number(value): measurements.append({"kind": kind, "reference": cid, "value": value, "unit": unit})
    diagnostics = []
    if not success:
        diagnostics.append("Copied simulation output has no matching complete job status; it is retained as unverified data.")
    for warning in (job.get("warnings") or []) + (job.get("notes") or []):
        if isinstance(warning, str): diagnostics.append("InkCircuit_Command: " + warning)
    return {"status": "succeeded" if success else "not_run",
            "engine": "Ngspice via InkCircuit_Command pipeline" if success else None,
            "analysis": raw.get("analysis"), "reference_node": raw.get("reference_node"),
            "measurements": measurements, "diagnostics": diagnostics,
            "provenance": "copied simulation_results.json with job.status=complete" if success else "copied but not independently trusted"}


def _finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _diag(code, severity, message, component_id):
    return {"code": code, "severity": severity, "message": message, "component_refs": [str(component_id)]}
