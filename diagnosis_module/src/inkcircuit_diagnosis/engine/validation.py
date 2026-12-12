"""Schema and electrical diagnostics for candidate circuit payloads."""
import math
from ..schema_validation import validate as validate_schema
from .graph import CircuitGraph

SUPPORTED = {"resistor", "voltage.dc", "voltage_source", "current.dc", "current_source",
            "capacitor", "inductor", "diode", "ground"}
VALUE_REQUIRED = SUPPORTED - {"ground"}
EXPECTED_TERMINALS = {"resistor": 2, "voltage.dc": 2, "voltage_source": 2,
                      "current.dc": 2, "current_source": 2, "capacitor": 2,
                      "inductor": 2, "diode": 2, "ground": 1}


def diagnose_circuit(payload, check_ground=True):
    diagnostics = validate_schema(payload, "circuit-input.schema.json")
    if not isinstance(payload, dict): return diagnostics
    nodes = payload.get("nodes", []) if isinstance(payload.get("nodes", []), list) else []
    components = payload.get("components", []) if isinstance(payload.get("components", []), list) else []
    node_ids = [n.get("id") for n in nodes if isinstance(n, dict)]
    known_nodes = set(node_ids)
    for node_id in sorted({n for n in node_ids if node_ids.count(n) > 1}):
        diagnostics.append(_diag("DUPLICATE_NODE_ID", "error", f"Node id {node_id} is duplicated."))
    ids = [c.get("id") for c in components if isinstance(c, dict)]
    for component_id in sorted({x for x in ids if ids.count(x) > 1}):
        diagnostics.append(_diag("DUPLICATE_COMPONENT_ID", "error", f"Component id {component_id} is duplicated.", [component_id]))
    physical = {}
    for c in components:
        if not isinstance(c, dict): continue
        cid, kind = c.get("id", "?"), c.get("type", "")
        if kind not in SUPPORTED:
            diagnostics.append(_diag("UNSUPPORTED_COMPONENT_TYPE", "error", f"Component {cid} has unsupported type {kind!r}.", [cid]))
        if kind in VALUE_REQUIRED:
            value = c.get("value")
            if value is None or isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                diagnostics.append(_diag("MISSING_OR_INVALID_VALUE", "error", f"Component {cid} needs a finite numeric value.", [cid]))
            elif value <= 0 and kind in {"resistor", "capacitor", "inductor"}:
                diagnostics.append(_diag("NONPOSITIVE_PASSIVE_VALUE", "error", f"Component {cid} requires a positive {kind} value.", [cid]))
        terms = c.get("terminals", [])
        expected = EXPECTED_TERMINALS.get(kind)
        if expected is not None and len(terms) != expected:
            diagnostics.append(_diag("TERMINAL_COUNT_MISMATCH", "error", f"Component {cid} type {kind} requires {expected} terminals; found {len(terms)}.", [cid]))
        term_ids = [t.get("id") for t in terms if isinstance(t, dict)]
        if len(term_ids) != len(set(term_ids)):
            diagnostics.append(_diag("DUPLICATE_TERMINAL_ID", "error", f"Component {cid} has duplicate terminal ids.", [cid]))
        for term in terms:
            if not isinstance(term, dict): continue
            tid, node_id = term.get("id", "?"), term.get("node_id")
            if node_id is None:
                diagnostics.append(_diag("DISCONNECTED_TERMINAL", "error", f"Terminal {cid}.{tid} is not connected to a node.", [cid]))
            elif node_id not in known_nodes:
                diagnostics.append(_diag("UNKNOWN_NODE_REFERENCE", "error", f"Terminal {cid}.{tid} references unknown node {node_id}.", [cid]))
        # Identical detector records are only a suspected duplicate if they also
        # share type, value, terminal node mapping, and essentially identical bbox.
        bbox = c.get("attributes", {}).get("bbox_xyxy") if isinstance(c.get("attributes"), dict) else None
        signature = (kind, c.get("value"), tuple(t.get("node_id") for t in terms if isinstance(t, dict)))
        if bbox is not None:
            # Coarse quantization tolerates subpixel detector jitter while
            # still requiring all four box edges and the electrical signature.
            key = signature + (tuple(round(float(x) / 2.0) for x in bbox),)
            if key in physical:
                diagnostics.append(_diag("POSSIBLE_DUPLICATE_DETECTION", "warning", f"{cid} closely overlaps detection {physical[key]} with matching electrical evidence; review before deletion.", [physical[key], cid]))
            else: physical[key] = cid
    ground_nodes = [n.get("id") for n in nodes if isinstance(n, dict) and n.get("ground") is True]
    if check_ground and not ground_nodes:
        diagnostics.append(_diag("MISSING_GROUND_REFERENCE", "error", "No node is assigned as the reference ground."))
    if len(ground_nodes) > 1:
        diagnostics.append(_diag("MULTIPLE_GROUND_REFERENCES", "error", "More than one node is marked as reference ground.", evidence=ground_nodes))
    if components and all(isinstance(c, dict) and c.get("type") not in {"voltage.dc", "voltage_source", "current.dc", "current_source"} for c in components):
        diagnostics.append(_diag("NO_INDEPENDENT_SOURCE", "warning", "No independent voltage or current source is present."))
    if components and all(isinstance(c, dict) for c in components):
        try:
            graph = CircuitGraph(payload)
            groups = graph.connected_components()
            if len(groups) > 1:
                diagnostics.append(_diag("DISCONNECTED_CIRCUIT_GROUPS", "warning", f"Circuit has {len(groups)} disconnected component groups.", evidence=[" ".join(g) for g in groups]))
        except (KeyError, TypeError):
            pass
    return diagnostics


def _diag(code, severity, message, components=None, evidence=None):
    d = {"code": code, "severity": severity, "message": message}
    if components: d["component_refs"] = components
    if evidence: d["evidence_refs"] = evidence
    return d


def validate_circuit(payload):
    """Legacy CLI-compatible strings; new callers should use diagnose_circuit."""
    return [item["message"] for item in diagnose_circuit(payload)]
