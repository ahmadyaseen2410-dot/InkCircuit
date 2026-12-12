"""Transactional circuit edits. Every public operation returns a new circuit."""
from copy import deepcopy


class CorrectionError(ValueError):
    pass


def _locate(circuit, component_id):
    for component in circuit.get("components", []):
        if component.get("id") == component_id:
            return component
    raise CorrectionError(f"unknown component: {component_id}")


def _new(circuit):
    return deepcopy(circuit)


def add_component(circuit, component):
    result = _new(circuit)
    if any(c.get("id") == component.get("id") for c in result.get("components", [])):
        raise CorrectionError("component id already exists")
    result.setdefault("components", []).append(deepcopy(component)); return result


def remove_component(circuit, component_id):
    result = _new(circuit); _locate(result, component_id)
    result["components"] = [c for c in result["components"] if c["id"] != component_id]
    return result


def modify_type(circuit, component_id, new_type, value=None, unit=None):
    result = _new(circuit); c = _locate(result, component_id)
    c["type"] = new_type
    if value is not None: c["value"] = value
    if unit is not None: c["unit"] = unit
    return result


def set_value(circuit, component_id, value, unit=None):
    result = _new(circuit); c = _locate(result, component_id)
    c["value"] = value
    if unit is not None: c["unit"] = unit
    return result


def _terminal(circuit, component_id, terminal_id):
    component = _locate(circuit, component_id)
    for terminal in component.get("terminals", []):
        if terminal.get("id") == terminal_id: return terminal
    raise CorrectionError(f"unknown terminal: {component_id}.{terminal_id}")


def connect_terminal(circuit, component_id, terminal_id, node_id):
    result = _new(circuit)
    if not any(n.get("id") == node_id for n in result.get("nodes", [])):
        raise CorrectionError(f"unknown node: {node_id}")
    _terminal(result, component_id, terminal_id)["node_id"] = node_id
    return result


def disconnect_terminal(circuit, component_id, terminal_id):
    result = _new(circuit); _terminal(result, component_id, terminal_id)["node_id"] = None
    return result


def merge_nets(circuit, source_node, target_node):
    result = _new(circuit)
    node_ids = {n["id"] for n in result.get("nodes", [])}
    if source_node not in node_ids or target_node not in node_ids: raise CorrectionError("unknown node in net merge")
    for c in result.get("components", []):
        for t in c.get("terminals", []):
            if t.get("node_id") == source_node: t["node_id"] = target_node
    result["nodes"] = [n for n in result.get("nodes", []) if n["id"] != source_node]
    return result


def split_terminal(circuit, component_id, terminal_id, new_node_id, label=None):
    result = _new(circuit)
    if any(n.get("id") == new_node_id for n in result.get("nodes", [])): raise CorrectionError("node id already exists")
    _terminal(result, component_id, terminal_id)["node_id"] = new_node_id
    node = {"id": new_node_id, "ground": False}
    if label is not None: node["label"] = label
    result.setdefault("nodes", []).append(node)
    return result


def assign_ground(circuit, node_id):
    result = _new(circuit)
    node = next((n for n in result.get("nodes", []) if n.get("id") == node_id), None)
    if node is None: raise CorrectionError(f"unknown node: {node_id}")
    for n in result["nodes"]: n["ground"] = n is node
    return result


class UndoStack:
    def __init__(self, initial): self._states = [deepcopy(initial)]
    @property
    def current(self): return deepcopy(self._states[-1])
    def push(self, candidate): self._states.append(deepcopy(candidate))
    def undo(self):
        if len(self._states) < 2: raise CorrectionError("nothing to undo")
        self._states.pop(); return self.current


class CircuitTransaction:
    def __init__(self, original, validator):
        self.original = deepcopy(original); self.candidate = deepcopy(original); self.validator = validator
    def apply(self, operation, *args, **kwargs): self.candidate = operation(self.candidate, *args, **kwargs); return self
    def commit(self):
        diagnostics = self.validator(self.candidate)
        failures = [d for d in diagnostics if d["severity"] in ("error", "critical")]
        if failures: raise CorrectionError("candidate rejected: " + "; ".join(d["message"] for d in failures))
        return deepcopy(self.candidate)
