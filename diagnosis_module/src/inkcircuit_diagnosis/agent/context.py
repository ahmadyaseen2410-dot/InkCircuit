"""Build one reusable, evidence-indexed prompt context per diagnosis session."""
from pathlib import Path

from ..engine.graph import CircuitGraph
from ..engine.validation import diagnose_circuit

PROJECT_DIR = Path(__file__).resolve().parents[3]


class ContextBuilder:
    def __init__(self, project_dir=PROJECT_DIR):
        self.project_dir = Path(project_dir).resolve()

    def build(self, circuit, image_path=None, crop_paths=()):
        diagnostics = diagnose_circuit(circuit)
        graph = CircuitGraph(circuit)
        image = self._safe_asset(image_path) if image_path else self._safe_asset(circuit.get("image_artifact"))
        crops = [p for p in (self._safe_asset(x) for x in crop_paths) if p]
        observations = circuit.get("observations", [])
        evidence_refs = {str(o.get("evidence_ref")) for o in observations if isinstance(o, dict) and o.get("evidence_ref")}
        for c in circuit.get("components", []): evidence_refs.update(str(x) for x in c.get("evidence_refs", []))
        if image: evidence_refs.add(self._artifact_ref(image))
        evidence_refs.update(self._artifact_ref(p) for p in crops)
        return {
            "circuit_id": circuit.get("circuit_id"),
            "image": str(image) if image else None,
            "image_available": bool(image),
            "image_crops": [str(p) for p in crops],
            "detections": [{"id": c.get("id"), "type": c.get("type"), "value": c.get("value"),
                            "unit": c.get("unit"), "confidence": c.get("confidence"),
                            "terminals": c.get("terminals", []), "evidence_refs": c.get("evidence_refs", [])}
                           for c in circuit.get("components", [])],
            "graph": {"nodes": circuit.get("nodes", []), "components": circuit.get("components", []),
                      "connected_groups": graph.connected_components()},
            "ocr_observations": [o for o in observations if isinstance(o, dict) and str(o.get("kind", "")).lower() in {"ocr", "text", "label"}],
            "observations": observations,
            "diagnostics": diagnostics,
            "available_correction_operations": ["set_value", "add_component", "remove_component", "modify_type", "connect_terminal", "disconnect_terminal", "merge_nets", "split_terminal", "assign_ground"],
            "electrical_constraints": circuit.get("constraints", []),
            "known_evidence_refs": sorted(evidence_refs),
            "limitations": ["Do not infer unseen values or connections.", "Every proposed edit must cite evidence_refs.", "Candidate changes require user approval."]
        }

    def _safe_asset(self, reference):
        if not reference or not isinstance(reference, (str, Path)): return None
        path = Path(reference)
        if not path.is_absolute(): path = self.project_dir / path
        try:
            resolved = path.resolve(strict=True)
            resolved.relative_to(self.project_dir)
        except (OSError, ValueError): return None
        return resolved if resolved.is_file() else None

    @staticmethod
    def _artifact_ref(path):
        try: return str(path.relative_to(PROJECT_DIR))
        except ValueError: return str(path)
