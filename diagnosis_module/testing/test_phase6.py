"""Phase 6 adapter and standalone UI tests; synthetic circuit fixture is explicit."""
import copy
import json
import tempfile
import unittest
from pathlib import Path

from inkcircuit_diagnosis.adapters.inkcircuit_command import adapt_command_outputs
from inkcircuit_diagnosis.schema_validation import validate
from inkcircuit_diagnosis.standalone_ui import DiagnosisUIServer, UIError

ROOT = Path(__file__).resolve().parents[1]
COPIED = ROOT / "testing" / "fixtures" / "inkcircuit-command-copied"


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def synthetic_command_bundle():
    """Synthetic Command-shaped 5 V / 1 kOhm series circuit, not recognition evidence."""
    components = [
        {"id": "V_SYN", "type": "voltage.dc", "value": 5, "unit": "V", "bbox": [10, 10, 20, 30],
         "connections": [{"id": "P", "role": "positive", "node": "N_POS", "x": 20, "y": 10},
                         {"id": "N", "role": "negative", "node": "N_REF", "x": 20, "y": 30}]},
        {"id": "R_SYN", "type": "resistor", "value": 1000, "unit": "ohm", "bbox": [40, 10, 60, 30],
         "connections": [{"id": "1", "role": "passive", "node": "N_POS", "x": 40, "y": 10},
                         {"id": "2", "role": "passive", "node": "N_REF", "x": 60, "y": 30}]},
    ]
    return {"recognition": {"image_size": [100, 60], "components": [
                {"id": "V_SYN", "type": "voltage.dc", "value": 5, "unit": "V", "confidence": 0.99, "bbox": [10, 10, 20, 30]},
                {"id": "R_SYN", "type": "resistor", "value": 1000, "unit": "ohm", "confidence": 0.98, "bbox": [40, 10, 60, 30]}], "texts": []},
            "circuit_graph": {"source": "synthetic test fixture", "ground": "N_REF", "components": components},
            "review": {"issues": [], "notes": [], "assumptions": []}, "job": {"id": "synthetic-phase6", "status": "recognized"}}


class Phase6Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=ROOT / "artifacts")
        self.app = DiagnosisUIServer(artifacts_dir=Path(self.tmp.name))

    def tearDown(self): self.tmp.cleanup()

    def test_copied_command_outputs_map_without_inventing_ground_or_orientation(self):
        result = adapt_command_outputs(load_json(COPIED / "recognition.json"),
            load_json(COPIED / "circuit_graph.json"), load_json(COPIED / "review.json"),
            load_json(COPIED / "simulation_results.json"), load_json(COPIED / "job.json"))
        circuit = result["circuit"]
        self.assertEqual(validate(circuit, "circuit-input.schema.json"), [])
        self.assertEqual(len(circuit["components"]), 7)
        self.assertEqual(circuit["metadata"]["image_dimensions"], [930, 643])
        self.assertIsNone(circuit["metadata"]["source_ground"])
        self.assertTrue(all(t["role"] is None for c in circuit["components"] if c["id"] == "V1" for t in c["terminals"]))
        self.assertEqual(result["upstream_simulation"]["status"], "succeeded")
        self.assertGreater(len(result["upstream_simulation"]["measurements"]), 0)

    def test_synthetic_candidate_real_simulation_approval_and_undo_are_transactional(self):
        bundle = synthetic_command_bundle()
        original_payload = copy.deepcopy(bundle)
        session = self.app.analyze(bundle)
        self.assertEqual(session["root_cause"]["classification"], "UNCERTAIN")
        original = copy.deepcopy(session["components"])
        candidate = self.app.prepare_candidate({"session_id": session["session_id"], "component_id": "R_SYN", "value": 2000, "unit": "ohm"})
        sim = candidate["candidate"]["simulation"]
        self.assertEqual(sim["status"], "succeeded", sim.get("diagnostics"))
        self.assertTrue(candidate["candidate"]["approval_ready"])
        self.assertEqual(next(c["value"] for c in candidate["components"] if c["id"] == "R_SYN"), 1000)
        result = self.app.action({"session_id": session["session_id"], "action": "approve"})
        self.assertEqual(next(c["value"] for c in result["components"] if c["id"] == "R_SYN"), 2000)
        undone = self.app.action({"session_id": session["session_id"], "action": "undo"})
        self.assertEqual(next(c["value"] for c in undone["components"] if c["id"] == "R_SYN"), 1000)
        self.assertEqual(session["components"], original)
        self.assertEqual(bundle, original_payload)

    def test_copied_assumption_prevents_simulation_and_approval(self):
        bundle = self.app.sample_bundle()
        session = self.app.analyze(bundle)
        component_id = session["components"][0]["id"]
        candidate = self.app.prepare_candidate({"session_id": session["session_id"], "component_id": component_id,
                                               "value": 2, "unit": session["components"][0].get("unit") or "ohm"})
        self.assertEqual(candidate["candidate"]["simulation"]["status"], "not_run")
        self.assertTrue(any("ground" in d.lower() or "polarity" in d.lower()
                            for d in candidate["candidate"]["simulation"]["diagnostics"]))
        with self.assertRaises(UIError): self.app.action({"session_id": session["session_id"], "action": "approve"})

    def test_invalid_upload_and_unknown_session_report_errors(self):
        with self.assertRaises(ValueError): self.app.analyze({"recognition": {}, "circuit_graph": {"components": []}})
        with self.assertRaises(UIError): self.app.action({"session_id": "missing", "action": "undo"})

    def test_reject_discards_candidate_without_changing_active_graph(self):
        session = self.app.analyze(synthetic_command_bundle())
        self.app.prepare_candidate({"session_id": session["session_id"], "component_id": "R_SYN", "value": 2000, "unit": "ohm"})
        rejected = self.app.action({"session_id": session["session_id"], "action": "reject"})
        self.assertEqual(rejected["candidate"]["approval_status"], "rejected")
        self.assertFalse(rejected["candidate"]["approval_ready"])
        self.assertFalse(rejected["approved"])
        self.assertEqual(next(c["value"] for c in rejected["components"] if c["id"] == "R_SYN"), 1000)


if __name__ == "__main__": unittest.main()
