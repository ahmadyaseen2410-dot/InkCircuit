import json
import tempfile
import unittest
from pathlib import Path

from inkcircuit_diagnosis.schema_validation import validate as validate_schema
from inkcircuit_diagnosis.verification.evidence import EvidenceError
from inkcircuit_diagnosis.verification.root_cause import RootCauseVerifier

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "testing" / "fixtures" / "phase5"


def fixture(name):
    data = json.loads((FIXTURES / name).read_text(encoding="utf-8"))
    if not data.get("synthetic_fixture") or not data["fixture_kind"].startswith("SYNTHETIC_"):
        raise AssertionError("Phase 5 evidence fixtures must be explicitly synthetic")
    return data


class Phase5Tests(unittest.TestCase):
    def test_synthetic_root_cause_classifications_and_structured_output(self):
        expected = {"synthetic-uncertain.json": "UNCERTAIN",
                    "synthetic-recognition-error.json": "RECOGNITION_ERROR",
                    "synthetic-drawing-error.json": "DRAWING_ERROR",
                    "synthetic-simulation-error.json": "SIMULATION_ERROR",
                    "synthetic-mixed-error.json": "MIXED_ERROR",
                    "synthetic-simulation-measurement-conflict.json": "SIMULATION_ERROR"}
        for filename, classification in expected.items():
            with self.subTest(filename=filename):
                data = fixture(filename)
                result = RootCauseVerifier().verify(data["circuit"], data["visual_observations"], data["simulation"])
                self.assertEqual(result["classification"], classification)
                self.assertEqual(validate_schema(result, "root-cause-result.schema.json"), [])
                self.assertIn("total_seconds", result["latencies"])

    def test_no_visual_evidence_stays_uncertain_for_unattributed_electrical_error(self):
        data = fixture("synthetic-uncertain.json"); circuit = data["circuit"]
        circuit["components"][1]["value"] = None
        result = RootCauseVerifier().verify(circuit)
        self.assertEqual(result["classification"], "UNCERTAIN")
        self.assertIn("does not establish", result["explanation"])

    def test_ocr_value_association_can_support_recognition_error(self):
        data = fixture("synthetic-uncertain.json"); circuit = data["circuit"]
        circuit["observations"] = [{"kind":"ocr", "text":"R1 2kΩ", "evidence_ref":"synthetic:ocr:r1", "confidence":0.91}]
        result = RootCauseVerifier().verify(circuit)
        self.assertEqual(result["classification"], "RECOGNITION_ERROR")
        self.assertIn("synthetic:ocr:r1", result["evidence_refs"])

    def test_unregistered_visual_evidence_is_rejected(self):
        data = fixture("synthetic-uncertain.json")
        observation = {"observation_id":"fake", "kind":"value", "claim":"unsupported claim",
                       "evidence_refs":["made-up:image"], "confidence":0.99, "target_refs":["R1"],
                       "attributes":{"value":2000,"unit":"ohm"}}
        with self.assertRaises(EvidenceError): RootCauseVerifier().verify(data["circuit"], [observation])

    def test_recognition_correction_routes_through_candidate_tools_and_simulates(self):
        data = fixture("synthetic-recognition-error.json")
        proposal = {"explanation":"Use cited synthetic visual observation to correct R1.",
                    "evidence_refs":["synthetic:image:schematic-1"], "corrections":[
                      {"operation":"set_value", "args":["R1",2000,"ohm"], "rationale":"Synthetic fixture value evidence.",
                       "evidence_refs":["synthetic:image:schematic-1"], "confidence":0.96}]}
        original = json.loads(json.dumps(data["circuit"]))
        with tempfile.TemporaryDirectory(dir=ROOT / "testing") as temp:
            result = RootCauseVerifier().verify(data["circuit"], data["visual_observations"], correction_proposal=proposal, artifacts_dir=temp)
            workflow = result["correction_workflow"]
            self.assertTrue(result["approval_required"])
            self.assertEqual(workflow["simulation"]["status"], "succeeded")
            self.assertTrue(workflow["validation"]["valid"])
            self.assertTrue(Path(workflow["schematic"]["schematic_artifact"]).is_file())
        self.assertEqual(data["circuit"], original)


if __name__ == "__main__": unittest.main()
