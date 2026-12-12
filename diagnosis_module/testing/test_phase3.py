import json
import tempfile
import unittest
from pathlib import Path

from inkcircuit_diagnosis.engine.spice import NgspiceAdapter, generate_netlist
from inkcircuit_diagnosis.engine.workflow import run_correction_workflow
from inkcircuit_diagnosis.schema_validation import validate

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "testing" / "fixtures" / "valid.json"


class Phase3Tests(unittest.TestCase):
    def setUp(self): self.circuit = json.loads(FIXTURE.read_text(encoding="utf-8"))

    def test_netlist_is_derived_from_fixture_graph(self):
        netlist, node_map, currents = generate_netlist(self.circuit)
        self.assertEqual(node_map["N0"], "0")
        self.assertIn("VV1 N1 0 DC 5", netlist)
        self.assertIn("RR1 N1 0 1000", netlist)
        self.assertIn("print v(N1)", netlist)
        self.assertEqual(len(currents), 2)

    def test_engineering_prefix_is_normalized_to_si_for_netlist(self):
        self.circuit["components"][1]["value"] = 1
        self.circuit["components"][1]["unit"] = "kΩ"
        netlist, _, _ = generate_netlist(self.circuit)
        self.assertIn("RR1 N1 0 1000", netlist)

    def test_unsupported_executable_does_not_claim_results(self):
        result = NgspiceAdapter(ROOT / "missing-ngspice.exe").simulate(self.circuit)
        self.assertEqual(result["status"], "unsupported")
        self.assertEqual(result["measurements"], [])
        self.assertIn("unavailable", result["diagnostics"][0])

    def test_bundled_ngspice_corrected_example_matches_theory(self):
        result = run_correction_workflow(self.circuit,
            [{"operation": "set_value", "args": ["R1", 2000, "ohm"]}], NgspiceAdapter())
        self.assertEqual(result["simulation"]["status"], "succeeded", result["simulation"]["diagnostics"])
        values = {(m["kind"], m["reference"]): m["value"] for m in result["simulation"]["measurements"]}
        self.assertAlmostEqual(values[("node_voltage", "N1")], 5.0, places=8)
        self.assertAlmostEqual(values[("node_voltage", "N0")], 0.0, places=8)
        self.assertAlmostEqual(values[("branch_current", "R1")], 0.0025, places=8)
        self.assertAlmostEqual(values[("branch_current", "V1")], -0.0025, places=8)

    def test_transaction_workflow_renders_both_previews_and_keeps_original(self):
        before = json.loads(json.dumps(self.circuit))
        with tempfile.TemporaryDirectory(dir=ROOT / "testing") as temp:
            result = run_correction_workflow(self.circuit, [{"operation": "set_value", "args": ["R1", 2000, "ohm"]}],
                    NgspiceAdapter(ROOT / "missing-ngspice.exe"), temp)
            self.assertEqual(result["status"], "requires_review")
            self.assertEqual(result["simulation"]["status"], "unsupported")
            self.assertEqual(self.circuit, before)
            self.assertEqual(result["candidate_circuit"]["components"][1]["value"], 2000)
            self.assertTrue((Path(temp) / result["schematic_artifact"]).is_file())
            self.assertTrue((Path(temp) / result["original_schematic_artifact"]).is_file())
            self.assertIn("changed", (Path(temp) / result["schematic_artifact"]).read_text(encoding="utf-8"))
        self.assertEqual(validate(result, "diagnosis-output.schema.json"), [])

    def test_invalid_candidate_is_blocked_before_simulation(self):
        result = run_correction_workflow(self.circuit, [{"operation": "disconnect_terminal", "args": ["R1", "2"]}],
                                         NgspiceAdapter(ROOT / "missing-ngspice.exe"))
        self.assertEqual(result["status"], "blocked")
        self.assertEqual(result["simulation"]["status"], "not_run")
        self.assertNotIn("candidate_circuit", result)
        self.assertEqual(validate(result, "diagnosis-output.schema.json"), [])


if __name__ == "__main__": unittest.main()
