import copy
import json
import unittest
from pathlib import Path

from inkcircuit_diagnosis.engine.graph import CircuitGraph
from inkcircuit_diagnosis.engine.operations import (CircuitTransaction, CorrectionError, UndoStack,
    add_component, assign_ground, connect_terminal, disconnect_terminal, merge_nets, modify_type,
    remove_component, set_value, split_terminal)
from inkcircuit_diagnosis.engine.validation import diagnose_circuit
from inkcircuit_diagnosis.schema_validation import validate

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "testing" / "fixtures"


def fixture(name):
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


class Phase2Tests(unittest.TestCase):
    def test_schema_and_output_schema(self):
        good = fixture("valid.json")
        self.assertEqual(validate(good, "circuit-input.schema.json"), [])
        output = {"schema_version": "1.0", "diagnosis_id": "d1", "status": "analyzed",
                  "diagnostics": [], "proposed_patches": [], "validation": {"schema_valid": True, "electrical_constraints": []}}
        self.assertEqual(validate(output, "diagnosis-output.schema.json"), [])
        self.assertTrue(validate({"status": "bad"}, "diagnosis-output.schema.json"))

    def test_electrical_fixture_diagnostics(self):
        expected = {"duplicate.json": "POSSIBLE_DUPLICATE_DETECTION", "missing-value.json": "MISSING_OR_INVALID_VALUE",
                    "disconnected.json": "DISCONNECTED_TERMINAL", "invalid-connection.json": "UNKNOWN_NODE_REFERENCE",
                    "missing-ground.json": "MISSING_GROUND_REFERENCE"}
        for file, code in expected.items():
            with self.subTest(file=file): self.assertIn(code, {d["code"] for d in diagnose_circuit(fixture(file))})

    def test_graph_traversal(self):
        graph = CircuitGraph(fixture("valid.json"))
        self.assertTrue(graph.reachable("V1", "R1"))
        self.assertEqual(graph.connected_components(), [["R1", "V1"]])

    def test_operations_are_copy_on_write_and_undo(self):
        original = fixture("valid.json")
        changed = set_value(original, "R1", 2200, "ohm")
        self.assertEqual(original["components"][1]["value"], 1000)
        self.assertEqual(changed["components"][1]["value"], 2200)
        self.assertEqual(modify_type(changed, "R1", "capacitor", 1e-6, "F")["components"][1]["type"], "capacitor")
        added = add_component(original, {"id":"R2", "type":"resistor", "value":100, "unit":"ohm", "terminals":[{"id":"1","node_id":"N1"},{"id":"2","node_id":"N0"}]})
        self.assertEqual(len(added["components"]), 3)
        self.assertEqual(len(remove_component(added, "R2")["components"]), 2)
        disconnected = disconnect_terminal(original, "R1", "2")
        self.assertIsNone(disconnected["components"][1]["terminals"][1]["node_id"])
        self.assertEqual(connect_terminal(disconnected, "R1", "2", "N0")["components"][1]["terminals"][1]["node_id"], "N0")
        self.assertEqual(merge_nets(original, "N1", "N0")["components"][0]["terminals"][0]["node_id"], "N0")
        self.assertEqual(split_terminal(original, "R1", "1", "NX")["components"][1]["terminals"][0]["node_id"], "NX")
        self.assertEqual(assign_ground(original, "N1")["nodes"][0]["ground"], True)
        stack = UndoStack(original); stack.push(changed); self.assertEqual(stack.undo(), original)

    def test_transaction_rejects_without_touching_original(self):
        original = fixture("valid.json")
        tx = CircuitTransaction(original, diagnose_circuit).apply(disconnect_terminal, "R1", "2")
        with self.assertRaises(CorrectionError): tx.commit()
        self.assertIsNotNone(original["components"][1]["terminals"][1]["node_id"])


if __name__ == "__main__": unittest.main()
