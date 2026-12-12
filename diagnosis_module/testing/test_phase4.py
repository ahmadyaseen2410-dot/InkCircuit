import json
import tempfile
import unittest
from pathlib import Path

from inkcircuit_diagnosis.agent.context import ContextBuilder
from inkcircuit_diagnosis.agent.orchestrator import DiagnosisAgent
from inkcircuit_diagnosis.agent.tools import ToolCallRejected, ToolRegistry
from inkcircuit_diagnosis.engine.validation import diagnose_circuit

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "testing" / "fixtures"


def load(name): return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def tool(name, args, call_id="test-call"):
    return {"call_id": call_id, "tool": name, "arguments": args}


class MockVLM:
    """Test double. It emits a schema-valid tool call; it is not model inference."""
    model_name = "mock-test-double"
    def __init__(self): self.calls = 0
    def infer(self, prompt, image_paths=(), max_new_tokens=384):
        self.calls += 1
        result = {"explanation": "Mocked visual review; no electrical fact inferred.", "evidence_refs": [],
                  "tool_calls": [tool("get_diagnostics", {}, "mock-diagnostics")] if self.calls == 1 else []}
        return {"text": json.dumps(result), "model": self.model_name, "actual_inference": False,
                "model_loading_seconds": 0.0, "inference_seconds": 0.001}


class Phase4Tests(unittest.TestCase):
    def test_targeted_diagnostic_fixtures(self):
        expected = {"missing-value.json": "MISSING_OR_INVALID_VALUE",
                    "duplicate.json": "POSSIBLE_DUPLICATE_DETECTION",
                    "disconnected.json": "DISCONNECTED_TERMINAL"}
        for fixture, code in expected.items():
            with self.subTest(fixture=fixture):
                self.assertIn(code, {d["code"] for d in diagnose_circuit(load(fixture))})

    def test_invalid_model_generated_operation_is_rejected(self):
        circuit = load("valid.json")
        context = ContextBuilder().build(circuit)
        tools = ToolRegistry(circuit, context)
        proposal = {"explanation": "test", "evidence_refs": ["fixture:ocr:R1"], "corrections": [
            {"operation": "execute_python", "args": ["bad"], "rationale": "invalid", "evidence_refs": ["fixture:ocr:R1"], "confidence": 0.99}]}
        call = tool("propose_correction", {"proposal": proposal})
        with self.assertRaises(ToolCallRejected): tools.invoke(call)
        self.assertIsNone(tools.candidate)

    def test_allowlisted_tool_can_propose_validate_and_simulate_candidate(self):
        circuit = load("valid.json")
        circuit["components"][1]["evidence_refs"] = ["fixture:ocr:R1"]
        context = ContextBuilder().build(circuit)
        tools = ToolRegistry(circuit, context)
        proposal = {"explanation": "Set resistor using supplied fixture evidence.", "evidence_refs": ["fixture:ocr:R1"],
                    "corrections": [{"operation": "set_value", "args": ["R1", 2000, "ohm"], "rationale": "Explicit fixture value.",
                                     "evidence_refs": ["fixture:ocr:R1"], "confidence": 0.99}]}
        accepted = tools.invoke(tool("propose_correction", {"proposal": proposal}))
        candidate_id = accepted["result"]["candidate_id"]
        validation = tools.invoke(tool("validate_candidate", {"candidate_id": candidate_id}))
        self.assertTrue(validation["result"]["simulation_ready"])
        simulated = tools.invoke(tool("simulate_candidate", {"candidate_id": candidate_id}))
        self.assertEqual(simulated["result"]["status"], "succeeded")
        values = {(m["kind"], m["reference"]): m["value"] for m in simulated["result"]["measurements"]}
        self.assertAlmostEqual(values[("branch_current", "R1")], 0.0025, places=8)
        self.assertEqual(circuit["components"][1]["value"], 1000)

    def test_mock_vlm_tool_turn_is_explicitly_not_real_inference(self):
        circuit = load("missing-value.json")
        with tempfile.TemporaryDirectory(dir=ROOT / "testing") as folder:
            image_path = Path(folder) / "placeholder.ppm"
            image_path.write_text("P3\n1 1\n255\n0 0 0\n", encoding="ascii")
            mock = MockVLM()
            result = DiagnosisAgent(model=mock, artifacts_dir=folder).run(circuit, image_path=image_path)
        self.assertEqual(result["status"], "visual_review")
        self.assertEqual(result["latencies"]["model_inference_count"], 2)
        self.assertFalse(result["tool_results"][0]["result"].get("actual_inference", False))
        self.assertEqual(result["tool_results"][0]["tool"], "get_diagnostics")
        self.assertEqual(mock.calls, 2)


if __name__ == "__main__": unittest.main()
