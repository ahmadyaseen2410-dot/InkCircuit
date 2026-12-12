"""Evidence-first agent. It returns a candidate for approval and never edits input."""
import json
import time
import uuid

from ..engine.validation import diagnose_circuit
from ..schema_validation import validate as validate_schema
from .context import ContextBuilder
from .tools import ToolRegistry
from .vlm import ModelUnavailable

VISUAL_REVIEW_CODES = {"MISSING_OR_INVALID_VALUE", "POSSIBLE_DUPLICATE_DETECTION", "DISCONNECTED_TERMINAL",
                       "UNKNOWN_NODE_REFERENCE", "DUPLICATE_COMPONENT_ID", "UNSUPPORTED_COMPONENT_TYPE"}
MAX_TOOL_CALLS = 6
MAX_AGENT_ITERATIONS = 2
MAX_NEW_TOKENS = 384


class DiagnosisAgent:
    def __init__(self, model=None, simulator=None, artifacts_dir=None, context_builder=None):
        self.model = model; self.simulator = simulator; self.artifacts_dir = artifacts_dir
        self.context_builder = context_builder or ContextBuilder()

    def run(self, circuit, image_path=None, crop_paths=(), visual_request=False):
        start = time.perf_counter()
        context_start = time.perf_counter()
        context = self.context_builder.build(circuit, image_path, crop_paths)
        context_seconds = time.perf_counter() - context_start
        registry = ToolRegistry(circuit, context, self.artifacts_dir, self.simulator)
        diagnostics = context["diagnostics"]
        need_visual = bool(context["image_available"] and (visual_request or any(d["code"] in VISUAL_REVIEW_CODES for d in diagnostics)))
        response = {"status": "deterministic", "explanation": "Deterministic circuit diagnostics are sufficient or no local image is available.",
                    "evidence_refs": [], "tool_results": [], "candidate": None, "approval_required": False,
                    "diagnostics": diagnostics, "latencies": {"context_builder_seconds": context_seconds,
                    "model_loading_seconds": 0.0, "inference_seconds": 0.0, "tool_execution_seconds": 0.0,
                    "simulation_seconds": 0.0, "total_seconds": 0.0, "model_inference_count": 0}}
        if need_visual and self.model is not None:
            response["status"] = "visual_review"
            previous_results = []
            image_paths = [context["image"]] + context["image_crops"][:2]
            for iteration in range(MAX_AGENT_ITERATIONS):
                prompt = {"task": "Diagnose the circuit using only visible/structured evidence. Return JSON matching agent-turn schema. Use allowlisted tool calls only. A correction must cite known evidence_refs, use confidence >= 0.65, and never invent a value or connection. A candidate requires user approval.",
                          "context": context, "previous_tool_results": previous_results,
                          "tool_names": sorted(registry._dispatch), "tool_call_schema": "schemas/tool-call.schema.json",
                          "correction_schema": "schemas/correction-proposal.schema.json"}
                try:
                    load_before = getattr(self.model, "load_seconds", 0.0)
                    inferred = self.model.infer(json.dumps(prompt, ensure_ascii=False), image_paths=image_paths,
                                                max_new_tokens=MAX_NEW_TOKENS)
                except ModelUnavailable as exc:
                    response["latencies"]["model_loading_seconds"] += max(0.0, getattr(self.model, "load_seconds", 0.0) - locals().get("load_before", 0.0))
                    response["status"] = "vlm_unavailable"
                    response["explanation"] = str(exc)
                    break
                response["latencies"]["model_loading_seconds"] += float(inferred.get("model_loading_seconds", 0))
                response["latencies"]["inference_seconds"] += float(inferred.get("inference_seconds", 0))
                response["latencies"]["model_inference_count"] += 1
                text = inferred.get("text", "")
                try: model_json = json.loads(text)
                except (TypeError, json.JSONDecodeError):
                    response["status"] = "model_response_invalid"
                    response["diagnostics"].append({"code": "MODEL_RESPONSE_INVALID", "severity": "warning", "message": "VLM response was not valid JSON; no correction was applied."})
                    break
                schema_errors = validate_schema(model_json, "agent-turn.schema.json")
                if schema_errors:
                    response["status"] = "model_response_invalid"
                    response["diagnostics"].append({"code": "MODEL_RESPONSE_INVALID", "severity": "warning", "message": "; ".join(e["message"] for e in schema_errors)})
                    break
                response["explanation"] = model_json["explanation"]
                response["evidence_refs"] = model_json["evidence_refs"]
                unknown_evidence = set(response["evidence_refs"]) - set(context["known_evidence_refs"])
                if unknown_evidence:
                    response["status"] = "model_response_invalid"
                    response["diagnostics"].append({"code": "UNKNOWN_MODEL_EVIDENCE", "severity": "warning", "message": "VLM cited evidence refs not present in the session: " + ", ".join(sorted(unknown_evidence))})
                    break
                calls = model_json["tool_calls"][:MAX_TOOL_CALLS]
                for call in calls:
                    try:
                        result = registry.invoke(call)
                    except (ValueError, TypeError) as exc:
                        result = {"call_id": call.get("call_id", "invalid"), "tool": call.get("tool", "unknown"),
                                  "result": {"ok": False, "error": str(exc)}, "execution_seconds": 0.0}
                    response["tool_results"].append(result)
                    previous_results.append(result)
                    response["latencies"]["tool_execution_seconds"] += result.get("execution_seconds", 0.0)
                    if call.get("tool") == "propose_correction" and result.get("result", {}).get("candidate_id"):
                        candidate_id = result["result"]["candidate_id"]
                        validation_call = _call("validate_candidate", {"candidate_id": candidate_id})
                        validation_result = registry.invoke(validation_call); response["tool_results"].append(validation_result)
                        response["latencies"]["tool_execution_seconds"] += validation_result["execution_seconds"]
                        if validation_result["result"].get("simulation_ready"):
                            sim_call = _call("simulate_candidate", {"candidate_id": candidate_id})
                            sim_start = time.perf_counter(); sim_result = registry.invoke(sim_call)
                            response["latencies"]["simulation_seconds"] += time.perf_counter() - sim_start
                            response["tool_results"].append(sim_result)
                            response["latencies"]["tool_execution_seconds"] += sim_result["execution_seconds"]
                            render_call = _call("render_candidate", {"candidate_id": candidate_id})
                            render_result = registry.invoke(render_call); response["tool_results"].append(render_result)
                            response["latencies"]["tool_execution_seconds"] += render_result["execution_seconds"]
                        response["candidate"] = {"candidate_id": candidate_id, "circuit": registry.candidate,
                            "validation": validation_result["result"], "simulation": _last_result(response, "simulate_candidate"),
                            "schematic": _last_result(response, "render_candidate")}
                        response["approval_required"] = True
                        response["status"] = "candidate_for_approval"
                        break
                if response["candidate"] or not calls: break
                # A fresh targeted crop produced by a tool can accompany the
                # global image in the one bounded follow-up inference.
                for entry in response["tool_results"]:
                    crop = entry.get("result", {}).get("crop_artifact")
                    if crop and crop not in image_paths: image_paths.append(crop)
            response["agent_iterations"] = response["latencies"]["model_inference_count"]
        elif need_visual:
            response["status"] = "vlm_not_configured"
            response["explanation"] = "Visual evidence is needed, but no local VLM adapter is configured. No correction was inferred."
        response["latencies"]["total_seconds"] = time.perf_counter() - start
        return response


def _call(tool, arguments): return {"call_id": "agent-" + uuid.uuid4().hex[:8], "tool": tool, "arguments": arguments}


def _last_result(response, tool):
    for item in reversed(response["tool_results"]):
        if item["tool"] == tool: return item["result"]
    return None
