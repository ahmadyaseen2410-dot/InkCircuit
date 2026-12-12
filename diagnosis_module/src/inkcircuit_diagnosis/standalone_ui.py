"""Dependency-free localhost testing UI; never imports InkCircuit_Command."""
import argparse
import base64
import json
import math
import mimetypes
import threading
import time
import uuid
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

from .adapters.inkcircuit_command import adapt_command_outputs
from .agent.context import PROJECT_DIR
from .agent.tools import ToolRegistry
from .agent.vlm import Qwen3VL4BAdapter
from .engine.operations import set_value, assign_ground
from .engine.validation import diagnose_circuit
from .engine.graph import CircuitGraph
from .verification.root_cause import RootCauseVerifier

STATIC_DIR = Path(__file__).resolve().parent / "web_static"
SAMPLE_DIR = PROJECT_DIR / "testing" / "fixtures" / "inkcircuit-command-copied"
ARTIFACT_DIR = PROJECT_DIR / "artifacts" / "standalone-ui"
MAX_IMAGE_BYTES = 16 * 1024 * 1024
MAX_REQUEST_BYTES = 32 * 1024 * 1024


class UIError(ValueError): pass


class DiagnosisUIServer:
    def __init__(self, project_dir=PROJECT_DIR, artifacts_dir=ARTIFACT_DIR):
        self.project_dir = Path(project_dir).resolve()
        self.artifacts_dir = Path(artifacts_dir).resolve()
        self.sessions = {}
        self.lock = threading.RLock()

    def sample_bundle(self):
        if not SAMPLE_DIR.is_dir(): raise UIError("No copied InkCircuit_Command sample bundle is installed.")
        load = lambda name: json.loads((SAMPLE_DIR / name).read_text(encoding="utf-8"))
        image = SAMPLE_DIR / "input.jpg"
        return {"recognition": load("recognition.json"), "circuit_graph": load("circuit_graph.json"),
                "review": load("review.json"), "simulation_results": load("simulation_results.json"),
                "job": load("job.json"), "image": {"name": image.name, "mime": "image/jpeg",
                "data": base64.b64encode(image.read_bytes()).decode("ascii")}}

    def analyze(self, payload):
        total_start = time.perf_counter()
        if not isinstance(payload, dict): raise UIError("Request must be a JSON object.")
        adapter_start = time.perf_counter()
        image = self._save_image(payload.get("image"))
        adapted = adapt_command_outputs(payload.get("recognition"), payload.get("circuit_graph"),
            payload.get("review"), payload.get("simulation_results"), payload.get("job"),
            image_artifact=image["relative_path"] if image else None)
        adapter_seconds = time.perf_counter() - adapter_start
        circuit = adapted["circuit"]
        validation_start = time.perf_counter()
        diagnostics = diagnose_circuit(circuit)
        validation_seconds = time.perf_counter() - validation_start
        verification_start = time.perf_counter()
        verification = RootCauseVerifier().verify(circuit, visual_observations=(),
                                                   simulation=adapted["upstream_simulation"])
        verification_seconds = time.perf_counter() - verification_start
        session_id = uuid.uuid4().hex
        render_start = time.perf_counter()
        original_svg = self._write_svg(session_id, "original", circuit, [])
        render_seconds = time.perf_counter() - render_start
        model_dir = self.project_dir / "models" / "Qwen3-VL-4B-Instruct"
        model_status = {"model": Qwen3VL4BAdapter.MODEL_ID, "available": False,
                        "status": "deferred; this interface does not run VLM inference",
                        "weights_present": model_dir.is_dir(), "inference_executed": False}
        session = {"session_id": session_id, "original": deepcopy(circuit), "active": deepcopy(circuit),
                   "candidate": None, "approved": False, "history": [], "adapted": adapted,
                   "diagnostics": diagnostics, "verification": verification,
                   "original_svg": original_svg, "candidate_svg": None, "candidate_result": None,
                   "image": image, "model_status": model_status,
                   "ui_latencies": {"adapter_seconds": adapter_seconds, "validation_seconds": validation_seconds,
                       "verification_seconds": verification_seconds, "original_render_seconds": render_seconds,
                       "total_seconds": time.perf_counter() - total_start}}
        with self.lock: self.sessions[session_id] = session
        return self._public_session(session)

    def prepare_candidate(self, payload):
        total_start = time.perf_counter()
        session = self._session(payload.get("session_id"))
        component_id = str(payload.get("component_id", ""))
        try: value = float(payload.get("value"))
        except (TypeError, ValueError): raise UIError("Enter a numeric component value.")
        if not math.isfinite(value): raise UIError("Component value must be finite.")
        unit = str(payload.get("unit", "")).strip()
        if not unit: raise UIError("Enter the unit for the new value.")
        known = {c.get("id") for c in session["active"].get("components", [])}
        if component_id not in known: raise UIError("Unknown component ID: " + component_id)
        edits = [{"operation": "set_value", "args": [component_id, value, unit],
                  "rationale": "Explicit user-entered standalone test correction.",
                  "evidence_refs": ["user:explicit-correction"], "confidence": 1.0}]
        ground_node = payload.get("ground_node")
        if ground_node:
            edits.append({"operation": "assign_ground", "args": [str(ground_node)],
                          "rationale": "Explicit user-selected reference node.",
                          "evidence_refs": ["user:explicit-correction"], "confidence": 1.0})
        proposal = {"explanation": "User-directed candidate edit. This is not a vision-based finding.",
                    "evidence_refs": ["user:explicit-correction"], "corrections": edits, "needs_review": True}
        context = {"known_evidence_refs": sorted(set(session["verification"].get("evidence_refs", [])) | {"user:explicit-correction"})}
        artifact_dir = self.artifacts_dir / session["session_id"]
        registry = ToolRegistry(session["active"], context, artifacts_dir=artifact_dir)
        proposal_result = registry.invoke({"call_id": "ui-proposal", "tool": "propose_correction", "arguments": {"proposal": proposal}})
        candidate = proposal_result.get("result", {}).get("candidate_id")
        if not candidate: raise UIError(proposal_result.get("result", {}).get("error", "Candidate correction was rejected."))
        validated = registry.invoke({"call_id": "ui-validate", "tool": "validate_candidate", "arguments": {"candidate_id": candidate}})["result"]
        # Do not simulate a graph whose recognized source/diode orientation is absent.
        blockers = _simulation_input_blockers(registry.candidate)
        if validated.get("simulation_ready") and not blockers:
            simulated = registry.invoke({"call_id": "ui-simulate", "tool": "simulate_candidate", "arguments": {"candidate_id": candidate}})["result"]
        else:
            simulated = {"status": "not_run", "engine": "ngspice", "analysis": "op", "measurements": [],
                         "diagnostics": blockers or [d["message"] for d in validated.get("diagnostics", []) if d["severity"] in {"error", "critical"}]}
        rendered = registry.invoke({"call_id": "ui-render", "tool": "render_candidate", "arguments": {"candidate_id": candidate}})["result"]
        candidate_svg_path = Path(rendered["schematic_artifact"])
        candidate_svg = candidate_svg_path.read_text(encoding="utf-8") if candidate_svg_path.is_file() else None
        session["candidate"] = deepcopy(registry.candidate)
        session["candidate_svg"] = candidate_svg
        session["candidate_result"] = {"candidate_id": candidate, "proposal": proposal,
            "tool_proposal": proposal_result["result"], "validation": validated,
            "simulation": simulated, "schematic": rendered,
            "latencies": {"proposal_seconds": proposal_result.get("execution_seconds", 0.0),
                "validation_seconds": next((item["seconds"] for item in registry.timings if item["tool"] == "validate_candidate"), 0.0),
                "simulation_seconds": next((item["seconds"] for item in registry.timings if item["tool"] == "simulate_candidate"), 0.0),
                "render_seconds": next((item["seconds"] for item in registry.timings if item["tool"] == "render_candidate"), 0.0),
                "total_seconds": time.perf_counter() - total_start},
            "approval_ready": bool(validated.get("valid") and simulated.get("status") == "succeeded"),
            "approval_status": "pending"}
        session["approved"] = False
        return self._public_session(session)

    def action(self, payload):
        session = self._session(payload.get("session_id")); action = payload.get("action")
        if action == "approve":
            if not session.get("candidate") or not session.get("candidate_result", {}).get("approval_ready"):
                raise UIError("Approval is disabled: candidate must validate and produce real Ngspice results first.")
            session["history"].append(deepcopy(session["active"]))
            session["active"] = deepcopy(session["candidate"]); session["approved"] = True
            session["candidate_result"]["approval_status"] = "approved in standalone session"
        elif action == "reject":
            if session.get("candidate_result"):
                session["candidate_result"]["approval_status"] = "rejected"
                session["candidate_result"]["approval_ready"] = False
            session["candidate"] = None; session["candidate_svg"] = None; session["approved"] = False
        elif action == "undo":
            if session["history"]:
                session["active"] = session["history"].pop()
            else:
                session["active"] = deepcopy(session["original"])
            session["candidate"] = None; session["candidate_svg"] = None; session["candidate_result"] = None
            session["approved"] = False
        else: raise UIError("Unsupported action.")
        return self._public_session(session)

    def _save_image(self, image):
        if not image: return None
        if not isinstance(image, dict) or not isinstance(image.get("data"), str): raise UIError("Invalid image upload payload.")
        mime = image.get("mime", "application/octet-stream")
        ext = mimetypes.guess_extension(mime) or ".img"
        if ext not in {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif"}: raise UIError("Unsupported image MIME type.")
        try: raw = base64.b64decode(image["data"], validate=True)
        except (ValueError, base64.binascii.Error) as exc: raise UIError("Image is not valid base64.") from exc
        if not raw or len(raw) > MAX_IMAGE_BYTES: raise UIError("Image must be between 1 byte and 16 MiB.")
        # Session name is generated before this path, not taken from client input.
        session_folder = self.artifacts_dir / ("upload-" + uuid.uuid4().hex)
        session_folder.mkdir(parents=True, exist_ok=False)
        file_path = session_folder / ("original" + ext)
        file_path.write_bytes(raw)
        rel = file_path.relative_to(self.project_dir).as_posix()
        return {"relative_path": rel, "name": str(image.get("name", file_path.name))[:160], "mime": mime,
                "preview_data": "data:%s;base64,%s" % (mime, image["data"])}

    def _write_svg(self, session_id, label, circuit, changed):
        from .engine.schematic import render_svg
        folder = self.artifacts_dir / session_id
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / (label + ".svg")
        path.write_text(render_svg(circuit, {"components": changed}, label.title() + " imported circuit"), encoding="utf-8")
        return path.read_text(encoding="utf-8")

    def _session(self, session_id):
        if not isinstance(session_id, str): raise UIError("Missing session id.")
        with self.lock: session = self.sessions.get(session_id)
        if session is None: raise UIError("Unknown or expired standalone session.")
        return session

    def _public_session(self, session):
        circuit = session["active"]
        graph = CircuitGraph(circuit)
        sim = session["adapted"]["upstream_simulation"]
        if session.get("candidate_result"):
            display_sim = session["candidate_result"]["simulation"]
        else: display_sim = sim
        return {"session_id": session["session_id"], "source_summary": session["adapted"]["source_summary"],
            "components": circuit.get("components", []), "nodes": list(graph.nodes.values()),
            "connected_groups": graph.connected_components(),
            "diagnostics": session["diagnostics"], "adapter_diagnostics": session["adapted"]["adapter_diagnostics"],
            "root_cause": session["verification"], "vlm": session["model_status"],
            "upstream_simulation": sim, "simulation": display_sim,
            "candidate": session.get("candidate_result"), "approved": session["approved"],
            "original_svg": session["original_svg"], "candidate_svg": session["candidate_svg"],
            "original_image": session["image"].get("preview_data") if session.get("image") else None,
            "image_name": session["image"].get("name") if session.get("image") else None,
            "latencies": {**session.get("ui_latencies", {}), **session["verification"].get("latencies", {}),
                **((session.get("candidate_result") or {}).get("latencies", {}))}}


def _simulation_input_blockers(circuit):
    blockers = []
    ground = [n.get("id") for n in circuit.get("nodes", []) if n.get("ground") is True]
    if len(ground) != 1: blockers.append("Ngspice was not run: choose exactly one reference ground explicitly.")
    for component in circuit.get("components", []):
        kind = component.get("type"); terminals = component.get("terminals", [])
        expected = {"voltage.dc": ("positive", "negative"), "voltage_source": ("positive", "negative"),
                    "current.dc": ("from", "to"), "current_source": ("from", "to"), "diode": ("anode", "cathode")}.get(kind)
        if expected and len(terminals) == 2 and tuple(t.get("role") for t in terminals) != expected:
            blockers.append(f"Ngspice was not run: {component.get('id')} terminal polarity/orientation is missing or unverified.")
    return blockers


def make_handler(application):
    class Handler(BaseHTTPRequestHandler):
        server_version = "InkCircuitDiagnosisUI/1.0"

        def do_GET(self):
            route = urlparse(self.path).path
            if route == "/":
                self._send(200, (STATIC_DIR / "index.html").read_bytes(), "text/html; charset=utf-8"); return
            if route == "/api/status":
                self._json(200, {"status": "ready", "host": "127.0.0.1", "port": self.server.server_port,
                    "vlm": {"status": "deferred; no VLM inference is run by this interface", "weights_downloaded": False}}); return
            if route == "/api/sample":
                try: self._json(200, application.sample_bundle())
                except (OSError, ValueError) as exc: self._json(404, {"error": str(exc)})
                return
            self._json(404, {"error": "not found"})

        def do_POST(self):
            route = urlparse(self.path).path
            try:
                payload = self._read_json()
                if route == "/api/analyze": result = application.analyze(payload)
                elif route == "/api/candidate": result = application.prepare_candidate(payload)
                elif route == "/api/action": result = application.action(payload)
                else: self._json(404, {"error": "not found"}); return
                self._json(200, result)
            except (UIError, ValueError, KeyError, TypeError, OSError) as exc:
                self._json(400, {"error": str(exc)})

        def _read_json(self):
            try: length = int(self.headers.get("Content-Length", "0"))
            except ValueError: raise UIError("Invalid Content-Length.")
            if length <= 0 or length > MAX_REQUEST_BYTES: raise UIError("Request size is invalid or exceeds 32 MiB.")
            try: return json.loads(self.rfile.read(length).decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc: raise UIError("Request body must be UTF-8 JSON.") from exc

        def _json(self, status, payload):
            data = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self._send(status, data, "application/json; charset=utf-8")

        def _send(self, status, data, content_type):
            self.send_response(status); self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data))); self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(data)

        def log_message(self, fmt, *args): print("[diagnosis-ui] " + fmt % args)
    return Handler


def serve(host="127.0.0.1", port=8765):
    if host not in {"127.0.0.1", "localhost"}: raise ValueError("The testing interface only binds to loopback.")
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(DiagnosisUIServer()))
    print(f"InkCircuit Diagnosis standalone UI: http://127.0.0.1:{port}")
    try: server.serve_forever()
    except KeyboardInterrupt: pass
    finally: server.server_close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1"); parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv); serve(args.host, args.port)


if __name__ == "__main__": main()
