"""SPICE translation and isolated ngspice subprocess adapter."""
import math
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from .graph import CircuitGraph

PROJECT_DIR = Path(__file__).resolve().parents[3]


class SimulationError(RuntimeError):
    pass


class NgspiceAdapter:
    def __init__(self, executable=None, timeout_seconds=20):
        bundled = PROJECT_DIR / "runtime" / "ngspice-47" / "Spice64" / "bin" / "ngspice_con.exe"
        self.executable = str(executable) if executable else (str(bundled) if bundled.is_file() else shutil.which("ngspice"))
        self.timeout_seconds = timeout_seconds

    def simulate(self, circuit):
        if not self.executable or not Path(self.executable).is_file():
            return {"status": "unsupported", "engine": "ngspice", "analysis": "op", "measurements": [],
                    "diagnostics": ["Ngspice executable is unavailable; install or configure an independent executable."]}
        try:
            netlist, node_map, current_vectors = generate_netlist(circuit)
        except (ValueError, KeyError) as exc:
            return {"status": "unsupported", "engine": "ngspice", "analysis": "op", "measurements": [], "diagnostics": [str(exc)]}
        runtime_dir = PROJECT_DIR / ".runtime"
        runtime_dir.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="inkdiag-spice-", dir=runtime_dir) as temp:
            work = Path(temp); input_path = work / "circuit.cir"; log_path = work / "ngspice.log"
            input_path.write_text(netlist, encoding="ascii")
            try:
                run = subprocess.run([self.executable, "-b", "-o", str(log_path), str(input_path)],
                                     # Keep the simulator working directory in this isolated
                                     # project's temporary workspace. The Windows executable
                                     # resolves its DLLs beside the executable; supported models
                                     # here are built-in SPICE primitives.
                                     cwd=work,
                                     capture_output=True, text=True, timeout=self.timeout_seconds,
                                     check=False, shell=False)
            except subprocess.TimeoutExpired:
                return _failed("Ngspice timed out after %s seconds." % self.timeout_seconds)
            except OSError as exc:
                return _failed("Ngspice could not be started: %s" % exc)
            output = "\n".join([run.stdout or "", run.stderr or "", log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""])
            if run.returncode != 0:
                tail = output[-1200:].strip()
                return _failed("Ngspice exited with code %s.%s" % (run.returncode, (" " + tail) if tail else ""))
            if re.search(r"(?im)^\s*(?:fatal\s+)?error\s*:", output):
                return _failed("Ngspice reported an analysis error: " + output[-1200:].strip())
            measurements = _parse_measurements(output, node_map, current_vectors)
            if not measurements:
                return _failed("Ngspice returned no parseable operating-point measurements; see simulator diagnostics.")
            return {"status": "succeeded", "engine": "ngspice", "analysis": "op", "measurements": measurements,
                    "diagnostics": []}


def generate_netlist(circuit):
    graph = CircuitGraph(circuit)
    ground = next((n["id"] for n in circuit.get("nodes", []) if n.get("ground") is True), None)
    if ground is None: raise ValueError("Cannot generate netlist without exactly one reference ground.")
    if sum(1 for n in circuit.get("nodes", []) if n.get("ground") is True) != 1:
        raise ValueError("Cannot generate netlist with multiple reference grounds.")
    node_map = {}; used_nodes = {"0"}
    for index, node_id in enumerate(graph.nodes):
        if node_id == ground:
            node_map[node_id] = "0"; continue
        candidate = _safe_name(node_id, "n", index); base = candidate; suffix = 2
        while candidate.lower() in used_nodes:
            candidate = (base[:27] + "_" + str(suffix)); suffix += 1
        used_nodes.add(candidate.lower()); node_map[node_id] = candidate
    names = set(); lines = ["InkCircuit Diagnosis generated operating-point netlist"]
    currents = []
    for index, component in enumerate(circuit.get("components", [])):
        cid, kind = component.get("id", ""), component.get("type")
        name = _safe_name(cid, "x", index)
        if name.lower() in names: raise ValueError("Component identifiers collide after SPICE normalization: " + cid)
        names.add(name.lower())
        terminals = component.get("terminals", [])
        if len(terminals) != 2: raise ValueError("Unsupported terminal mapping for component " + cid)
        node_ids = [t.get("node_id") for t in terminals]
        if any(n not in node_map for n in node_ids): raise ValueError("Unresolved terminal node on component " + cid)
        a, b = (node_map[n] for n in node_ids)
        value = component.get("value")
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError("Missing or invalid value for component " + cid)
        value = _si_value(component)
        if kind == "resistor":
            _positive(value, cid); lines.append(f"R{name} {a} {b} {value:.12g}"); currents.append((cid, f"@r{name}[i]"))
        elif kind in {"voltage.dc", "voltage_source"}:
            lines.append(f"V{name} {a} {b} DC {value:.12g}"); currents.append((cid, f"i(v{name})"))
        elif kind in {"current.dc", "current_source"}:
            lines.append(f"I{name} {a} {b} DC {value:.12g}"); currents.append((cid, f"@i{name}[current]"))
        elif kind == "capacitor":
            _positive(value, cid); lines.append(f"C{name} {a} {b} {value:.12g}"); currents.append((cid, f"@c{name}[i]"))
        elif kind == "inductor":
            _positive(value, cid); lines.append(f"L{name} {a} {b} {value:.12g}"); currents.append((cid, f"@l{name}[i]"))
        elif kind == "diode":
            model = component.get("attributes", {}).get("model")
            if not isinstance(model, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", model):
                raise ValueError(f"Diode {cid} requires an explicit available SPICE model name.")
            lines.append(f"D{name} {a} {b} {model}"); currents.append((cid, f"@d{name}[i]"))
        else: raise ValueError(f"No SPICE mapping is implemented for component type {kind!r} ({cid}).")
    model_lines = []
    for component in circuit.get("components", []):
        attrs = component.get("attributes", {})
        model_text = attrs.get("model_definition") if isinstance(attrs, dict) else None
        if model_text:
            model_lines_check = model_text.splitlines() if isinstance(model_text, str) else []
            if not model_lines_check or not all(re.fullmatch(r"\s*\.model\s+[A-Za-z][A-Za-z0-9_]*\s+[A-Za-z][A-Za-z0-9_]*.*", x, re.I) for x in model_lines_check):
                raise ValueError("Unsafe or invalid SPICE model definition.")
            model_lines.extend(model_text.splitlines())
    lines.extend(model_lines)
    lines += [".options savecurrents", ".control", "set noaskquit", "op"]
    for node_id, spice_node in node_map.items():
        if spice_node != "0": lines.append(f"print v({spice_node})")
    for _, expression in currents: lines.append(f"print {expression}")
    lines += ["quit", ".endc", ".end"]
    return "\n".join(lines) + "\n", node_map, currents


def _parse_measurements(output, nodes, currents):
    measurements = []
    for original, mapped in nodes.items():
        if mapped == "0": measurements.append({"kind": "node_voltage", "reference": original, "value": 0.0, "unit": "V"})
    vectors = [("node_voltage", original, "v(" + mapped + ")") for original, mapped in nodes.items() if mapped != "0"]
    vectors += [("branch_current", cid, expression) for cid, expression in currents]
    for kind, ref, expr in vectors:
        pattern = re.compile(re.escape(expr) + r"\s*=\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)", re.I)
        match = pattern.search(output)
        if match:
            value = float(match.group(1))
            if math.isfinite(value): measurements.append({"kind": kind, "reference": ref, "value": value, "unit": "V" if kind == "node_voltage" else "A"})
    return measurements


def _safe_name(original, fallback, index):
    text = re.sub(r"[^A-Za-z0-9_]", "_", str(original))
    if not text or not text[0].isalpha(): text = fallback + text
    return text[:32] or f"{fallback}{index}"


def _positive(value, component_id):
    if value <= 0: raise ValueError(f"Passive component {component_id} must have a positive value.")


def _si_value(component):
    kind, unit = component.get("type"), (component.get("unit") or "").strip()
    dimension = "resistance" if kind == "resistor" else "voltage" if kind in {"voltage.dc", "voltage_source"} else "current" if kind in {"current.dc", "current_source"} else "capacitance" if kind == "capacitor" else "inductance" if kind == "inductor" else None
    if not unit: return float(component["value"])
    normalized = unit.replace("Ω", "Ω").replace("μ", "µ").replace(" ", "")
    factors = {
        "resistance": {"ohm": 1, "ohms": 1, "Ω": 1, "kΩ": 1e3, "kohm": 1e3, "kOhm": 1e3, "MΩ": 1e6, "Mohm": 1e6},
        "voltage": {"V": 1, "mV": 1e-3, "kV": 1e3},
        "current": {"A": 1, "mA": 1e-3, "µA": 1e-6, "uA": 1e-6},
        "capacitance": {"F": 1, "mF": 1e-3, "µF": 1e-6, "uF": 1e-6, "nF": 1e-9, "pF": 1e-12},
        "inductance": {"H": 1, "mH": 1e-3, "µH": 1e-6, "uH": 1e-6},
    }
    if dimension is None: raise ValueError(f"Component type {kind!r} has no supported SPICE unit mapping.")
    mapping = factors[dimension]
    if normalized not in mapping: raise ValueError(f"Unsupported unit {unit!r} for component {component.get('id')} ({dimension}).")
    return float(component["value"]) * mapping[normalized]


def _failed(message):
    return {"status": "failed", "engine": "ngspice", "analysis": "op", "measurements": [], "diagnostics": [message]}
