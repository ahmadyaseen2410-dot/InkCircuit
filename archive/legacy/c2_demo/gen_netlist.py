import json
from pathlib import Path

graph = json.loads(
    Path("outputs/connectivity/circuit_graph_verified.json").read_text()
)

output = Path("outputs/simulation")
output.mkdir(parents=True, exist_ok=True)

ground = next(
    t["node"]
    for c in graph["components"]
    if c["type"] == "voltage.battery"
    for t in c["connections"]
    if t["role"] == "negative"
)

def node(n):
    return "0" if n == ground else n

lines = ["* InkCircuit - Generated SPICE Netlist"]

for c in graph["components"]:

    cid = c["id"]
    value = c["value"]

    roles = {
        t["role"]: node(t["node"])
        for t in c["connections"]
    }

    nodes = [node(t["node"]) for t in c["connections"]]

    if c["type"] == "voltage.battery":
        lines.append(
            f"{cid} {roles['positive']} {roles['negative']} DC {value}"
        )

    elif c["type"] == "resistor":
        lines.append(f"{cid} {nodes[0]} {nodes[1]} {value}")

    elif c["type"] == "diode.light_emitting":
        lines.append(
            f"{cid} {roles['anode']} {roles['cathode']} LED_MODEL"
        )

    else:
        raise ValueError(f"Unsupported component: {c['type']}")

lines.extend([
    ".model LED_MODEL D(IS=1e-18 N=2 RS=5)",
    ".op",
    ".end"
])

netlist = "\n".join(lines) + "\n"

(output / "circuit.cir").write_text(netlist)

print(netlist)
print("Netlist generated successfully")
