
import re
import json
from pathlib import Path

folder = Path("outputs/simulation")
log = (folder / "simulation.log").read_text()

number = r"([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)"

nodes = {"0": 0.0}

for name, value in re.findall(
    rf"^\s*(n\d+)\s+{number}\s*$", log, re.M
):
    nodes[name.upper()] = float(value)

current = float(re.search(
    rf"v1#branch\s+{number}", log
).group(1))

voltage_drop = nodes["N3"] - nodes["N1"]

results = {
    "analysis": "DC operating point",
    "status": "success",
    "nodes": nodes,
    "components": {
        "V1": {
            "voltage_V": nodes["N3"],
            "current_A": current,
            "power_W": nodes["N3"] * current
        },
        "R1": {
            "resistance_ohm": 220,
            "voltage_V": voltage_drop,
            "current_A": voltage_drop / 220,
            "power_W": voltage_drop**2 / 220
        },
        "D1": {
            "voltage_V": nodes["N1"],
            "current_A": -current,
            "power_W": nodes["N1"] * -current
        }
    }
}

(folder / "simulation_results.json").write_text(
    json.dumps(results, indent=4)
)

print(json.dumps(results, indent=4))
print("\nSimulation results saved successfully")

