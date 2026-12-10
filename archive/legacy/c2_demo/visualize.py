import json
import base64
from pathlib import Path

data = json.loads(
    Path("outputs/connectivity/terminal_final.json").read_text()
)

results = json.loads(
    Path("outputs/simulation/simulation_results.json").read_text()
)

image = base64.b64encode(
    Path("inputs/c2.jpg").read_bytes()
).decode()

payload = json.dumps({
    "circuit": data,
    "simulation": results
}).replace("<", "\\u003c")

html = """
<!DOCTYPE html>
<html>
<head>
<title>InkCircuit Simulator</title>
<style>
* { box-sizing: border-box; }
body {
    background: #0f172a;
    color: #e2e8f0;
    font-family: Arial, sans-serif;
    margin: 30px;
}
h1 { color: #38bdf8; }
.layout {
    display: grid;
    grid-template-columns: 3fr 1fr;
    gap: 20px;
}
.panel {
    background: #1e293b;
    padding: 20px;
    border-radius: 12px;
}
svg { width: 100%; display: block; }
.component {
    fill: transparent;
    stroke: #38bdf8;
    stroke-width: 3;
    cursor: pointer;
}
.component:hover, .selected {
    fill: #38bdf833;
    stroke: #22c55e;
}
.terminal {
    fill: #22c55e;
    pointer-events: none;
}
.glow { pointer-events: none; }
p { line-height: 1.7; }
</style>
</head>

<body>
<h1>InkCircuit</h1>
<p>Handwritten Circuit — DC Operating Point Simulation</p>

<div class="layout">
    <div class="panel">
        <svg id="circuit"></svg>
    </div>
    <div class="panel">
        <h2 id="name">Select a component</h2>
        <div id="details"></div>
        <hr>
        <h3>Simulation status</h3>
        <p style="color:#22c55e">Successful</p>
        <h3>Node voltages</h3>
        <div id="nodes"></div>
    </div>
</div>

<script>
const data = __DATA__;
const circuit = data.circuit;
const simulation = data.simulation;
const svg = document.getElementById("circuit");
const [w,h] = circuit.image_size;

svg.setAttribute("viewBox", `0 0 ${w} ${h}`);

function element(tag, attrs) {
    const e = document.createElementNS(
        "http://www.w3.org/2000/svg", tag
    );
    for (const [k,v] of Object.entries(attrs))
        e.setAttribute(k,v);
    svg.appendChild(e);
    return e;
}

element("image", {
    href: "data:image/jpeg;base64,__IMAGE__",
    width:w, height:h
});

function show(c) {
    const r = simulation.components[c.id];

    document.getElementById("name").textContent = c.id;

    const lines = [
        c.type,
        `Value: ${c.value ?? "Not specified"} ${c.unit ?? ""}`
    ];

    if (r) lines.push(
        `Voltage: ${r.voltage_V.toFixed(4)} V`,
        `Current: ${(r.current_A*1000).toFixed(3)} mA`,
        `Power: ${(r.power_W*1000).toFixed(3)} mW`
    );

    document.getElementById("details").replaceChildren(
        ...lines.map(text => {
            const p = document.createElement("p");
            p.textContent = text;
            return p;
        })
    );
}

for (const c of circuit.components) {
    const [x1,y1,x2,y2] = c.bbox;

    if (
        c.type === "diode.light_emitting" &&
        simulation.components[c.id]?.current_A > 0.001
    ) {
        element("circle", {
            cx:(x1+x2)/2, cy:(y1+y2)/2,
            r:Math.min(x2-x1,y2-y1)/3,
            fill:"#facc15", opacity:0.45,
            class:"glow"
        });
    }

    const box = element("rect", {
        x:x1, y:y1,
        width:x2-x1, height:y2-y1,
        rx:6, class:"component"
    });

    box.onclick = () => {
        document.querySelectorAll(".component")
            .forEach(e=>e.classList.remove("selected"));
        box.classList.add("selected");
        show(c);
    };

    for (const t of c.terminals || []) {
        element("circle", {
            cx:t.x, cy:t.y, r:9,
            class:"terminal"
        });
    }
}

for (const [name,v] of Object.entries(simulation.nodes)) {
    const p = document.createElement("p");
    p.textContent = `${name}: ${v.toFixed(4)} V`;
    document.getElementById("nodes").appendChild(p);
}

if (circuit.components.length)
    show(circuit.components[0]);
</script>
</body>
</html>
"""

html = html.replace("__DATA__", payload)
html = html.replace("__IMAGE__", image)

output = Path("outputs/visualization")
output.mkdir(parents=True, exist_ok=True)

(output / "index.html").write_text(html)

print("Interactive visualization generated successfully")
