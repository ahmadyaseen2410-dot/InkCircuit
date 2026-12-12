"""Deterministic, dependency-free SVG schematic previews from circuit nets."""
from html import escape
from .graph import CircuitGraph


def render_svg(circuit, highlights=None, title="Circuit schematic"):
    highlights = highlights or {}
    graph = CircuitGraph(circuit)
    nodes = list(graph.nodes)
    node_x = {node: 100 + i * 170 for i, node in enumerate(nodes)}
    comps = circuit.get("components", [])
    width = max(360, 200 + 170 * max(1, len(nodes)))
    height = max(180, 90 + 100 * max(1, len(comps)))
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img">',
           '<style>text{font:13px Arial,sans-serif;fill:#172033}.wire{stroke:#536579;stroke-width:2;fill:none}.bus{stroke:#aab6c5;stroke-width:1.5}.symbol{stroke:#25364a;stroke-width:2;fill:#fff}.changed{stroke:#d33a2c!important;stroke-width:3!important}.node{fill:#087e8b}.ground{stroke:#263238;stroke-width:2}</style>',
           f'<text x="18" y="24" font-weight="bold">{escape(title)}</text>']
    for node, x in node_x.items():
        ys = [70 + i * 100 for i, c in enumerate(comps) for t in c.get("terminals", []) if t.get("node_id") == node]
        if ys:
            out.append(f'<line class="bus" x1="{x}" y1="{min(ys)}" x2="{x}" y2="{max(ys)}"/>')
        label = escape(str(node)) + (" (GND)" if graph.nodes[node].get("ground") else "")
        out.append(f'<text x="{x}" y="48" text-anchor="middle">{label}</text>')
        if graph.nodes[node].get("ground"):
            out.append(f'<path class="ground" d="M{x-10} {height-22}h20 M{x-7} {height-17}h14 M{x-4} {height-12}h8"/>')
    changed_components = set(highlights.get("components", []))
    changed_nets = set(highlights.get("nodes", []))
    for i, comp in enumerate(comps):
        y = 70 + i * 100
        terms = comp.get("terminals", [])
        cid = escape(str(comp.get("id", "?")))
        if len(terms) != 2 or any(t.get("node_id") not in node_x for t in terms):
            out.append(f'<text x="18" y="{y+5}" fill="#b00020">{cid}: incomplete terminal mapping</text>'); continue
        xa, xb = node_x[terms[0]["node_id"]], node_x[terms[1]["node_id"]]
        if xa == xb: xa -= 55; xb += 55
        left, right = sorted((xa, xb)); cx = (left + right) / 2
        cls = "symbol changed" if comp.get("id") in changed_components else "symbol"
        out.append(f'<line class="wire {"changed" if terms[0].get("node_id") in changed_nets else ""}" x1="{xa}" y1="{y}" x2="{cx-30}" y2="{y}"/>')
        out.append(f'<line class="wire {"changed" if terms[1].get("node_id") in changed_nets else ""}" x1="{cx+30}" y1="{y}" x2="{xb}" y2="{y}"/>')
        kind = comp.get("type")
        if kind == "resistor":
            out.append(f'<path class="{cls}" d="M{cx-30} {y}l8 -10 8 20 8 -20 8 20 8 -20 8 10"/>')
        elif kind == "capacitor":
            out.append(f'<path class="{cls}" d="M{cx-7} {y-18}v36 M{cx+7} {y-18}v36"/>')
        elif kind in {"voltage.dc", "voltage_source", "current.dc", "current_source"}:
            out.append(f'<circle class="{cls}" cx="{cx}" cy="{y}" r="22"/>')
            out.append(f'<text x="{cx}" y="{y+5}" text-anchor="middle">{"+ −" if "voltage" in kind else "→"}</text>')
        elif kind == "inductor":
            out.append(f'<path class="{cls}" d="M{cx-30} {y}c0 -20 15 -20 15 0s15 20 15 0 15 -20 15 0 15 20 15 0"/>')
        else:
            out.append(f'<rect class="{cls}" x="{cx-30}" y="{y-16}" width="60" height="32" rx="4"/>')
            out.append(f'<text x="{cx}" y="{y+4}" text-anchor="middle">{escape(str(kind))}</text>')
        value = comp.get("value")
        unit = comp.get("unit") or ""
        value_text = "?" if value is None else f"{value:g} {unit}"
        out.append(f'<text x="{cx}" y="{y+37}" text-anchor="middle">{cid} · {escape(value_text)}</text>')
    out.append("</svg>")
    return "\n".join(out)


def render_pair(original, corrected, changed_components=(), changed_nodes=()):
    original_svg = render_svg(original, {"components": changed_components, "nodes": changed_nodes}, "Original circuit · changes highlighted")
    corrected_svg = render_svg(corrected, {"components": changed_components, "nodes": changed_nodes}, "Corrected circuit · changes highlighted")
    return original_svg, corrected_svg
