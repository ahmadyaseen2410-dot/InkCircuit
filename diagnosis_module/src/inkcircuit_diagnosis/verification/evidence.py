"""Collect provenance-preserving evidence from recognition, graph, diagnostics and simulation."""
from ..engine.graph import CircuitGraph
from ..engine.validation import diagnose_circuit
from ..schema_validation import validate as validate_schema


class EvidenceError(ValueError): pass


class EvidenceCollector:
    def collect(self, circuit, visual_observations=(), simulation=None):
        known_refs = set()
        if circuit.get("image_artifact"): known_refs.add(str(circuit["image_artifact"]))
        entries = []
        for component in circuit.get("components", []):
            refs = [str(x) for x in component.get("evidence_refs", [])]
            known_refs.update(refs)
            entries.append({"evidence_id": "recognition:" + str(component.get("id", "?")), "source": "recognition",
                "kind": "component", "claim": "Recognized component %s as %s." % (component.get("id"), component.get("type")),
                "evidence_refs": refs, "target_refs": [str(component.get("id", "?"))], "confidence": component.get("confidence"), "data": component})
        for index, observation in enumerate(circuit.get("observations", [])):
            if not isinstance(observation, dict): continue
            ref = observation.get("evidence_ref")
            if ref: known_refs.add(str(ref))
            entries.append({"evidence_id": "observation:%d" % index, "source": "recognition_ocr",
                "kind": str(observation.get("kind", "observation")),
                "claim": str(observation.get("text") or observation.get("kind", "Image observation")),
                "evidence_refs": [str(ref)] if ref else [], "target_refs": [],
                "confidence": observation.get("confidence"), "data": observation})
        for index, constraint in enumerate(circuit.get("constraints", [])):
            if not isinstance(constraint, dict): continue
            refs = constraint.get("evidence_refs", [])
            if constraint.get("evidence_ref"): refs = list(refs) + [constraint["evidence_ref"]]
            refs = [str(x) for x in refs]; known_refs.update(refs)
            entries.append({"evidence_id": "design_intent:%d" % index, "source": "circuit_constraint",
                "kind": str(constraint.get("kind", constraint.get("rule_id", "design_constraint"))),
                "claim": str(constraint.get("description") or constraint.get("message") or "Cited circuit design constraint."),
                "evidence_refs": refs, "target_refs": [str(constraint.get("component_id"))] if constraint.get("component_id") else [],
                "confidence": constraint.get("confidence"), "data": constraint})
        graph = CircuitGraph(circuit)
        for component in circuit.get("components", []):
            for terminal in component.get("terminals", []):
                entries.append({"evidence_id": "connectivity:%s.%s" % (component.get("id"), terminal.get("id")),
                    "source": "recognized_graph", "kind": "terminal_connection",
                    "claim": "%s.%s connects to node %s." % (component.get("id"), terminal.get("id"), terminal.get("node_id")),
                    "evidence_refs": [str(x) for x in component.get("evidence_refs", [])],
                    "target_refs": [str(component.get("id")), str(terminal.get("id"))],
                    "confidence": component.get("confidence"), "data": {"node_id": terminal.get("node_id")}})
        diagnostics = diagnose_circuit(circuit)
        for index, diagnostic in enumerate(diagnostics):
            refs = [str(x) for x in diagnostic.get("evidence_refs", [])]
            known_refs.update(refs)
            entries.append({"evidence_id": "diagnostic:%d" % index, "source": "electrical_validation",
                "kind": diagnostic["code"], "claim": diagnostic["message"], "evidence_refs": refs,
                "target_refs": diagnostic.get("component_refs", []), "confidence": diagnostic.get("confidence"), "data": diagnostic})
        entries.append({"evidence_id": "graph:groups", "source": "recognized_graph", "kind": "connectivity_groups",
            "claim": "Graph traversal found %d connected component group(s)." % len(graph.connected_components()),
            "evidence_refs": [], "target_refs": [], "confidence": None,
            "data": {"connected_groups": graph.connected_components()}})
        visuals = []
        for index, visual in enumerate(visual_observations or ()):
            errors = validate_schema(visual, "visual-observation.schema.json")
            if errors: raise EvidenceError("invalid visual observation: " + "; ".join(item["message"] for item in errors))
            refs = [str(x) for x in visual["evidence_refs"]]
            if not set(refs).issubset(known_refs):
                raise EvidenceError("visual observation references evidence not registered by the circuit: " + ", ".join(sorted(set(refs)-known_refs)))
            visual_entry = {"evidence_id": "visual:" + visual["observation_id"], "source": "visual_provider",
                "kind": visual["kind"], "claim": visual["claim"], "evidence_refs": refs,
                "target_refs": visual["target_refs"], "confidence": visual["confidence"], "data": visual["attributes"]}
            entries.append(visual_entry); visuals.append(visual_entry)
        sim = simulation or {}
        if sim:
            entries.append({"evidence_id": "simulation:status", "source": "ngspice", "kind": "simulation_status",
                "claim": "Ngspice status: %s." % sim.get("status", "unknown"), "evidence_refs": [], "target_refs": [],
                "confidence": 1.0 if sim.get("status") in {"succeeded", "failed", "unsupported"} else None,
                "data": {"status": sim.get("status"), "analysis": sim.get("analysis"), "engine": sim.get("engine")}})
            for index, item in enumerate(sim.get("measurements", [])):
                entries.append({"evidence_id": "simulation:measurement:%d" % index, "source": "ngspice", "kind": item.get("kind", "measurement"),
                    "claim": "%s %s measured %s %s." % (item.get("kind"), item.get("reference"), item.get("value"), item.get("unit")),
                    "evidence_refs": [], "target_refs": [str(item.get("reference", ""))], "confidence": 1.0, "data": item})
            for index, message in enumerate(sim.get("diagnostics", [])):
                entries.append({"evidence_id": "simulation:diagnostic:%d" % index, "source": "ngspice", "kind": "simulator_diagnostic",
                    "claim": str(message), "evidence_refs": ["simulation:diagnostic:%d" % index], "target_refs": [], "confidence": 1.0,
                    "data": {"message": str(message)}})
        return {"items": entries, "visual_items": visuals, "diagnostics": diagnostics,
                "known_evidence_refs": sorted(known_refs), "connected_groups": graph.connected_components()}
