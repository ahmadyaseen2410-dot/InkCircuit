"""Small circuit graph helpers; terminals are incidences on named nets."""
from collections import defaultdict, deque


class CircuitGraph:
    def __init__(self, circuit):
        self.circuit = circuit
        self.nodes = {n["id"]: n for n in circuit.get("nodes", [])}
        self.terminals_by_node = defaultdict(list)
        self.terminals = {}
        for component in circuit.get("components", []):
            for terminal in component.get("terminals", []):
                key = (component["id"], terminal["id"])
                self.terminals[key] = terminal
                if terminal.get("node_id") is not None:
                    self.terminals_by_node[terminal["node_id"]].append(key)

    def neighbors(self, component_id):
        result = set()
        for c in self.circuit.get("components", []):
            if c["id"] == component_id:
                for t in c.get("terminals", []):
                    for other_id, _ in self.terminals_by_node.get(t.get("node_id"), []):
                        if other_id != component_id:
                            result.add(other_id)
        return result

    def connected_components(self):
        unseen = {c["id"] for c in self.circuit.get("components", [])}
        groups = []
        while unseen:
            start = unseen.pop(); group = {start}; queue = deque([start])
            while queue:
                current = queue.popleft()
                for neighbor in self.neighbors(current) & unseen:
                    unseen.remove(neighbor); group.add(neighbor); queue.append(neighbor)
            groups.append(sorted(group))
        return groups

    def reachable(self, source, target):
        return any(source in group and target in group for group in self.connected_components())
