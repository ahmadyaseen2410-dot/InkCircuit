"""Ports for replaceable perception, tool, simulation, and rendering adapters."""
from typing import Any, Dict, Protocol


class VisionLanguageAdapter(Protocol):
    def inspect(self, image_artifact: str, context: Dict[str, Any]) -> Dict[str, Any]:
        """Return image-grounded observations with evidence references and confidence."""


class ToolAdapter(Protocol):
    def invoke(self, tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Invoke one allowlisted, schema-validated diagnosis tool."""


class CircuitSimulator(Protocol):
    def simulate(self, circuit: Dict[str, Any]) -> Dict[str, Any]:
        """Return actual simulator outputs or an explicit not-run/failure result."""


class SchematicRenderer(Protocol):
    def render(self, circuit: Dict[str, Any], measurements: Dict[str, Any]) -> Dict[str, Any]:
        """Return an artifact reference and renderer diagnostics."""
