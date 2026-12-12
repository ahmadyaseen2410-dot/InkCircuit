"""Model-independent future visual observation port; Phase 5 runs no model."""
from typing import Any, Dict, List, Protocol


class VisualEvidenceProvider(Protocol):
    def observe(self, image_artifact: str, context: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Return schema-valid image-grounded observations with evidence refs/confidence."""
