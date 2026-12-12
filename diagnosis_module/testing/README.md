# Independent Phase 1 testing

Run the local structural contract check:

```powershell
.\.venv\Scripts\python.exe -m inkcircuit_diagnosis validate examples\valid-circuit.json
```

This checks required identifiers, terminal structure, duplicate IDs, finite numeric values, and referenced nodes. It does not implement full JSON Schema evaluation, electrical constraint validation, model inference, simulation, or schematic rendering. It opens only the provided JSON file and starts no server.
