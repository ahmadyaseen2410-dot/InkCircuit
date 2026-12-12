# Isolation strategy

- The project root is `C:\Users\Ahmad Yaseen A\Desktop\InkCircuit_Diagnosis`.
- All new source, schemas, examples, environment metadata, logs, and future artifacts belong under this root.
- Existing InkCircuit source, configuration, outputs, environments, models, and processes are read only and outside the write path.
- The Phase 1 environment is project-local. Its Python base executable is a read-only reference to the existing Python 3.9.13 runtime at `InkCircuit_V2\.runtime\python39`; the project does not alter that runtime or reuse its package directories.
- Phase 1 has no server process, port, host API calls, file watcher, or shared output directory.
- Future integration uses staged opaque artifacts and a versioned JSON boundary. Host-side approval controls whether any candidate correction is applied.
- Model downloads and third-party package installation are deferred. The VLM adapter is only a protocol at this stage.
