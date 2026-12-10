# InkCircuit — Web workspace

A local, responsive browser interface for the existing InkCircuit pipeline. This upgrade is additive: it does not replace the recognition, crossover, connectivity, SPICE or handwritten-visualization scripts. It includes the digital renderer from the previous upgrade as a fallback.

## Installation (Windows CMD, Docker Desktop)

1. Extract this ZIP into the existing project directory, so `docker-compose.web.yml` is beside the original `docker-compose.yml` and `Dockerfile`, and `inkcircuit_web/` is a new folder.
2. Start Docker Desktop. Make sure its disk image location has enough free space (D: was recommended for this project).
3. In the project CMD:

```cmd
cd /d "%USERPROFILE%\Desktop\Inkcircuit"
docker compose -f docker-compose.yml -f docker-compose.web.yml config
docker compose -f docker-compose.yml -f docker-compose.web.yml up --build
```

Open **http://localhost:8080** in a browser after the console prints the workspace URL. Leave the terminal running. Upload an image, then choose **Process & simulate**. The initial CPU recognition step can take time. Stop with Ctrl+C. `start_inkcircuit.cmd` is an alternative to the last command.

For subsequent starts without changes to the base image, omit `--build`. If port 8080 is occupied, change the host side of the port mapping in `docker-compose.web.yml` (e.g. `127.0.0.1:8090:8080`) and use that host port in the browser.

## What the backend runs

One upload creates one unique run under `outputs/web_jobs/<id>/`.

1. Validate JPEG/PNG/WebP (12 MB max, 16 MP max), normalize orientation and transparency, and store a uniquely named JPEG.
2. `ass_comp.py` receives the image path on stdin. Read its unique `outputs/ocr/results/<id>.json` and verify source identity and dimensions.
3. `lite_connectivity.py --image ... --meta ... --min-wire 0.035 --output ...` executes the installed connectivity implementation (V3 if already installed).
4. `auto_simulate.py --graph ... --simulate` performs the original review gating and Ngspice DC analysis. Require a fresh `simulated_unverified` status; no reuse of stale results.
5. The existing digital renderer generates `digital_simulation.html`, `digital_schematic.svg`, and `digital_topology.json`. The existing handwritten renderer generates `visual_simulation.html` from the exact successful run. Render failures are reported separately.

The UI exposes upload, preview, stage progress, detection/connection table, diagnostics, interactive simulation views, exports and recent runs. Files persist in the existing mounted `outputs/` folder. Only one processing job runs at a time to avoid CPU/RAM overload. No cloud/API service, Node.js, external frontend dependency or additional Python package is needed beyond the existing Docker image (Pillow is already required).

The overlay mounts the new web code read-only and exposes only host loopback port 8080. The model and existing input mounts remain read-only. The server creates compatibility symlinks **inside the container only** for the original Ubuntu HCD_reference/InkCircuit paths if they do not already exist; this does not rewrite `ass_comp.py`. Do not expose this local, unauthenticated prototype to the public internet.

## Tests and troubleshooting

Run the included adapter/API fixture tests from the project directory (no real inference is performed):

```cmd
docker compose -f docker-compose.yml -f docker-compose.web.yml run --rm inkcircuit python -m unittest inkcircuit_web.tests.test_web -v
```

For an actual smoke test, upload the existing `inputs/c2.jpg` in the browser. Confirm all five stages complete and both simulation tabs work. Next test multiple images with different topologies and a known invalid/unsupported circuit to ensure a rejected graph does not produce a new simulation. A successful DC simulation is still based on unverified recognized topology and polarity assumptions.

If the page says setup incomplete, check the listed model/source paths or the base Docker build. Ngspice is bundled for this checkout under `third_party/ngspice/Spice64/bin/` and is detected automatically. For another install, add its folder to `PATH` or set `NGSPICE_EXE` to the full path of `ngspice.exe` before starting the backend (for example, `$env:NGSPICE_EXE='C:\Program Files\ngspice\bin\ngspice.exe'` in PowerShell). Restart the backend after changing either setting. The health check and simulation runner use the same executable lookup. If recognition fails, download the pipeline log. The adapter uses the known stdin and stem-based OCR output contract; the complete Windows `ass_comp.py` source and trained model files were not available in the development environment, so this contract must be validated on the user's installation. No fabricated results are substituted for failures. If the OCR CLI writes to a different path or uses different input handling, adapt only the recognition stage in `inkcircuit_web/server.py` after inspecting the actual script.

## Verification performed during development

- 11 HTTP/API and job-orchestration unit tests passed using explicit fixture stages.
- A separate integration test passed using the actual existing `auto_simulate.py`, `visual_simulate.py`, and bundled digital renderer, with fixture recognition/connectivity and a fixture Ngspice executable/output. A deliberately blocked graph produced no digital simulation.
- Frontend JavaScript syntax check passed. Browser DOM tests passed with controlled mock API responses (upload selection, submission/poll, metrics, view tabs, component selection, animation controls and responsive width). A direct live-browser HTTP connection was blocked by the development environment's browser policy; the actual HTTP API was tested separately.
- Windows Docker build, actual YOLO/PARSeq inference, actual Ngspice execution, and the complete live browser-to-Docker pipeline remain unverified here.

Limitations inherited from the current engine: DC operating point only; supported two-terminal components; generic diode models; inferred polarity; unresolved crossings or unsupported components may prevent simulation. No circuit editor or live parameter changes are added in this version. The generated schematic reproduces the validated candidate graph, not independently verified physical connectivity.
