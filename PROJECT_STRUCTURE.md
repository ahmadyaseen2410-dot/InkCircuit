# InkCircuit project structure

## Active execution path

1. `inkcircuit_web/static/index.html`, `app.css` and `app.js` provide the upload interface, job polling, diagnostics and export views. They are served by `inkcircuit_web/server.py`, a Python HTTP server that uses Pillow to validate and normalize uploads.
2. The server puts each normalized image in a unique `outputs/web_jobs/<id>/` directory and sends its relative path on stdin to `ass_comp.py`. That script uses Ultralytics and PyTorch for the fine-tuned YOLO detector and vendored PARSeq with torchvision for OCR. It writes `outputs/ocr/results/<id>.json` using the upload stem. The server verifies the source and dimensions.
3. The server calls `lite_connectivity.py --image … --meta … --min-wire 0.035 --output …`. OpenCV and NumPy reconstruct wire nets and contacts. `crossover_connectivity.py` handles crossover pairing. The output is a candidate graph, review diagnostics and an overlay.
4. `auto_simulate.py --graph … --simulate` checks the graph and emits a SPICE netlist. With an eligible graph, it calls `ngspice -b` and records the operating-point status. Blocked graphs stop before rendering.
5. `inkcircuit_web/digital_simulate.py` imports the simulator's netlist and type definitions and the handwritten renderer's electrical and log helpers. The server invokes it and `visual_simulate.py` on the exact successful run and publishes exports through the job API.

`inkcircuit_web` is the web package selected by `docker-compose.web.yml`. The extracted `InkCircuit_Web_UI/` directory was empty, and the ZIP was a distribution copy of the same package. Existing job records establish prior use of the package. The Compose overlay and Windows launcher expect the base `docker-compose.yml` and Dockerfile, which are absent from this checkout. The direct module entry point is `python -m inkcircuit_web.server --host 127.0.0.1 --port 8080` from the repository root, using the existing Python environment and an Ngspice executable on PATH.

## Layout

| Path | Purpose |
|---|---|
| `inkcircuit_web/static/`, `inkcircuit_web/tests/` | Served frontend and HTTP/orchestration fixture tests |
| `assets/meta/`, `modela/`, `third_party/parseq-main/` | OCR charset, trained weights and vendored PARSeq |
| `inputs/` | Local images and annotation sidecars |
| Root detector, OCR, connectivity and simulation scripts | Active engine and standalone diagnostics |
| `inkcircuit.py`, `stage3_junctions.py`, `review_simulate.py` | Alternate HCD, junction detection and reviewed simulation workflows |
| `outputs/` | Active job history, OCR, graph and review artifacts, benchmark results and experiments |
| `archive/legacy/` | Earlier OCR and connectivity versions and fixed-input simulation scripts |
| `archive/packages/`, `archive/diagnostics/`, `archive/generated/` | Original web ZIP, historical logs and standalone preview output |
| `.venv/` | Existing Windows CPU environment |

## Fixed paths and sample assumptions

- `ass_comp.py` uses `~/Desktop/Inkcircuit` for PARSeq and the charset, and resolves model and output paths from its current directory. The web server runs child processes with the project root as their working directory.
- The optional Docker compatibility code expects `/app` and creates links beneath the container user's Desktop and `/home/yaseen/Desktop` when enabled. The Compose mount also uses `/app`.
- `detect.py` and `test_finetuned.py` hardcode `inputs/c2.jpg` and fixed output names. `preprocess.py` hardcodes `inputs/circuit1.jpg` and writes `inputs/enhanced.jpg`.
- The archived `visualize.py` embeds `c2.jpg` and reads fixed graph and simulation JSON paths. Its companion `extract_simu.py` assumes V1, R1, D1, N1, N3 and a 220 Ω resistor. `gen_netlist.py` reads the fixed reviewed connectivity graph and assumes a battery with a negative terminal.
- The alternate `inkcircuit.py` includes a compatibility branch for the manually verified c2 graph schema. It defaults to a sibling `HCD_reference` checkout and rewrites HCD run paths into its selected output location. `stage3_junctions.py`, `test_ocr.py` and the archived OCR adapter also default to a Desktop HCD checkout.
- The standalone digital and handwritten renderers default to historical `outputs/lite*` trees. Active web jobs pass an explicit run directory.

