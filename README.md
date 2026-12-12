# InkCircuit Final

This project contains the active web recognition, circuit editing, diagnosis, graph repair, and Ngspice workflow in one directory. It runs locally and writes jobs, caches, logs, and temporary files inside this directory.

## Start

From PowerShell in this directory:

```powershell
.\Install-Dependencies.ps1
.\Start-InkCircuit.ps1
```

Open `http://127.0.0.1:8787`. The startup script refuses to use an occupied port. After the older 8785 application is retired with approval, start the final application with:

```powershell
.\Start-InkCircuit.ps1 -Port 8785
```

`Install-Dependencies.ps1` configures the bundled Python 3.9 and Python 3.12 environments after a move and verifies the copied Torch, OpenCV, Ultralytics, PARSeq source, checkpoints, and Ngspice 47. It does not download packages or models. Run it while this application is stopped if the directory has moved.

## Layout

- `inkcircuit_web/`: HTTP server, commands, diagnosis bridge, frontend, tests.
- `ass_comp.py`, `lite_connectivity.py`, `crossover_connectivity.py`, `auto_simulate.py`, `visual_simulate.py`: active pipeline stages.
- `third_party/parseq-main/`, `modela/weights/`: local OCR source and trained checkpoints.
- `.venv/`, `runtime/python39/`: project-local recognition Python and packages.
- `diagnosis_module/`: graph correction engine, its Python 3.12 environment, Ngspice 47, tests, fixtures, and phase reports.
- `outputs/web_jobs/`: saved jobs from the optimization application and older working applications.
- `benchmarks/`: simple, medium, and complex image fixtures and scripts.
- `history/`: complete Git metadata snapshots from V1 and V2. Full legacy worktrees and uncommitted files are also in the separate recovery backup.
- `verification_artifacts/`, `FINAL_VERIFICATION_RESULTS.*`: consolidation verification outputs.

## Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s .\inkcircuit_web\tests -v
.\diagnosis_module\.venv\Scripts\python.exe -m unittest discover -s .\diagnosis_module\testing -p 'test_phase*.py' -v
.\.venv\Scripts\python.exe .\benchmarks\run_benchmarks.py --port 8787 --repetitions 1
```

The image benchmark writes new jobs and `FINAL_VERIFICATION_RESULTS.json` / `.csv` inside this project. It does not overwrite the optimization baseline files.

## Scope and limits

The web pipeline uses YOLOv10x, PARSeq, OpenCV connectivity, graph validation, and Ngspice DC operating point analysis. Confirmation is required for ambiguous graph repairs. Successful simulation does not prove that inferred connections match the drawing. The diagnosis VLM remains unavailable; no VLM weights are bundled. The original image current-flow visualization is retained for successful recognition jobs; the correction path currently produces a corrected static schematic and electrical results, not a regenerated corrected current-flow animation.

See `FINAL_CONSOLIDATION_REPORT.md` for the backup, verification, and cleanup approval procedure.
