"""Local InkCircuit web adapter. Runs existing CLI stages, never fabricates simulation data."""
import argparse
import io
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit, unquote
from PIL import Image, ImageOps, UnidentifiedImageError
from inkcircuit_web.runtime import ngspice_executable
from inkcircuit_web.commands import parse as parse_command, apply as apply_command
from inkcircuit_web.component_review import clean_recognition, edit_component

ROOT = Path(__file__).resolve().parent.parent
STATIC = Path(__file__).resolve().parent / 'static'
MAX_UPLOAD = 12 * 1024 * 1024
MAX_PIXELS = 16_000_000
STAGES = ['recognition', 'connectivity', 'simulation', 'digital', 'handwritten']
ACTIVE = {'queued', 'running'}
FILES = {'input.jpg': 'image/jpeg', 'recognition.json': 'application/json',
         'connectivity.jpg': 'image/jpeg', 'circuit_graph.json': 'application/json',
         'review.json': 'application/json', 'circuit.cir': 'text/plain; charset=utf-8',
         'simulation.log': 'text/plain; charset=utf-8', 'digital_simulation.html': 'text/html; charset=utf-8',
         'digital_schematic.svg': 'image/svg+xml', 'digital_topology.json': 'application/json',
         'simulation_results.json': 'application/json',
         'corrected_schematic.svg': 'image/svg+xml', 'corrected_circuit.cir': 'text/plain; charset=utf-8',
         'correction_simulation_results.json': 'application/json',
         'visual_simulation.html': 'text/html; charset=utf-8', 'pipeline.log': 'text/plain; charset=utf-8'}


def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


class StageError(Exception):
    pass


class Workspace:
    def __init__(self, root=ROOT):
        self.root = Path(root).resolve()
        self.jobs = self.root / 'outputs' / 'web_jobs'
        self.jobs.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.active = None
        # A process restart cannot continue an in-flight subprocess chain.
        for path in self.jobs.glob('*/job.json'):
            try:
                data = load(path)
                if data.get('status') in ACTIVE:
                    data.update(status='failed', message='Server restarted during processing. Upload again.', updated=now())
                    save(path, data)
            except (OSError, ValueError):
                logging.warning('Unreadable job: %s', path)

    def health(self):
        required = ['ass_comp.py', 'lite_connectivity.py', 'crossover_connectivity.py', 'auto_simulate.py',
                    'visual_simulate.py', 'third_party/parseq-main/hubconf.py',
                    'assets/meta/parseq_charset.txt', 'modela/weights/yolo/finetuned.pt',
                    'modela/weights/parseq/best_parseq.pt']
        missing = [name for name in required if not (self.root / name).is_file()]
        if not ngspice_executable():
            missing.append('ngspice executable (install it or set NGSPICE_EXE)')
        return {'ready': not missing, 'missing': missing, 'busy': self.active is not None,
                'mode': 'DC operating point', 'version': '1.0'}

    def get(self, job):
        # Serialize metadata reads with update()/submit() atomic replacements.
        # Windows can briefly deny a reader while the destination is replaced.
        with self.lock:
            if not re.fullmatch(r'[a-f0-9]{32}', job):
                raise FileNotFoundError()
            data = load(self.jobs / job / 'job.json')
            candidate = self.jobs / job / 'diagnosis_candidate.json'
            data['diagnosis_candidate'] = load(candidate) if candidate.is_file() else None
        # Older failed runs can contain suggestions created before graph previews
        # were added. Refresh only that stale diagnosis once; never rerun recognition.
        diagnosis = data.get('diagnosis') or {}
        stale_preview = any(
            option.get('preview_svg') is None
            for suggestion in diagnosis.get('suggestions', [])
            for key in ('candidate_nodes', 'candidate_components')
            for option in suggestion.get(key, [])
        )
        if (stale_preview and data.get('diagnosis_candidate') is None
                and data.get('status') in {'blocked', 'failed', 'partial'}):
            try:
                refreshed = self.diagnose_failed_job(job, {
                    'diagnostics': data.get('errors', []),
                    'engine_failed': data.get('status') == 'failed'})
                if refreshed.get('status') == 'ready':
                    data['diagnosis'] = refreshed
            except (StageError, OSError, ValueError, KeyError, TypeError):
                # Keep the stored diagnosis visible if optional preview refresh fails.
                logging.exception('Unable to refresh stale correction previews for %s', job)
        return data

    def update(self, job, **changes):
        with self.lock:
            data = load(self.jobs / job / 'job.json')
            data.update(changes, updated=now())
            save(self.jobs / job / 'job.json', data)

    def diagnosis_bridge(self, payload, timeout=45):
        diagnosis_root = Path(os.environ.get('INKCIRCUIT_DIAGNOSIS_ROOT', self.root / 'diagnosis_module')).resolve()
        python = Path(os.environ.get('INKCIRCUIT_DIAGNOSIS_PYTHON', diagnosis_root / 'runtime' / 'cpython-3.12-windows-x86_64-none' / 'python.exe'))
        bridge = self.root / 'inkcircuit_web' / 'diagnosis_bridge.py'
        if not python.is_file() or not bridge.is_file():
            raise StageError('Optional diagnosis runtime is unavailable; the original circuit workflow remains available.')
        env = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONPATH=str(diagnosis_root / 'src'))
        started = time.perf_counter()
        try:
            process = subprocess.run([str(python), str(bridge)], cwd=diagnosis_root,
                input=json.dumps(payload, ensure_ascii=False, allow_nan=False), encoding='utf-8',
                capture_output=True, timeout=timeout, check=False, env=env)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise StageError('Optional diagnosis bridge failed: ' + str(exc)) from exc
        elapsed = time.perf_counter() - started
        if process.returncode:
            raise StageError('Optional diagnosis bridge exited with code ' + str(process.returncode))
        try:
            result = json.loads(process.stdout)
        except ValueError as exc:
            raise StageError('Optional diagnosis bridge returned invalid JSON.') from exc
        result.setdefault('timings', {})['command_bridge_seconds'] = elapsed
        result['timings']['total_with_bridge_seconds'] = elapsed
        if result.get('ok') is False and result.get('error'):
            raise StageError(result['error'])
        return result

    def diagnose_failed_job(self, job, failure, graph_override=None):
        started = time.perf_counter()
        folder = self.jobs / job
        graph = folder / 'connectivity' / job / 'circuit_graph.json'
        required = (folder / 'recognition.json', graph)
        if not all(path.is_file() for path in required):
            result = {'status': 'unavailable', 'classification': 'UNCERTAIN',
                'explanation': 'Recognition or electrical graph output is missing; diagnosis was not inferred.',
                'diagnostics': [], 'suggestions': [], 'timings': {}}
        else:
            try:
                result = self.diagnosis_bridge({'mode': 'diagnose',
                    'recognition': load(folder / 'recognition.json'), 'circuit_graph': graph_override or load(graph),
                    'review': load(folder / 'connectivity' / job / 'review.json') if (folder / 'connectivity' / job / 'review.json').is_file() else {},
                    'job': load(folder / 'job.json'), 'failure': failure}, timeout=10)
                result['status'] = 'ready'
            except (StageError, OSError, ValueError, KeyError, TypeError) as exc:
                result = {'status': 'unavailable', 'classification': 'UNCERTAIN',
                    'explanation': 'Optional diagnosis failed safely; the existing simulation error remains available.',
                    'diagnostics': [], 'suggestions': [], 'error': str(exc), 'timings': {}}
        result.setdefault('timings', {})['command_diagnosis_total_seconds'] = time.perf_counter() - started
        self.update(job, diagnosis=result)
        return result

    def apply_diagnosis_candidate(self, job, correction):
        with self.lock:
            if self.active:
                raise StageError('A circuit is processing. Retry the inline correction when it finishes.')
        folder = self.jobs / job
        graph_path = folder / 'connectivity' / job / 'circuit_graph.json'
        if not graph_path.is_file(): raise StageError('This run has no recognized electrical graph.')
        job_data = self.get(job)
        if not job_data.get('diagnosis'):
            raise StageError('Diagnosis is available only after a validation or simulation failure.')
        request = {'mode': 'candidate', 'recognition': load(folder / 'recognition.json'),
            'circuit_graph': load(graph_path),
            'review': load(graph_path.parent / 'review.json') if (graph_path.parent / 'review.json').is_file() else {},
            'job': load(folder / 'job.json'), 'correction': correction}
        result = self.diagnosis_bridge(request, timeout=90)
        if not result.get('ok'):
            raise StageError(result.get('error', 'Correction candidate was rejected.'))
        if result.get('simulation', {}).get('analysis') != 'op':
            raise StageError('No confirmed Ngspice operating-point result was returned.')
        save(folder / 'diagnosis_candidate.json', result)
        (folder / 'corrected_schematic.svg').write_text(result['schematic_svg'], encoding='utf-8')
        (folder / 'corrected_circuit.cir').write_text(result['netlist'], encoding='utf-8')
        save(folder / 'correction_simulation_results.json', result['simulation'])
        files = list(dict.fromkeys(job_data.get('files', []) + ['corrected_schematic.svg',
            'corrected_circuit.cir', 'correction_simulation_results.json']))
        self.update(job, diagnosis_candidate_ready=True, files=files)
        return self.get(job)

    def undo_diagnosis_candidate(self, job):
        folder = self.jobs / job
        for name in ('diagnosis_candidate.json', 'corrected_schematic.svg', 'corrected_circuit.cir',
                     'correction_simulation_results.json'):
            path = folder / name
            if path.is_file(): path.unlink()
        current = self.get(job)
        files = [name for name in current.get('files', []) if name not in {
            'corrected_schematic.svg', 'corrected_circuit.cir', 'correction_simulation_results.json'}]
        self.update(job, diagnosis_candidate_ready=False, files=files)
        return self.get(job)

    def list(self):
        result = []
        for path in self.jobs.glob('*/job.json'):
            try:
                d = load(path)
                result.append({k: d.get(k) for k in ('id', 'filename', 'created', 'status', 'message')})
            except (OSError, ValueError):
                continue
        return sorted(result, key=lambda d: d['created'] or '', reverse=True)[:12]

    def submit(self, raw, filename):
        with self.lock:
            if self.active:
                raise StageError('A circuit is already being processed. Open the active run or retry when it completes.')
            health = self.health()
            if not health['ready']:
                raise StageError('Missing runtime resources: ' + ', '.join(health['missing']))
            # Decode and re-encode: never trust extension or original filename as a filesystem path.
            decode_started = time.perf_counter()
            try:
                with Image.open(io.BytesIO(raw)) as im:
                    if im.format not in ('JPEG', 'PNG', 'WEBP'):
                        raise ValueError('Use a JPEG, PNG or WebP image.')
                    if im.width * im.height > MAX_PIXELS or min(im.size) < 32:
                        raise ValueError('Image must be at least 32 × 32 pixels and at most 16 megapixels.')
                    im = ImageOps.exif_transpose(im).convert('RGBA')
                    rgb = Image.new('RGB', im.size, 'white')
                    rgb.paste(im, mask=im.getchannel('A'))
            except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as e:
                raise ValueError('This file is not a readable JPEG, PNG or WebP image.') from e
            decode_seconds = time.perf_counter() - decode_started
            job = uuid.uuid4().hex
            folder = self.jobs / job
            folder.mkdir()
            try:
                input_save_started = time.perf_counter()
                rgb.save(folder / (job + '.jpg'), quality=95, subsampling=0)
                # Retain only a normalized JPEG as the processing input.
                shutil.copyfile(folder / (job + '.jpg'), folder / 'input.jpg')
                data = dict(id=job, filename=Path(filename.replace('\\', '/')).name[:160] or 'circuit.jpg',
                            status='queued', stage=None, completed=[], message='Queued', created=now(), updated=now(),
                            width=rgb.width, height=rgb.height, files=['input.jpg'], components=[], nodes=0,
                            errors=[], warnings=[], notes=[], profiling={'image_decode_normalize_seconds': decode_seconds,
                                'input_save_copy_seconds': time.perf_counter() - input_save_started})
                (folder / 'pipeline.log').touch()
                data['files'].append('pipeline.log')
                save(folder / 'job.json', data)
            except Exception:
                shutil.rmtree(folder, ignore_errors=True)
                raise
            self.active = job
            threading.Thread(target=self.process, args=(job,), daemon=True).start()
            return data

    def call(self, folder, stage, script, args=(), stdin=None, timeout=300, check=True):
        profile_path = folder / ('profile_' + re.sub(r'[^a-z0-9]+', '_', stage.lower()).strip('_') + '.json')
        env = dict(os.environ, PYTHONUNBUFFERED='1', PYTHONIOENCODING='utf-8',
                   PYTHONPATH=str(self.root) + os.pathsep + os.environ.get('PYTHONPATH', ''),
                   OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2',
                   INKCIRCUIT_PROFILE_FILE=str(profile_path))
        command = [sys.executable, str(script), *map(str, args)]
        logpath = folder / 'pipeline.log'
        with logpath.open('ab') as log:
            log.write(('\n=== ' + stage + ' ===\n').encode())
            log.flush()
            call_started = time.perf_counter()
            try:
                p = subprocess.run(command, cwd=self.root, input=stdin, encoding='utf-8',
                                   stdout=log, stderr=subprocess.STDOUT, env=env, timeout=timeout)
            except subprocess.TimeoutExpired as e:
                raise StageError(f'{stage} exceeded its time limit ({timeout}s).') from e
        elapsed = time.perf_counter() - call_started
        stage_path = folder / 'profile_stages.json'
        try:
            entries = load(stage_path) if stage_path.is_file() else []
            entries.append({'stage': stage, 'subprocess_seconds': elapsed,
                            'profile_file': profile_path.name if profile_path.is_file() else None})
            save(stage_path, entries)
        except (OSError, ValueError, TypeError):
            logging.exception('Unable to save profiling sidecar for %s', stage)
        if check and p.returncode:
            raise StageError(f'{stage} failed (exit {p.returncode}). See the pipeline log.')
        return p.returncode

    def publish(self, job, source, name):
        # Publish the artifact and its job.json listing as one read-visible step.
        with self.lock:
            if source.is_file():
                target = self.jobs / job / name
                if source.resolve() != target.resolve():
                    shutil.copyfile(source, target)
                files = self.get(job)['files']
                if name not in files:
                    self.update(job, files=files + [name])

    def process(self, job):
        folder = self.jobs / job
        image = folder / (job + '.jpg')
        # The legacy OCR CLI receives the image path on stdin and writes a stem-based JSON.
        # Use a unique stem, explicit metadata path, output root and run folder for every job.
        relative_image = image.relative_to(self.root).as_posix()
        meta = self.root / 'outputs' / 'ocr' / 'results' / (job + '.json')
        outroot = folder / 'connectivity'
        graphdir = outroot / job
        completed = []
        def start(stage, message):
            self.update(job, status='running', stage=stage, message=message, completed=list(completed))
        def done(stage):
            completed.append(stage)
            self.update(job, completed=list(completed))
        try:
            start('recognition', 'Detecting electrical symbols and reading component labels…')
            (meta.parent).mkdir(parents=True, exist_ok=True)
            self.call(folder, 'Recognition', self.root/'ass_comp.py', stdin=relative_image+'\n', timeout=600)
            if not meta.is_file():
                raise StageError('OCR did not create the expected unique results JSON. Check ass_comp.py output naming; see pipeline.log.')
            metadata = load(meta)
            if Path(str(metadata.get('image', '')).replace('\\','/')).name != image.name:
                raise StageError('OCR output does not match the uploaded image.')
            if metadata.get('image_size') != [self.get(job)['width'], self.get(job)['height']]:
                raise StageError('OCR output dimensions do not match the uploaded image.')
            metadata = clean_recognition(metadata)
            save(meta, metadata)
            self.publish(job, meta, 'recognition.json')
            self.update(job, components=metadata.get('components', []),
                        duplicate_detections=metadata.get('duplicate_detections', []),
                        unassigned_texts=metadata.get('unassigned_texts', []))
            done('recognition')
            start('connectivity', 'Reconstructing electrical nodes and wire connections…')
            self.call(folder, 'Connectivity', self.root/'lite_connectivity.py', ['--image', image, '--meta', meta,
                      '--min-wire', '0.035', '--output', outroot], timeout=240)
            graph = load(graphdir/'circuit_graph.json')
            report = load(graphdir/'review.json')
            for name in ('circuit_graph.json', 'review.json', 'connectivity.jpg'):
                self.publish(job, graphdir/name, name)
            components = graph.get('components', [])
            nodes = len({p['node'] for c in components for p in c.get('connections', [])})
            self.update(job, components=components, nodes=nodes, notes=report.get('notes', []))
            done('connectivity')
            start('simulation', 'Validating circuit and running Ngspice DC analysis…')
            rc = self.call(folder, 'Ngspice', self.root/'auto_simulate.py', ['--graph', graphdir/'circuit_graph.json', '--simulate'], timeout=150, check=False)
            statuses = list((graphdir/'simulation_auto').glob('*/status.json'))
            if len(statuses) != 1:
                raise StageError('Expected exactly one new simulation status. See pipeline.log.')
            run = statuses[0].parent
            status = load(statuses[0])
            for name in ('circuit.cir', 'simulation.log'):
                self.publish(job, run/name, name)
            self.update(job, warnings=status.get('assumptions', []), errors=status.get('errors', []))
            if rc or status.get('status') != 'simulated_unverified' or status.get('errors'):
                failed_status = status.get('status')
                failure_messages = list(status.get('errors', []))
                self.update(job, status='blocked' if failed_status=='skipped' else 'failed',
                            message='Simulation stopped: the detected circuit cannot be safely simulated.' if status.get('status')=='skipped' else 'Ngspice did not complete successfully.')
                self.diagnose_failed_job(job, {'diagnostics': failure_messages,
                    'engine_failed': failed_status == 'failed'})
                return
            done('simulation')
            auto = load(run/'circuit_graph_auto.json')
            self.update(job, components=auto['components'])
            start('digital', 'Generating the digital schematic and validating topology…')
            # Reuse the exact digital renderer delivered in the previous upgrade.
            digital = self.root/'digital_simulate.py'
            if not digital.is_file():
                digital = Path(__file__).resolve().parent/'digital_simulate.py'
            digital_error = None
            try:
                self.call(folder, 'Digital schematic', digital, ['--run', run], timeout=180)
                for name in ('digital_simulation.html', 'digital_schematic.svg', 'digital_topology.json', 'simulation_results.json'):
                    if not (run/name).is_file():
                        raise StageError('Digital renderer did not produce ' + name)
                    self.publish(job, run/name, name)
                sim_results = load(run/'simulation_results.json')
                self.update(job, components=sim_results['components'], simulation_results=sim_results)
                done('digital')
            except (StageError, OSError, ValueError) as e:
                digital_error = str(e)
            start('handwritten', 'Rendering simulation on the original image…')
            handwritten_error = None
            try:
                self.call(folder, 'Handwritten view', self.root/'visual_simulate.py', ['--image', image, '--run', run], timeout=240)
                if not (run/'visual_simulation.html').is_file():
                    raise StageError('Handwritten renderer produced no HTML.')
                self.publish(job, run/'visual_simulation.html', 'visual_simulation.html')
                done('handwritten')
            except (StageError, OSError, ValueError) as e:
                handwritten_error = str(e)
            errors = [e for e in (digital_error, handwritten_error) if e]
            self.update(job, status='partial' if errors else 'complete', stage=None, errors=errors,
                        message='DC simulation complete; some views could not be rendered.' if errors else 'DC simulation complete. Review automatic connectivity and polarity assumptions.')
        except (StageError, OSError, ValueError, KeyError, TypeError) as e:
            self.update(job, status='failed', message=str(e), errors=self.get(job)['errors']+[str(e)])
        except Exception:
            logging.exception('Unexpected pipeline failure')
            self.update(job, status='failed', message='Unexpected backend error. Check server and pipeline logs.', errors=['Unexpected backend error.'])
        finally:
            with self.lock:
                self.publish(job, folder/'pipeline.log', 'pipeline.log')
                self.active = None


class Handler(BaseHTTPRequestHandler):
    server_version = 'InkCircuit/1.0'
    def handle_one_request(self):
        self._inkcircuit_request_started = time.perf_counter()
        return super().handle_one_request()

    def log_message(self, fmt, *args):
        logging.info(fmt, *args)

    def send_data(self, status, body, mime, download=None):
        self.send_response(status)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Referrer-Policy', 'no-referrer')
        self.send_header('X-Frame-Options', 'SAMEORIGIN')
        request_started = getattr(self, '_inkcircuit_request_started', None)
        if request_started is not None:
            self.send_header('X-InkCircuit-Server-Ms', f'{(time.perf_counter()-request_started)*1000:.3f}')
        if download:
            self.send_header('Content-Disposition', f'attachment; filename="{download}"')
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def json(self, status, data):
        self.send_data(status, json.dumps(data, ensure_ascii=False, allow_nan=False).encode('utf-8'), 'application/json; charset=utf-8')

    def local_host(self):
        return bool(re.fullmatch(r'(?:localhost|127\.0\.0\.1)(?::\d{1,5})?', self.headers.get('Host', ''), re.I))

    def do_GET(self):
        if not self.local_host():
            self.json(403, {'error': 'Use localhost to access InkCircuit.'}); return
        path = urlsplit(self.path).path
        ws = self.server.workspace
        try:
            if path in ('/', '/app.css', '/app.js'):
                name = {'/':'index.html','/app.css':'app.css','/app.js':'app.js'}[path]
                mime = {'/':'text/html','/app.css':'text/css','/app.js':'text/javascript'}[path]+'; charset=utf-8'
                self.send_data(200, (STATIC/name).read_bytes(), mime); return
            if path == '/api/health':
                self.json(200, ws.health()); return
            if path == '/api/jobs':
                self.json(200, ws.list()); return
            match = re.fullmatch(r'/api/jobs/([a-f0-9]{32})(?:/files/([A-Za-z0-9_.-]+))?', path)
            if match:
                job, name = match.groups()
                with ws.lock:
                    data = ws.get(job)
                    if not name:
                        self.json(200, data); return
                    if name not in FILES:
                        raise FileNotFoundError()
                    if name not in data['files']:
                        status = 409 if data.get('status') in ACTIVE else 404
                        detail = (f"Output '{name}' has not been published yet; job stage is "
                                  f"{data.get('stage') or data.get('status', 'unknown')}." if status == 409 else
                                  f"Output '{name}' was not produced. Job status: {data.get('status', 'unknown')}. "
                                  + ' '.join(data.get('errors') or []))
                        self.json(status, {'error': detail, 'job_id': job,
                            'status': data.get('status'), 'stage': data.get('stage')}); return
                    output_path = ws.jobs / job / name
                    try:
                        body = output_path.read_bytes()
                    except FileNotFoundError:
                        status = 409 if data.get('status') in ACTIVE else 404
                        self.json(status, {'error': f"Output '{name}' is listed but its file is not available; "
                            f"job status: {data.get('status')}.", 'job_id': job,
                            'status': data.get('status'), 'stage': data.get('stage')}); return
                self.send_data(200, body, FILES[name], name if urlsplit(self.path).query=='download=1' else None); return
            raise FileNotFoundError()
        except FileNotFoundError:
            self.json(404, {'error':'Not found'})
        except (ValueError, OSError) as exc:
            logging.exception('GET resource read failed for %s', path)
            if isinstance(exc, OSError):
                detail = exc.strerror or str(exc)
                self.json(503, {'error': f'Result data is temporarily unavailable ({detail}); retry this request.'})
            else:
                self.json(500, {'error': f'Job metadata or output is invalid ({type(exc).__name__}); see isolated backend log.'})

    def handle_circuit_command(self, job):
        ws=self.server.workspace
        try:
            length=int(self.headers.get('Content-Length','0'))
            if length<=0 or length>4096: self.json(400,{'error':'Enter one short command.'}); return
            request=json.loads(self.rfile.read(length)); text=str(request.get('command','')).strip()
            folder=ws.jobs/job; graphpath=folder/'connectivity'/job/'circuit_graph.json'
            if not graphpath.is_file(): self.json(409,{'error':'This run has no recognized circuit graph.'}); return
            original=load(graphpath); action,ops=parse_command(text,original)
            if action=='undo':
                backup=folder/'command_undo.json'
                if not backup.is_file(): self.json(409,{'error':'There is no command change to undo.'}); return
                candidate=load(backup)
            else: candidate=apply_command(original,ops)
            from auto_simulate import prepare
            report=load(graphpath.parent/'review.json') if (graphpath.parent/'review.json').is_file() else {}
            checked,errors,warnings=prepare(candidate,report)
            if errors:
                message='Modification rejected: '+'; '.join(errors)
                ws.diagnose_failed_job(job, {'diagnostics': errors, 'engine_failed': False}, graph_override=candidate)
                self.json(422,{'error':message,'job':ws.get(job)}); return
            if action!='undo': save(folder/'command_undo.json',original)
            else: (folder/'command_undo.json').unlink(missing_ok=True)
            save(graphpath,candidate)
            rc=ws.call(folder,'Command resimulation',ws.root/'auto_simulate.py',['--graph',graphpath,'--simulate'],timeout=120,check=False)
            runs=sorted((graphpath.parent/'simulation_auto').glob('*/status.json'),key=lambda x:x.stat().st_mtime)
            if not runs:
                save(graphpath,original)
                ws.diagnose_failed_job(job, {'diagnostics':['Simulation produced no status.'], 'engine_failed':True}, graph_override=candidate)
                self.json(500,{'error':'Simulation produced no status; previous circuit restored.','job':ws.get(job)}); return
            status=load(runs[-1]); run=runs[-1].parent
            if rc or status.get('status')!='simulated_unverified':
                save(graphpath,original)
                ws.diagnose_failed_job(job, {'diagnostics':status.get('errors',[]), 'engine_failed':status.get('status')=='failed'}, graph_override=candidate)
                self.json(422,{'error':'Simulation failed; previous circuit restored. '+ '; '.join(status.get('errors',[])), 'job':ws.get(job)}); return
            ws.call(folder,'Digital schematic',ws.root/'inkcircuit_web'/'digital_simulate.py',['--run',run],timeout=120,check=False)
            for name in ('circuit.cir','simulation.log'): ws.publish(job,run/name,name)
            for name in ('digital_simulation.html','digital_schematic.svg','digital_topology.json','simulation_results.json'): ws.publish(job,run/name,name)
            sim_results=load(run/'simulation_results.json')
            ws.publish(job,graphpath,'circuit_graph.json')
            ws.update(job,components=sim_results['components'],simulation_results=sim_results,errors=[],warnings=status.get('assumptions',[]),status='complete',commandUndo=(action!='undo'),message='Command applied and Ngspice DC simulation completed.',files=list(dict.fromkeys(ws.get(job)['files']+['simulation_results.json'])))
            self.json(200,{'job':ws.get(job),'message':'Modification simulated with Ngspice.'})
        except (ValueError,KeyError,TypeError,StageError,OSError) as e:
            self.json(400,{'error':str(e)})

    def handle_diagnosis_correction(self, job):
        ws = self.server.workspace
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if length <= 0 or length > 4096:
                self.json(400, {'error': 'Enter one explicit component value correction.'}); return
            body = json.loads(self.rfile.read(length))
            correction = {'kind': str(body.get('kind', 'set_value')),
                'component_id': str(body.get('component_id', '')), 'terminal_id': body.get('terminal_id'),
                'node_id': body.get('node_id'), 'value': body.get('value'), 'unit': body.get('unit'),
                'ground_node': body.get('ground_node'),
                'confirmed_duplicate': body.get('confirmed_duplicate') is True,
                'confirm_polarity_assumption': body.get('confirm_polarity_assumption') is True}
            result = ws.apply_diagnosis_candidate(job, correction)
            self.json(200, {'job': result, 'message': 'Candidate validated and simulated with Ngspice. Original circuit data is preserved.'})
        except (ValueError, KeyError, TypeError, StageError, OSError) as exc:
            self.json(422, {'error': str(exc)})

    def handle_diagnosis_undo(self, job):
        try:
            result = self.server.workspace.undo_diagnosis_candidate(job)
            self.json(200, {'job': result, 'message': 'Diagnosis candidate removed; original circuit and results restored.'})
        except (ValueError, KeyError, TypeError, OSError) as exc:
            self.json(400, {'error': str(exc)})

    def rebuild_after_component_review(self, job, metadata, message):
        ws=self.server.workspace
        with ws.lock:
            if ws.active:
                raise StageError('A circuit is processing. Retry component review when it finishes.')
            folder=ws.jobs/job
            image=folder/(job+'.jpg')
            meta_path=folder/'recognition.json'
            metadata=clean_recognition(metadata)
            if not metadata.get('components'):
                raise ValueError('At least one component must remain in the circuit.')
            save(meta_path,metadata)
            stale={'circuit.cir','simulation.log','digital_simulation.html','digital_schematic.svg',
                   'digital_topology.json','simulation_results.json','visual_simulation.html'}
            old=ws.get(job)
            retained=[name for name in old.get('files',[]) if name not in stale]
            ws.update(job,status='running',stage='connectivity',completed=['recognition'],
                      message=message,components=metadata['components'],simulation_results=None,
                      files=retained,duplicate_detections=metadata.get('duplicate_detections',[]),
                      unassigned_texts=metadata.get('unassigned_texts',[]),errors=[])
            outroot=folder/'connectivity'
            ws.call(folder,'Connectivity rebuild',ws.root/'lite_connectivity.py',
                    ['--image',image,'--meta',meta_path,'--min-wire','0.035','--output',outroot],timeout=240)
            graphdir=outroot/job
            graph=load(graphdir/'circuit_graph.json')
            report=load(graphdir/'review.json')
            for name in ('recognition.json',):
                ws.publish(job,meta_path,name)
            for name in ('circuit_graph.json','review.json','connectivity.jpg'):
                ws.publish(job,graphdir/name,name)
            nodes=len({pin['node'] for c in graph.get('components',[]) for pin in c.get('connections',[])})
            ws.update(job,components=graph.get('components',[]),nodes=nodes,
                      completed=['recognition','connectivity'],stage='simulation',
                      errors=list(report.get('issues',[])),warnings=list(report.get('assumptions',[])),
                      notes=list(report.get('notes',[])))
            before=set((graphdir/'simulation_auto').glob('*/status.json'))
            rc=ws.call(folder,'Ngspice',ws.root/'auto_simulate.py',
                       ['--graph',graphdir/'circuit_graph.json','--simulate'],timeout=150,check=False)
            created=set((graphdir/'simulation_auto').glob('*/status.json'))-before
            if len(created)!=1:
                raise StageError('Could not identify the new Ngspice result. See the pipeline log.')
            status_path=next(iter(created)); run=status_path.parent; sim_status=load(status_path)
            errors=list(report.get('issues',[]))+list(sim_status.get('errors',[]))
            warnings=list(dict.fromkeys(list(report.get('assumptions',[]))+list(sim_status.get('assumptions',[]))))
            completed=['recognition','connectivity']
            simulation_results=None
            if rc==0 and sim_status.get('status')=='simulated_unverified' and not sim_status.get('errors'):
                for name in ('circuit.cir','simulation.log'):
                    ws.publish(job,run/name,name)
                completed.append('simulation')
                digital=ws.root/'inkcircuit_web'/'digital_simulate.py'
                try:
                    ws.call(folder,'Digital schematic',digital,['--run',run],timeout=180)
                    for name in ('digital_simulation.html','digital_schematic.svg','digital_topology.json','simulation_results.json'):
                        ws.publish(job,run/name,name)
                    simulation_results=load(run/'simulation_results.json')
                    completed.append('digital')
                except (StageError,OSError,ValueError,KeyError) as e:
                    errors.append('Digital results could not be rendered: '+str(e))
                try:
                    ws.call(folder,'Handwritten view',ws.root/'visual_simulate.py',
                            ['--image',image,'--run',run],timeout=240)
                    ws.publish(job,run/'visual_simulation.html','visual_simulation.html')
                    completed.append('handwritten')
                except (StageError,OSError,ValueError,KeyError) as e:
                    errors.append('Handwritten view could not be rendered: '+str(e))
            else:
                errors=list(dict.fromkeys(errors))
            unassigned=[]
            for text in metadata.get('texts',[]):
                if text.get('parsed') and not text.get('associated_with'):
                    unassigned.append(str(text.get('text','')))
            errors.extend('Unassigned OCR value text: '+value for value in unassigned)
            dupes=metadata.get('duplicate_detections',[])
            if dupes:
                warnings.append(f'Removed {len(dupes)} near-identical duplicate detection(s), keeping the higher-confidence boxes.')
            final_status='complete' if simulation_results is not None and not errors else ('partial' if simulation_results is not None else 'blocked')
            final_message=(f'{message} Ngspice simulation completed.' if simulation_results is not None
                           else f'{message} Simulation is blocked; review the listed recognition/connectivity issues.')
            graph_components=graph.get('components',[])
            if simulation_results:
                measured={c['id']:c for c in simulation_results.get('components',[])}
                graph_components=[dict(c,**{k:measured[c['id']][k] for k in ('voltage','current','power') if c['id'] in measured}) for c in graph_components]
            ws.update(job,status=final_status,stage=None,completed=completed,components=graph_components,
                      simulation_results=simulation_results,errors=list(dict.fromkeys(errors)),warnings=list(dict.fromkeys(warnings)),
                      duplicate_detections=dupes,unassigned_texts=unassigned,
                      commandUndo=False,message=final_message)
            if simulation_results is None:
                ws.diagnose_failed_job(job, {'diagnostics': list(dict.fromkeys(errors)),
                    'engine_failed': sim_status.get('status') == 'failed'})
            return ws.get(job)

    def do_POST(self):
        if not self.local_host() or (self.headers.get('Origin') and self.headers['Origin'] != 'http://'+self.headers.get('Host','')) or self.headers.get('X-InkCircuit-Upload') != '1':
            self.json(403, {'error':'Upload must come from the local InkCircuit interface.'}); return
        path = urlsplit(self.path).path
        cm = re.fullmatch(r'/api/jobs/([a-f0-9]{32})/command', path)
        if cm:
            self.handle_circuit_command(cm.group(1)); return
        diagnosis_correction = re.fullmatch(r'/api/jobs/([a-f0-9]{32})/diagnosis-correction', path)
        if diagnosis_correction:
            self.handle_diagnosis_correction(diagnosis_correction.group(1)); return
        diagnosis_undo = re.fullmatch(r'/api/jobs/([a-f0-9]{32})/diagnosis-undo', path)
        if diagnosis_undo:
            self.handle_diagnosis_undo(diagnosis_undo.group(1)); return
        review=re.fullmatch(r'/api/jobs/([a-f0-9]{32})/review',path)
        component_edit=re.fullmatch(r'/api/jobs/([a-f0-9]{32})/components',path)
        if review or component_edit:
            job=(review or component_edit).group(1)
            try:
                folder=self.server.workspace.jobs/job
                meta_path=folder/'recognition.json'
                metadata=load(meta_path)
                if review:
                    action='review'; updated=clean_recognition(metadata)
                    label='Duplicate detections filtered and connectivity rebuilt.'
                else:
                    length=int(self.headers.get('Content-Length','0'))
                    if length<=0 or length>4096: raise ValueError('Invalid component edit request.')
                    request=json.loads(self.rfile.read(length))
                    action=request.get('action'); cid=request.get('id')
                    updated=edit_component(metadata,cid,action,request.get('value'))
                    label=('Removed '+str(cid)+'.' if action=='delete' else 'Updated '+str(cid)+' value.')
                result=self.rebuild_after_component_review(job,updated,label)
                self.json(200,{'job':result,'message':result['message']})
            except (ValueError,KeyError,TypeError,StageError,OSError) as e:
                self.json(400,{'error':str(e)})
            except Exception:
                logging.exception('Component review failed')
                self.json(500,{'error':'Component review failed unexpectedly. See the pipeline log.'})
            return
        if path != '/api/jobs':
            self.json(404, {'error':'Not found'}); return
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if length <= 0 or length > MAX_UPLOAD:
                self.json(413, {'error':'Select an image up to 12 MB.'}); return
            self.connection.settimeout(30)
            raw = self.rfile.read(length)
            if len(raw)!=length:
                raise ValueError('Incomplete upload.')
            job = self.server.workspace.submit(raw, unquote(self.headers.get('X-Filename','circuit.jpg')))
            self.json(202, job)
        except StageError as e:
            self.json(409, {'error':str(e)})
        except (ValueError, TimeoutError) as e:
            self.json(400, {'error':str(e)})
        except OSError:
            self.json(500, {'error':'Unable to save uploaded image. Check available storage.'})


def make_server(root=ROOT, host='127.0.0.1', port=8080):
    server = ThreadingHTTPServer((host, port), Handler)
    server.workspace = Workspace(root)
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8080)
    parser.add_argument('--root', type=Path, default=ROOT)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    server = make_server(args.root, args.host, args.port)
    print(f'InkCircuit workspace: http://localhost:{args.port}', flush=True)
    print('Runtime:', server.workspace.health(), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()

if __name__ == '__main__':
    main()
