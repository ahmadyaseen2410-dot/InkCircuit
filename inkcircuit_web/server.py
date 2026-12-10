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
        if not re.fullmatch(r'[a-f0-9]{32}', job):
            raise FileNotFoundError()
        return load(self.jobs / job / 'job.json')

    def update(self, job, **changes):
        with self.lock:
            data = self.get(job)
            data.update(changes, updated=now())
            save(self.jobs / job / 'job.json', data)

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
            job = uuid.uuid4().hex
            folder = self.jobs / job
            folder.mkdir()
            try:
                rgb.save(folder / (job + '.jpg'), quality=95, subsampling=0)
                # Retain only a normalized JPEG as the processing input.
                shutil.copyfile(folder / (job + '.jpg'), folder / 'input.jpg')
                data = dict(id=job, filename=Path(filename.replace('\\', '/')).name[:160] or 'circuit.jpg',
                            status='queued', stage=None, completed=[], message='Queued', created=now(), updated=now(),
                            width=rgb.width, height=rgb.height, files=['input.jpg'], components=[], nodes=0,
                            errors=[], warnings=[], notes=[])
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
        env = dict(os.environ, PYTHONUNBUFFERED='1', PYTHONIOENCODING='utf-8',
                   PYTHONPATH=str(self.root) + os.pathsep + os.environ.get('PYTHONPATH', ''),
                   OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2')
        command = [sys.executable, str(script), *map(str, args)]
        logpath = folder / 'pipeline.log'
        with logpath.open('ab') as log:
            log.write(('\n=== ' + stage + ' ===\n').encode())
            log.flush()
            try:
                p = subprocess.run(command, cwd=self.root, input=stdin, encoding='utf-8',
                                   stdout=log, stderr=subprocess.STDOUT, env=env, timeout=timeout)
            except subprocess.TimeoutExpired as e:
                raise StageError(f'{stage} exceeded its time limit ({timeout}s).') from e
        if check and p.returncode:
            raise StageError(f'{stage} failed (exit {p.returncode}). See the pipeline log.')
        return p.returncode

    def publish(self, job, source, name):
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
            self.publish(job, meta, 'recognition.json')
            self.update(job, components=metadata.get('components', []))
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
                self.update(job, status='blocked' if status.get('status')=='skipped' else 'failed',
                            message='Simulation stopped: the detected circuit cannot be safely simulated.' if status.get('status')=='skipped' else 'Ngspice did not complete successfully.')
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
                for name in ('digital_simulation.html', 'digital_schematic.svg', 'digital_topology.json'):
                    if not (run/name).is_file():
                        raise StageError('Digital renderer did not produce ' + name)
                    self.publish(job, run/name, name)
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
                job, name = match.groups(); data = ws.get(job)
                if not name:
                    self.json(200, data); return
                if name not in FILES or name not in data['files']:
                    raise FileNotFoundError()
                self.send_data(200, (ws.jobs/job/name).read_bytes(), FILES[name], name if urlsplit(self.path).query=='download=1' else None); return
            raise FileNotFoundError()
        except FileNotFoundError:
            self.json(404, {'error':'Not found'})
        except (ValueError, OSError):
            self.json(500, {'error':'Unable to read requested output'})

    def do_POST(self):
        if not self.local_host() or (self.headers.get('Origin') and self.headers['Origin'] != 'http://'+self.headers.get('Host','')) or self.headers.get('X-InkCircuit-Upload') != '1':
            self.json(403, {'error':'Upload must come from the local InkCircuit interface.'}); return
        if urlsplit(self.path).path != '/api/jobs':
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
    # The existing OCR script may still reference the original Ubuntu HCD repository.
    # In the Docker service only, provide compatibility links without editing its source.
    if os.environ.get('INKCIRCUIT_LEGACY_LINKS') == '1' and args.root.resolve() == Path('/app'):
        for base in (Path('/home/yaseen/Desktop'), Path.home() / 'Desktop'):
            base.mkdir(parents=True, exist_ok=True)
            for name in ('HCD_reference', 'Inkcircuit'):
                link = base / name
                if not link.exists() and not link.is_symlink():
                    link.symlink_to(Path('/app'), target_is_directory=True)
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
