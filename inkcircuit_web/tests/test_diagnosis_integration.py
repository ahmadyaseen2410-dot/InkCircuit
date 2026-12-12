"""Targeted isolated-copy tests for the optional Diagnosis bridge."""
import copy
import json
import os
import re
import shutil
import tempfile
import threading
import unittest
from pathlib import Path
import sys
from urllib.request import Request, urlopen
from urllib.error import HTTPError

CLONE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CLONE_ROOT))
from inkcircuit_web.server import Workspace, StageError, save, make_server

DIAGNOSIS_ROOT = Path(os.environ.get('INKCIRCUIT_DIAGNOSIS_ROOT', CLONE_ROOT / 'diagnosis_module')).resolve()
BRIDGE = CLONE_ROOT / 'inkcircuit_web' / 'diagnosis_bridge.py'


def fixture(missing_value=False):
    value = None if missing_value else 1000
    graph = {'source': 'synthetic test fixture', 'ground': 'N_REF', 'components': [
        {'id': 'V_SYN', 'type': 'voltage.dc', 'value': 5, 'unit': 'V', 'connections': [
            {'id': 'P', 'role': 'positive', 'node': 'N_POS', 'x': 20, 'y': 10},
            {'id': 'N', 'role': 'negative', 'node': 'N_REF', 'x': 20, 'y': 30}]},
        {'id': 'R_SYN', 'type': 'resistor', 'value': value, 'unit': 'ohm', 'connections': [
            {'id': '1', 'role': 'passive', 'node': 'N_POS', 'x': 40, 'y': 10},
            {'id': '2', 'role': 'passive', 'node': 'N_REF', 'x': 60, 'y': 30}]}]}
    recognition = {'image_size': [100, 60], 'components': [
        {'id': 'V_SYN', 'type': 'voltage.dc', 'value': 5, 'unit': 'V', 'confidence': .99, 'bbox': [10, 10, 20, 30]},
        {'id': 'R_SYN', 'type': 'resistor', 'value': value, 'unit': 'ohm', 'confidence': .98, 'bbox': [40, 10, 60, 30]}], 'texts': []}
    return recognition, graph


class DiagnosisIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.old_root = os.environ.get('INKCIRCUIT_DIAGNOSIS_ROOT')
        self.old_python = os.environ.get('INKCIRCUIT_DIAGNOSIS_PYTHON')
        os.environ['INKCIRCUIT_DIAGNOSIS_ROOT'] = str(DIAGNOSIS_ROOT)
        os.environ['INKCIRCUIT_DIAGNOSIS_PYTHON'] = os.environ.get('INKCIRCUIT_DIAGNOSIS_PYTHON', str(DIAGNOSIS_ROOT / '.venv' / 'Scripts' / 'python.exe'))
        (self.root / 'inkcircuit_web').mkdir()
        shutil.copyfile(BRIDGE, self.root / 'inkcircuit_web' / 'diagnosis_bridge.py')
        self.ws = Workspace(self.root)
        self.job_id = 'a' * 32
        folder = self.ws.jobs / self.job_id
        graphdir = folder / 'connectivity' / self.job_id
        graphdir.mkdir(parents=True)
        recognition, graph = fixture(missing_value=True)
        save(folder / 'recognition.json', recognition)
        save(graphdir / 'circuit_graph.json', graph)
        save(graphdir / 'review.json', {'issues': [], 'notes': []})
        save(folder / 'job.json', {'id': self.job_id, 'filename': 'synthetic-fixture.png', 'status': 'blocked',
            'files': ['recognition.json', 'circuit_graph.json'], 'completed': ['recognition', 'connectivity'],
            'errors': ['R_SYN: missing or invalid ohm value']})
        self.original_graph = copy.deepcopy(graph)

    def tearDown(self):
        for name, old in [('INKCIRCUIT_DIAGNOSIS_ROOT', self.old_root), ('INKCIRCUIT_DIAGNOSIS_PYTHON', self.old_python)]:
            if old is None: os.environ.pop(name, None)
            else: os.environ[name] = old
        self.temp.cleanup()

    def make_resistor_value_valid(self):
        folder = self.ws.jobs / self.job_id
        graph_path = folder / 'connectivity' / self.job_id / 'circuit_graph.json'
        graph = json.loads(graph_path.read_text()); graph['components'][1]['value'] = 1000; save(graph_path, graph)
        recognition_path = folder / 'recognition.json'
        recognition = json.loads(recognition_path.read_text()); recognition['components'][1]['value'] = 1000; save(recognition_path, recognition)

    def test_failure_diagnosis_is_uncertain_and_suggests_user_value(self):
        result = self.ws.diagnose_failed_job(self.job_id, {'diagnostics': ['R_SYN: missing value'], 'engine_failed': False})
        self.assertEqual(result['classification'], 'UNCERTAIN')
        self.assertTrue(any(d['code'] == 'MISSING_OR_INVALID_VALUE' for d in result['diagnostics']))
        self.assertTrue(any(s['kind'] == 'set_value' and s['component_id'] == 'R_SYN' for s in result['suggestions']))
        self.assertGreaterEqual(result['timings']['command_bridge_seconds'], 0)

    def test_uncertain_open_wire_has_ranked_confirmable_nodes(self):
        recognition, graph = fixture()
        graph['components'][1]['connections'][1]['node'] = 'N_OPEN'
        review = {'issues': ['N_OPEN: only one component contact; possible open wire']}
        result = self.ws.diagnosis_bridge({'mode': 'diagnose', 'recognition': recognition,
            'circuit_graph': graph, 'review': review, 'job': {'id': 'synthetic-open-wire'},
            'failure': {'diagnostics': ['open wire'], 'engine_failed': False}})
        self.assertEqual(result['classification'], 'UNCERTAIN')
        suggestion = next(s for s in result['suggestions'] if s['kind'] == 'connect_terminal')
        self.assertEqual(suggestion['affected_terminals'][0]['component_id'], 'R_SYN')
        self.assertTrue(suggestion['candidate_nodes'])
        self.assertEqual(suggestion['candidate_nodes'][0]['node_id'], 'N_REF')
        self.assertFalse(suggestion['wire_geometry_available'])
        self.assertTrue(suggestion['candidate_nodes'][0]['explanation'].find('weak proximity cue') >= 0)
        self.assertTrue(suggestion['candidate_nodes'][0]['preview_svg'].startswith('<svg'))
        self.assertIn('candidate_graph_summary', suggestion['candidate_nodes'][0])
        candidate = suggestion['candidate_nodes'][0]['candidate_graph_summary']
        resistor = next(c for c in candidate['components'] if c['id'] == 'R_SYN')
        self.assertEqual(resistor['terminals'][1]['node'], suggestion['candidate_nodes'][0]['node_id'])

    def test_stale_saved_diagnosis_refreshes_previews_without_recognition(self):
        recognition, graph = fixture()
        graph['components'][1]['connections'][1]['node'] = 'N_OPEN'
        folder = self.ws.jobs / self.job_id
        graph_path = folder / 'connectivity' / self.job_id / 'circuit_graph.json'
        save(graph_path, graph)
        save(folder / 'connectivity' / self.job_id / 'review.json',
            {'issues': ['N_OPEN: only one component contact; possible open wire']})
        stale = self.ws.diagnose_failed_job(self.job_id,
            {'diagnostics': ['open wire'], 'engine_failed': False})
        for suggestion in stale['suggestions']:
            for key in ('candidate_nodes', 'candidate_components'):
                for option in suggestion.get(key, []): option.pop('preview_svg', None)
        job_data = json.loads((folder / 'job.json').read_text())
        job_data['diagnosis'] = stale
        save(folder / 'job.json', job_data)
        refreshed = self.ws.get(self.job_id)['diagnosis']
        repaired = next(s for s in refreshed['suggestions'] if s['kind'] == 'connect_terminal')
        self.assertTrue(repaired['candidate_nodes'][0]['preview_svg'].startswith('<svg'))
        self.assertEqual(json.loads(graph_path.read_text()), graph)

    def test_inline_diagnosis_javascript_dom_ids_exist(self):
        html = (CLONE_ROOT / 'inkcircuit_web' / 'static' / 'index.html').read_text(encoding='utf-8')
        javascript = (CLONE_ROOT / 'inkcircuit_web' / 'static' / 'app.js').read_text(encoding='utf-8')
        html_ids = set(re.findall(r'\bid="([^"]+)"', html))
        referenced_ids = set(re.findall(r"\$\('([^']+)'\)", javascript))
        self.assertFalse(referenced_ids - html_ids, 'Missing UI IDs: ' + ', '.join(sorted(referenced_ids - html_ids)))
        self.assertIn('diagnosis-node-option', javascript)

    def test_confirmed_value_runs_real_ngspice_and_undo_preserves_original(self):
        self.ws.diagnose_failed_job(self.job_id, {'diagnostics': ['R_SYN: missing value'], 'engine_failed': False})
        updated = self.ws.apply_diagnosis_candidate(self.job_id, {'kind': 'set_value', 'component_id': 'R_SYN', 'value': 2000, 'unit': 'ohm'})
        candidate = updated['diagnosis_candidate']
        self.assertEqual(candidate['raw_simulation']['status'], 'succeeded')
        current = next(c['current'] for c in candidate['simulation']['components'] if c['id'] == 'R_SYN')
        self.assertAlmostEqual(current, .0025, places=7)
        power = next(c['power'] for c in candidate['simulation']['components'] if c['id'] == 'R_SYN')
        self.assertAlmostEqual(power, .0125, places=7)
        self.assertTrue((self.ws.jobs / self.job_id / 'corrected_schematic.svg').is_file())
        self.assertTrue((self.ws.jobs / self.job_id / 'corrected_circuit.cir').is_file())
        original = json.loads((self.ws.jobs / self.job_id / 'connectivity' / self.job_id / 'circuit_graph.json').read_text())
        self.assertEqual(original, self.original_graph)
        reverted = self.ws.undo_diagnosis_candidate(self.job_id)
        self.assertIsNone(reverted['diagnosis_candidate'])
        self.assertFalse((self.ws.jobs / self.job_id / 'corrected_schematic.svg').exists())
        original_after = json.loads((self.ws.jobs / self.job_id / 'connectivity' / self.job_id / 'circuit_graph.json').read_text())
        self.assertEqual(original_after, self.original_graph)

    def test_remaining_open_terminal_blocks_candidate_simulation(self):
        folder = self.ws.jobs / self.job_id
        graph_path = folder / 'connectivity' / self.job_id / 'circuit_graph.json'
        graph = json.loads(graph_path.read_text())
        graph['components'][1]['connections'][1]['node'] = None
        save(graph_path, graph)
        self.ws.diagnose_failed_job(self.job_id, {'diagnostics': ['open terminal'], 'engine_failed': False})
        with self.assertRaises(StageError):
            self.ws.apply_diagnosis_candidate(self.job_id, {'kind': 'set_value', 'component_id': 'R_SYN', 'value': 2000, 'unit': 'ohm'})
        self.assertFalse((folder / 'diagnosis_candidate.json').exists())

    def test_connection_that_shorts_both_component_terminals_is_rejected(self):
        self.ws.diagnose_failed_job(self.job_id, {'diagnostics': ['open terminal'], 'engine_failed': False})
        with self.assertRaisesRegex(StageError, 'would short the component'):
            self.ws.apply_diagnosis_candidate(self.job_id, {'kind': 'connect_terminal',
                'component_id': 'R_SYN', 'terminal_id': '2', 'node_id': 'N_POS'})
        self.assertFalse((self.ws.jobs / self.job_id / 'diagnosis_candidate.json').exists())

    def test_missing_ground_user_selection_runs_ngspice(self):
        self.make_resistor_value_valid()
        folder = self.ws.jobs / self.job_id
        graph_path = folder / 'connectivity' / self.job_id / 'circuit_graph.json'
        graph = json.loads(graph_path.read_text()); graph['ground'] = None; save(graph_path, graph)
        self.ws.diagnose_failed_job(self.job_id, {'diagnostics': ['missing ground'], 'engine_failed': False})
        diagnosis = self.ws.get(self.job_id)['diagnosis']
        ground_suggestion = next(s for s in diagnosis['suggestions'] if s['kind'] == 'assign_ground')
        self.assertTrue(ground_suggestion['candidate_nodes'])
        self.assertTrue(all(o['preview_svg'].startswith('<svg') for o in ground_suggestion['candidate_nodes']))
        updated = self.ws.apply_diagnosis_candidate(self.job_id, {'kind': 'assign_ground', 'node_id': 'N_REF'})
        self.assertEqual(updated['diagnosis_candidate']['raw_simulation']['status'], 'succeeded')
        self.assertEqual(updated['diagnosis_candidate']['candidate_graph']['ground'], 'N_REF')

    def test_disconnected_terminal_requires_existing_node_and_runs_ngspice(self):
        self.make_resistor_value_valid()
        folder = self.ws.jobs / self.job_id
        graph_path = folder / 'connectivity' / self.job_id / 'circuit_graph.json'
        graph = json.loads(graph_path.read_text()); graph['components'][1]['connections'][1]['node'] = None; save(graph_path, graph)
        self.ws.diagnose_failed_job(self.job_id, {'diagnostics': ['disconnected terminal'], 'engine_failed': False})
        with self.assertRaisesRegex(StageError, 'existing graph node'):
            self.ws.apply_diagnosis_candidate(self.job_id, {'kind': 'connect_terminal', 'component_id': 'R_SYN', 'terminal_id': '2', 'node_id': 'N_NEW'})
        updated = self.ws.apply_diagnosis_candidate(self.job_id, {'kind': 'connect_terminal', 'component_id': 'R_SYN', 'terminal_id': '2', 'node_id': 'N_REF'})
        self.assertEqual(updated['diagnosis_candidate']['raw_simulation']['status'], 'succeeded')
        self.assertEqual(self.original_graph['components'][1]['connections'][1]['node'], 'N_REF')

    def test_confirmed_suspected_duplicate_removal_runs_ngspice(self):
        self.make_resistor_value_valid()
        folder = self.ws.jobs / self.job_id
        graph_path = folder / 'connectivity' / self.job_id / 'circuit_graph.json'
        graph = json.loads(graph_path.read_text()); duplicate = copy.deepcopy(graph['components'][1]); duplicate['id'] = 'R_DUP'; graph['components'].append(duplicate); save(graph_path, graph)
        recognition_path = folder / 'recognition.json'; recognition = json.loads(recognition_path.read_text())
        duplicate_detection = copy.deepcopy(recognition['components'][1]); duplicate_detection['id'] = 'R_DUP'; recognition['components'].append(duplicate_detection); save(recognition_path, recognition)
        self.ws.diagnose_failed_job(self.job_id, {'diagnostics': ['suspected duplicate'], 'engine_failed': False})
        diagnosis = self.ws.get(self.job_id)['diagnosis']
        duplicate_suggestion = next(s for s in diagnosis['suggestions'] if s['kind'] == 'remove_component')
        self.assertTrue(duplicate_suggestion['candidate_components'])
        self.assertTrue(all(o['preview_svg'].startswith('<svg') for o in duplicate_suggestion['candidate_components']))
        with self.assertRaisesRegex(StageError, 'Confirm removal'):
            self.ws.apply_diagnosis_candidate(self.job_id, {'kind': 'remove_component', 'component_id': 'R_DUP'})
        updated = self.ws.apply_diagnosis_candidate(self.job_id, {'kind': 'remove_component', 'component_id': 'R_DUP', 'confirmed_duplicate': True})
        self.assertEqual(updated['diagnosis_candidate']['raw_simulation']['status'], 'succeeded')
        self.assertNotIn('R_DUP', [c['id'] for c in updated['diagnosis_candidate']['candidate_graph']['components']])

    def test_original_is_unchanged_after_rejected_connection(self):
        folder = self.ws.jobs / self.job_id
        graph_path = folder / 'connectivity' / self.job_id / 'circuit_graph.json'
        graph = json.loads(graph_path.read_text()); graph['components'][1]['connections'][1]['node'] = None; save(graph_path, graph)
        before = copy.deepcopy(graph)
        self.ws.diagnose_failed_job(self.job_id, {'diagnostics': ['disconnected terminal'], 'engine_failed': False})
        with self.assertRaises(StageError):
            self.ws.apply_diagnosis_candidate(self.job_id, {'kind': 'connect_terminal', 'component_id': 'R_SYN', 'terminal_id': 'bad-terminal', 'node_id': 'N_REF'})
        self.assertEqual(json.loads(graph_path.read_text()), before)

    def test_copied_real_command_image_bundle_is_adapted_without_inference(self):
        source = DIAGNOSIS_ROOT / 'testing' / 'fixtures' / 'inkcircuit-command-copied'
        payload = {'mode': 'diagnose', 'recognition': json.loads((source / 'recognition.json').read_text(encoding='utf-8-sig')),
            'circuit_graph': json.loads((source / 'circuit_graph.json').read_text(encoding='utf-8-sig')),
            'review': json.loads((source / 'review.json').read_text(encoding='utf-8-sig')),
            'existing_simulation': json.loads((source / 'simulation_results.json').read_text(encoding='utf-8-sig')),
            'job': json.loads((source / 'job.json').read_text(encoding='utf-8-sig')),
            'failure': {'diagnostics': ['copied real image bundle; diagnosis-only check'], 'engine_failed': False}}
        result = self.ws.diagnosis_bridge(payload)
        self.assertIn(result['classification'], {'UNCERTAIN', 'DRAWING_ERROR', 'RECOGNITION_ERROR', 'MIXED_ERROR', 'SIMULATION_ERROR'})
        self.assertTrue(result['components'])
        self.assertTrue(any(t.get('position') is not None for c in result['components'] for t in c['terminals']))
        self.assertIn('command_bridge_seconds', result['timings'])

    def test_inline_http_apply_and_undo_routes(self):
        self.ws.diagnose_failed_job(self.job_id, {'diagnostics': ['R_SYN: missing value'], 'engine_failed': False})
        server = make_server(self.root, port=0)
        server.workspace = self.ws
        thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
        base = 'http://127.0.0.1:' + str(server.server_port) + '/api/jobs/' + self.job_id
        headers = {'Content-Type': 'application/json', 'X-InkCircuit-Upload': '1'}
        try:
            request = Request(base + '/diagnosis-correction', data=json.dumps({'component_id': 'R_SYN',
                'value': 2000, 'unit': 'ohm'}).encode(), headers=headers, method='POST')
            with urlopen(request, timeout=30) as response: applied = json.load(response)
            self.assertEqual(applied['job']['diagnosis_candidate']['raw_simulation']['status'], 'succeeded')
            request = Request(base + '/diagnosis-undo', data=b'{}', headers=headers, method='POST')
            with urlopen(request, timeout=10) as response: undone = json.load(response)
            self.assertIsNone(undone['job']['diagnosis_candidate'])
        finally:
            server.shutdown(); server.server_close(); thread.join(timeout=3)

    def test_job_polling_is_consistent_with_concurrent_metadata_updates(self):
        server = make_server(self.root, port=0)
        server.workspace = self.ws
        thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
        url = 'http://127.0.0.1:' + str(server.server_port) + '/api/jobs/' + self.job_id
        failures = []
        def update_repeatedly():
            try:
                for index in range(50): self.ws.update(self.job_id, message='update ' + str(index))
            except Exception as exc: failures.append(str(exc))
        def poll_repeatedly():
            try:
                for _ in range(50):
                    with urlopen(url, timeout=10) as response:
                        if response.status != 200: failures.append('HTTP ' + str(response.status))
                        json.load(response)
            except Exception as exc: failures.append(str(exc))
        writers = [threading.Thread(target=update_repeatedly), threading.Thread(target=poll_repeatedly),
            threading.Thread(target=poll_repeatedly)]
        try:
            for worker in writers: worker.start()
            for worker in writers: worker.join(timeout=20)
            self.assertFalse(failures, '; '.join(failures))
            self.assertTrue(all(not worker.is_alive() for worker in writers))
        finally:
            server.shutdown(); server.server_close(); thread.join(timeout=3)

    def test_unproduced_artifact_returns_job_specific_explanation(self):
        server = make_server(self.root, port=0)
        server.workspace = self.ws
        thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
        url = 'http://127.0.0.1:' + str(server.server_port) + '/api/jobs/' + self.job_id + '/files/simulation_results.json'
        try:
            with self.assertRaises(HTTPError) as error: urlopen(url, timeout=10)
            body = json.loads(error.exception.read())
            self.assertEqual(error.exception.code, 404)
            self.assertIn('was not produced', body['error'])
            self.assertIn(self.job_id, body['job_id'])
        finally:
            server.shutdown(); server.server_close(); thread.join(timeout=3)


if __name__ == '__main__': unittest.main()
