#!/usr/bin/env python3
"""InkCircuit non-interactive DC simulation from existing YOLO/PARSeq/OpenCV graphs."""
import argparse
import json
import math
import os
import re
import time
from inkcircuit_web.runtime import ngspice_executable
import subprocess
from collections import Counter
from datetime import datetime
from pathlib import Path

TYPES = {
    'resistor': ('R', 'ohm', ('passive', 'passive')),
    'capacitor.unpolarized': ('C', 'F', ('passive', 'passive')),
    'inductor': ('L', 'H', ('passive', 'passive')),
    'inductor.ferrite': ('L', 'H', ('passive', 'passive')),
    'voltage.battery': ('V', 'V', ('positive', 'negative')),
    'voltage.dc': ('V', 'V', ('positive', 'negative')),
    'current.dc': ('I', 'A', ('from', 'to')),
    'diode': ('D', None, ('anode', 'cathode')),
    'diode.light_emitting': ('D', None, ('anode', 'cathode')),
}


def save(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def prepare(graph, report):
    warnings = ['Candidate connectivity is not independently verified.',
                'DC operating point only; generic diode/LED models.']
    errors = []
    for issue in report.get('issues', []):
        if 'recovered terminal using expanded search' in issue:
            warnings.append(issue)
        else:
            errors.append(issue)
    if not report:
        warnings.append('No connectivity review report was available.')
    components = graph.get('components', [])
    if not components:
        errors.append('No components found')
    converted, counts, used_ids = [], Counter(), set()
    for c in components:
        cid, typ = c['id'], c['type']
        if cid in used_ids:
            errors.append(f'{cid}: duplicate component ID')
        used_ids.add(cid)
        if typ not in TYPES:
            errors.append(f'{cid}: unsupported type {typ}'); continue
        prefix, unit, roles = TYPES[typ]
        val = c.get('value') if unit else None
        if unit and (not isinstance(val, (int,float)) or isinstance(val,bool)
                     or not math.isfinite(val) or (prefix in 'RCL' and val <= 0)
                     or str(c.get('unit','')).lower() != unit.lower()):
            errors.append(f'{cid}: missing or invalid {unit} value'); continue
        pins = [dict(p) for p in c.get('connections', [])]
        if len(pins) != 2:
            errors.append(f'{cid}: expected 2 terminals, found {len(pins)}'); continue
        for p in pins:
            p['node'] = str(p['node']).upper()
        a,b = [p['node'] for p in pins]
        if a == b or not all(re.fullmatch(r'[A-Z0-9][A-Z0-9_]*', n) for n in (a,b)):
            errors.append(f'{cid}: invalid or identical nodes'); continue
        if roles[0] != 'passive':
            existing = [str(p.get('role','')).lower() for p in pins]
            if sorted(existing) == sorted(roles):
                pins.sort(key=lambda p: roles.index(str(p['role']).lower()))
            elif not any(existing):
                if not all(isinstance(p.get(k), (int,float)) and math.isfinite(p[k]) for p in pins for k in ('x','y')):
                    errors.append(f'{cid}: cannot infer polarity without terminal coordinates'); continue
                axis = 'x' if abs(pins[1]['x']-pins[0]['x']) > abs(pins[1]['y']-pins[0]['y']) else 'y'
                if pins[0][axis] == pins[1][axis]:
                    errors.append(f'{cid}: coincident terminal positions'); continue
                pins.sort(key=lambda p: p[axis])
                warnings.append(f"{cid}: ASSUMED {'left' if axis == 'x' else 'upper'} terminal {pins[0]['node']} is {roles[0]}; opposite terminal {pins[1]['node']} is {roles[1]}. Polarity not recognized from symbol.")
            else:
                errors.append(f'{cid}: inconsistent terminal roles'); continue
        for pin,role in zip(pins,roles):
            pin['role'] = role
        if typ == 'voltage.dc':
            warnings.append(f'{cid}: ASSUMED DC voltage source, not current source.')
        counts[prefix] += 1
        converted.append(dict(c, original_id=cid, id=f'{prefix}{counts[prefix]}', value=val, unit=unit,
                              connections=pins, model=('LED_GENERIC' if typ == 'diode.light_emitting' else 'D_GENERIC') if prefix == 'D' else None))
    if errors:
        return None, list(dict.fromkeys(errors)), warnings
    sources = [c for c in converted if TYPES[c['type']][0] in 'VI']
    if not sources:
        return None, ['No independent DC source'], warnings
    uses = Counter(p['node'] for c in converted for p in c['connections'])
    nodes = set(uses)
    ground = graph.get('ground')
    if ground is not None:
        ground = str(ground).upper()
        if ground not in nodes or ('0' in nodes and ground != '0'):
            return None, ['Invalid ground node'], warnings
    elif '0' in nodes:
        ground = '0'
    else:
        source = next((c for c in sources if TYPES[c['type']][0] == 'V'), sources[0])
        ground = source['connections'][1]['node']
        warnings.append(f'Automatically chose {ground} as SPICE reference node.')
    adj = {n:set() for n in nodes}
    for c in converted:
        a,b = [p['node'] for p in c['connections']]
        adj[a].add(b); adj[b].add(a)
    reached, pending = {ground}, [ground]
    while pending:
        for n in adj[pending.pop()] - reached:
            reached.add(n); pending.append(n)
    if reached != nodes:
        errors.append('Disconnected circuit groups: ' + ', '.join(sorted(nodes-reached)))
    if any(v<2 for v in uses.values()):
        errors.append('Possible open wire: ' + ', '.join(sorted(n for n,v in uses.items() if v<2)))
    if errors:
        return None, errors, warnings
    return dict(graph, ground=ground, components=converted, review_status='automatic_unverified', assumptions=warnings), [], warnings


def netlist(graph):
    lines = ['InkCircuit automatic candidate DC operating point']
    models = set()
    for c in graph['components']:
        prefix = TYPES[c['type']][0]
        a,b = ('0' if p['node'] == graph['ground'] else p['node'] for p in c['connections'])
        if prefix == 'D':
            tail = c['model']; models.add(tail)
        else:
            tail = ('DC ' if prefix in 'VI' else '') + format(c['value'], '.12g')
        lines.append(f"{c['id']} {a} {b} {tail}")
    if 'D_GENERIC' in models:
        lines.append('.model D_GENERIC D(IS=1e-14 N=1.5)')
    if 'LED_GENERIC' in models:
        lines.append('.model LED_GENERIC D(IS=1e-18 N=2 RS=5)')
    lines.extend(['.op', '.end'])
    return '\n'.join(lines) + '\n'


def run(path, simulate):
    _profile_started = time.perf_counter()
    _profile = {}
    out = path.parent / 'simulation_auto' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True, exist_ok=False)
    status = {'input':str(path), 'status':'skipped', 'errors':[], 'assumptions':[]}
    print('\n===', path, '===')
    try:
        _t = time.perf_counter()
        graph = json.loads(path.read_text())
        rp = path.parent / 'review.json'
        report = json.loads(rp.read_text()) if rp.is_file() else {}
        _profile['graph_and_review_read_seconds'] = time.perf_counter() - _t
        _t = time.perf_counter()
        candidate, errors, warnings = prepare(graph, report)
        _profile['electrical_validation_seconds'] = time.perf_counter() - _t
        status.update(errors=errors, assumptions=warnings)
        if candidate is not None:
            _t = time.perf_counter()
            save(out/'circuit_graph_auto.json', candidate)
            cir = out/'circuit.cir'; cir.write_text(netlist(candidate))
            _profile['netlist_generation_and_write_seconds'] = time.perf_counter() - _t
            status['status'] = 'netlist_generated_unverified'
            print(cir.read_text())
            if simulate:
                _t = time.perf_counter()
                exe = ngspice_executable()
                _profile['ngspice_executable_lookup_seconds'] = time.perf_counter() - _t
                if not exe:
                    raise ValueError('ngspice not found; install it, add it to PATH, or set NGSPICE_EXE. Netlist saved.')
                _t = time.perf_counter()
                result = subprocess.run([exe,'-b',str(cir.resolve())], capture_output=True, text=True, timeout=90)
                _profile['ngspice_process_execution_seconds'] = time.perf_counter() - _t
                log = result.stdout + '\n' + result.stderr
                (out/'simulation.log').write_text(log)
                print(log)
                if result.returncode or re.search(r'(?im)^\s*(error|fatal)\b|singular matrix|no convergence|simulation interrupted', log) or not re.search(r'(?i)No\.\s*of\s*Data\s*Rows\s*:\s*[1-9]\d*',log):
                    raise ValueError('ngspice failed or no operating-point data confirmed; inspect simulation.log')
                status['status'] = 'simulated_unverified'
    except (OSError, ValueError, KeyError, TypeError, subprocess.TimeoutExpired) as e:
        status['status'] = 'failed'; status['errors'].append(str(e))
    _t = time.perf_counter()
    save(out/'status.json',status)
    _profile['status_write_seconds'] = time.perf_counter() - _t
    _profile['total_run_seconds'] = time.perf_counter() - _profile_started
    profile_file = os.environ.get('INKCIRCUIT_PROFILE_FILE')
    if profile_file:
        try:
            Path(profile_file).write_text(json.dumps(_profile, allow_nan=False, indent=2), encoding='utf-8')
        except OSError as exc:
            print('Profiling sidecar unavailable:', str(exc))
    for msg in status['assumptions']: print('NOTE:',msg)
    for msg in status['errors']: print('ERROR:',msg)
    print('STATUS:',status['status'], '\nSaved:',out)
    return status['status'] in ('simulated_unverified','netlist_generated_unverified')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--graph', type=Path, nargs='+', required=True)
    p.add_argument('--simulate', action='store_true')
    a = p.parse_args()
    results = [run(path,a.simulate) for path in a.graph]
    print(f'\nCompleted {sum(results)}/{len(results)} graphs; {len(results)-sum(results)} skipped or failed.')
    return 0 if all(results) else 1

if __name__ == '__main__':
    raise SystemExit(main())
