#!/usr/bin/env python3
"""Review an InkCircuit lite graph, generate a DC operating-point netlist, optionally run ngspice."""
import argparse
import json
import math
import re
import shutil
import subprocess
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


def ask(prompt, default=None):
    while True:
        value = input(prompt + (f' [{default}]' if default is not None else '') + ': ').strip()
        if value:
            return value
        if default is not None:
            return str(default)
        print('A value is required.')


def node(prompt, default=None):
    while True:
        v = ask(prompt, default).upper()
        if re.fullmatch(r'[A-Z0-9][A-Z0-9_]*', v):
            return v
        print('Use a node name such as N1, N2, or NEW1.')


def number(unit, default, positive):
    while True:
        try:
            v = float(ask(f'Value in {unit} (SI units, e.g. 10e-6)', default))
            if math.isfinite(v) and (not positive or v > 0):
                return v
        except ValueError:
            pass
        print('Enter a finite numeric value' + (' greater than zero.' if positive else '.'))


def review(graph):
    reviewed = []
    counts = {}
    for c in graph['components']:
        original = c['type']
        print('\n' + c['id'], original, 'OCR:', c.get('ocr', []))
        pins = c.get('connections', [])
        print('Detected pins:', [(p['id'], p['node'], (p.get('x'), p.get('y'))) for p in pins])
        default = original if original in TYPES and original != 'voltage.dc' else None
        while True:
            typ = ask('Confirm type (or skip ONLY a false detection)', default)
            if typ == 'skip' or typ in TYPES:
                break
            print('Supported:', ', '.join(TYPES))
        if typ == 'skip':
            if ask('Confirm this is a false detection, not a real component (yes/no)', 'no') != 'yes':
                raise ValueError('Real unsupported components cannot be omitted from simulation.')
            continue
        prefix, unit, roles = TYPES[typ]
        if len(pins) == 2 and roles[0] == 'passive':
            defaults = [p['node'].upper() for p in pins]
        else:
            defaults = [None, None]
        a = node('Node for ' + roles[0] + ' terminal 1', defaults[0])
        b = node('Node for ' + roles[1] + ' terminal 2', defaults[1])
        if a == b:
            raise ValueError(c['id'] + ': both terminals have the same node. Review the graph.')
        oldval = c.get('value') if unit and str(c.get('unit')).lower() == unit.lower() and original == typ else None
        val = number(unit, oldval, prefix in 'RCL') if unit else None
        counts[prefix] = counts.get(prefix, 0) + 1
        newpins = []
        for i, (n, role) in enumerate(zip((a, b), roles), 1):
            matching = [p for p in pins if p['node'].upper() == n]
            p = dict(matching[0]) if len(matching) == 1 else {'id': f'REVIEW_P{i}'}
            p.update(node=n, role=role)
            newpins.append(p)
        reviewed.append(dict(c, id=f'{prefix}{counts[prefix]}', original_id=c['id'], type=typ,
                             value=val, unit=unit, connections=newpins,
                             model=('LED_GENERIC' if typ == 'diode.light_emitting' else 'D_GENERIC') if prefix == 'D' else None))
    if not any(TYPES[c['type']][0] in 'VI' for c in reviewed):
        raise ValueError('No independent source. Add or correct the source before simulation.')
    nodes = {p['node'] for c in reviewed for p in c['connections']}
    print('\nAvailable nodes:', ', '.join(sorted(nodes)))
    ground = node('Select ground/reference node')
    if ground not in nodes or ('0' in nodes and ground != '0'):
        raise ValueError('Choose an existing ground node; node 0 is reserved for SPICE ground.')
    adj = {n: set() for n in nodes}
    contacts = {n: 0 for n in nodes}
    for c in reviewed:
        a,b = (p['node'] for p in c['connections'])
        adj[a].add(b); adj[b].add(a)
        contacts[a]+=1; contacts[b]+=1
    reached = {ground}; pending = [ground]
    while pending:
        for n in adj[pending.pop()] - reached:
            reached.add(n); pending.append(n)
    if reached != nodes:
        raise ValueError('Disconnected circuit groups: ' + ', '.join(sorted(nodes-reached)))
    if any(v < 2 for v in contacts.values()):
        print('WARNING: singly connected nodes:', ', '.join(n for n,v in contacts.items() if v<2))
    print('Review all connections against the original image, including source type and polarity.')
    if ask('Confirm the circuit is correct (yes/no)', 'no') != 'yes':
        raise ValueError('Circuit not confirmed; no new netlist generated.')
    return dict(graph, ground=ground, components=reviewed, review_status='user_confirmed')


def netlist(graph):
    lines = ['InkCircuit reviewed DC operating point']
    models = set()
    for c in graph['components']:
        prefix = TYPES[c['type']][0]
        a,b = ('0' if p['node'] == graph['ground'] else p['node'] for p in c['connections'])
        if prefix == 'D':
            model = c['model']; models.add(model)
            tail = model
        else:
            tail = ('DC ' if prefix in 'VI' else '') + format(c['value'], '.12g')
        lines.append(f"{c['id']} {a} {b} {tail}")
    if 'D_GENERIC' in models:
        lines.append('.model D_GENERIC D(IS=1e-14 N=1.5)')
    if 'LED_GENERIC' in models:
        lines.append('.model LED_GENERIC D(IS=1e-18 N=2 RS=5)')
    lines.extend(['.op', '.end'])
    return '\n'.join(lines) + '\n'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--graph', type=Path, required=True)
    p.add_argument('--simulate', action='store_true')
    a = p.parse_args()
    try:
        graph = json.loads(a.graph.read_text())
        review_path = a.graph.parent / 'review.json'
        if review_path.is_file():
            report = json.loads(review_path.read_text())
            for issue in report.get('issues', []):
                print('REVIEW:', issue)
        graph = review(graph)
        out = a.graph.parent / 'simulation'
        out.mkdir(exist_ok=True)
        (out/'circuit_graph_verified.json').write_text(json.dumps(graph, indent=2, ensure_ascii=False)+'\n')
        cir = out/'circuit.cir'; cir.write_text(netlist(graph))
        print('\n' + cir.read_text()); print('Saved:', cir)
        print('DC operating point only. Diode/LED models are generic approximations.')
        if a.simulate:
            exe = shutil.which('ngspice')
            if not exe:
                raise ValueError('ngspice not installed; netlist saved.')
            result = subprocess.run([exe, '-b', str(cir.resolve())], capture_output=True, text=True)
            log = result.stdout + '\n' + result.stderr
            (out/'simulation.log').write_text(log)
            print(log)
            if result.returncode or re.search(r'(?im)^\s*(error|fatal)\b|singular matrix|no convergence', log):
                raise ValueError('ngspice reported a failure or possible convergence issue; inspect simulation.log.')
            print('Inspect operating-point results in', out/'simulation.log')
    except (ValueError, OSError, KeyError, EOFError) as e:
        p.exit(1, f'Error: {e}\n')

if __name__ == '__main__':
    main()
