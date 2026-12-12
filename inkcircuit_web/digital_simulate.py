#!/usr/bin/env python3
"""Render a successful InkCircuit DC run as a vector schematic, without the photo.
Requires the existing auto_simulate.py and visual_simulate.py modules.
"""
import argparse
import html
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from auto_simulate import TYPES, netlist, run as simulate_graph
from visual_simulate import electrical, read_log

ESC = lambda s: html.escape(str(s), quote=True)


def validate(graph):
    cs = graph['components']
    if not cs or len(cs) > 250:
        raise ValueError('Expected 1–250 supported components')
    ids = set(); nodes = Counter(); adjacency = defaultdict(set)
    for c in cs:
        typ, cid = c['type'], c['id']
        if typ not in TYPES or cid in ids or not re.fullmatch(r'[A-Z][0-9]+', cid):
            raise ValueError(f'Unsupported or invalid component: {cid} ({typ})')
        prefix, unit, roles = TYPES[typ]
        if not cid.startswith(prefix):
            raise ValueError(f'{cid}: component prefix mismatch')
        ids.add(cid)
        pins = c['connections']
        if len(pins) != 2 or tuple(p['role'] for p in pins) != roles:
            raise ValueError(f'{cid}: invalid terminal roles')
        a,b = [p['node'] for p in pins]
        if a == b or not all(isinstance(n,str) and re.fullmatch(r'[A-Z0-9][A-Z0-9_]*', n) for n in (a,b)):
            raise ValueError(f'{cid}: invalid nodes')
        if unit:
            v = c['value']
            if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or (prefix in 'RCL' and v<=0) or str(c['unit']).lower()!=unit.lower():
                raise ValueError(f'{cid}: invalid value or unit')
        elif c.get('model') != ('LED_GENERIC' if typ=='diode.light_emitting' else 'D_GENERIC'):
            raise ValueError(f'{cid}: unsupported model')
        nodes.update((a,b)); adjacency[a].add(b); adjacency[b].add(a)
    ground = graph['ground']
    if ground not in nodes or ('0' in nodes and ground!='0') or min(nodes.values())<2:
        raise ValueError('Invalid reference or open circuit')
    seen={ground}; stack=[ground]
    while stack:
        for n in adjacency[stack.pop()]-seen:
            seen.add(n); stack.append(n)
    if seen!=set(nodes): raise ValueError('Disconnected graph')
    if not any(TYPES[c['type']][0] in 'VI' for c in cs): raise ValueError('No independent source')
    return nodes


def fmt(v, unit=''):
    if v is None: return 'Unavailable'
    if v == 0: return '0 '+unit
    for scale,p in ((1e9,'G'),(1e6,'M'),(1e3,'k'),(1,''),(1e-3,'m'),(1e-6,'µ'),(1e-9,'n'),(1e-12,'p')):
        if abs(v)>=scale: return f'{v/scale:.4g} {p}{unit}'
    return f'{v:.4g} {unit}'


def value_label(c):
    return fmt(c['value'], 'Ω' if str(c.get('unit')).lower()=='ohm' else c.get('unit') or '') if c.get('value') is not None else ('LED' if c['type']=='diode.light_emitting' else 'Diode')


def line_path(points):
    return 'M'+' L'.join(f'{x:.2f},{y:.2f}' for x,y in points)


def terminal_current(c,j):
    i=c.get('current')
    return None if i is None else i*(1 if j==0 else -1)


def balanced(currents):
    return all(i is not None for i in currents) and abs(sum(currents)) <= max(1e-7,1e-4*max(map(abs,currents),default=0))


def make_segment(net, points, current=None, path=None):
    return dict(net=net, points=points, current=current, path=path or line_path(points))


def cycle_layout(cs):
    """Walk any connected degree-two circuit, placing it around a rectangle."""
    contacts=defaultdict(list)
    for c in cs:
        for j,p in enumerate(c['connections']): contacts[p['node']].append((c,j))
    first=next((c for c in cs if TYPES[c['type']][0] in 'VI'),cs[0])
    order=[]; c=first; j=1; seen=set()
    while c['id'] not in seen:
        seen.add(c['id']); order.append((c,j))
        n=c['connections'][1-j]['node']
        c,j=next((other,k) for other,k in contacts[n] if other['id']!=c['id'])
    if len(order)!=len(cs) or c['id']!=first['id'] or j!=1: raise ValueError('Cycle traversal failed')
    # First source goes on left, remaining components clockwise across top/right/bottom.
    rem=order[1:]; top=(len(rem)-1+1)//2; bottom=len(rem)-1-top
    left=110; right=left+max(400,180*(max(top,bottom)+1)); upper=100; lower=420
    w=right-left; h=lower-upper; total=2*(w+h)
    def xy(s):
        s=s%total
        if s<=w: return (left+s,upper)
        if s<=w+h: return (right,upper+s-w)
        if s<=2*w+h: return (right-(s-w-h),lower)
        return (left,lower-(s-2*w-h))
    # Scalar order starts at top left; source (left side) is last.
    locations=[(w*(k+1)/(top+1),item) for k,item in enumerate(rem[:top])]
    locations.append((w+h/2,rem[top]))
    locations.extend((w+h+w*(k+1)/(bottom+1),item) for k,item in enumerate(rem[top+1:]))
    locations.append((2*w+h+h/2,order[0]))
    parts=[]; segs=[]; labels=[]; junctions=[]
    for s,(c,j) in locations:
        a,b=xy(s-50),xy(s+50); pins=(a,b) if j==0 else (b,a)
        parts.append(dict(c=c,pins=pins))
    for k,(s,(c,j)) in enumerate(locations):
        t,(d,l)=locations[(k+1)%len(locations)]; t+=total if t<s else 0
        a,b=s+50,t-50; n=c['connections'][1-j]['node']
        if n!=d['connections'][l]['node']: raise ValueError('Cycle routing mismatch')
        corners=[z+q*total for q in (0,1) for z in (0,w,w+h,2*w+h,total) if a<z+q*total<b]
        points=[xy(z) for z in [a]+sorted(set(corners))+[b]]
        ia,ib=terminal_current(c,1-j),terminal_current(d,l)
        segs.append(make_segment(n,points,-ia if balanced([ia,ib]) else None))
        p,q=max(zip(points,points[1:]),key=lambda pq:math.dist(*pq))
        x,y=(p[0]+q[0])/2,(p[1]+q[1])/2
        if p[1]==q[1]: dx,dy=0,-1 if y==upper else 1
        else: dx,dy=-1 if x==left else 1,0
        labels.append((n,x,y,dx,dy))
    return dict(mode='Series loop', width=right+140,height=lower+120,parts=parts,segments=segs,labels=labels,junctions=junctions)


def bus_layout(cs,ground):
    """General two-terminal topology: isolated orthogonal net buses with wire jumps."""
    parts=[]; contacts=defaultdict(list); segs=[]; labels=[]; junctions=[]
    for k,c in enumerate(cs):
        x=150+190*k; pins=((x-50,100),(x+50,100)); parts.append(dict(c=c,pins=pins))
        for j,p in enumerate(c['connections']): contacts[p['node']].append((pins[j][0],terminal_current(c,j)))
    ordered=sorted(contacts,key=lambda n:(n==ground,n)); ys={n:220+68*k for k,n in enumerate(ordered)}
    for n in ordered:
        y=ys[n]; ends=sorted(contacts[n]); valid=balanced([i for _,i in ends]); acc=0
        for k,(x,i) in enumerate(ends):
            segs.append(make_segment(n,[(x,100),(x,y)],-i if valid else None))
            if k and k<len(ends)-1: junctions.append((n,x,y))
            if k==len(ends)-1: continue
            if valid: acc+=i
            xx=ends[k+1][0]
            crossings=sorted(px for m in ordered if ys[m]>y for px,_ in contacts[m] if x<px<xx)
            path=f'M{x},{y}'
            for px in crossings:
                path+=f' L{px-7},{y} Q{px},{y-14} {px+7},{y}'
            path+=f' L{xx},{y}'
            segs.append(make_segment(n,[(x,y),(xx,y)],-acc if valid else None,path))
        labels.append((n,ends[0][0],y,-1,0))
    return dict(mode='Orthogonal net buses',width=150+190*(len(cs)-1)+150,height=max(ys.values())+90,parts=parts,segments=segs,labels=labels,junctions=junctions)


def verify_layout(layout,cs):
    """Verify explicit wire endpoints form exactly the original electrical nets."""
    parent={}; owners={}
    def root(p):
        parent.setdefault(p,p)
        while parent[p]!=p: parent[p]=parent[parent[p]];p=parent[p]
        return p
    def own(p,n):
        if p in owners and owners[p]!=n: raise ValueError('Different nets share a wire endpoint')
        owners[p]=n;root(p)
    for s in layout['segments']:
        pts=s['points'];n=s['net']
        for p in pts: own(p,n)
        for p,q in zip(pts,pts[1:]): parent[root(p)]=root(q)
    actual=defaultdict(set); expected=defaultdict(set); seen=set()
    for item in layout['parts']:
        c=item['c']; cid=c['id']
        if cid in seen: raise ValueError('Duplicate rendered component')
        seen.add(cid)
        for j,p in enumerate(item['pins']):
            n=c['connections'][j]['node']; own(p,n);actual[n].add(root(p))
    for c in cs:
        for j,p in enumerate(c['connections']): expected[p['node']].add((c['id'],j))
    rendered=defaultdict(set)
    for item in layout['parts']:
        for j,p in enumerate(item['c']['connections']): rendered[p['node']].add((item['c']['id'],j))
    if rendered!=expected or any(len(x)!=1 for x in actual.values()) or len({next(iter(x)) for x in actual.values()})!=len(actual):
        raise ValueError('Rendered topology does not match circuit graph')
    return {n:sorted(f'{c}.{j+1}' for c,j in pins) for n,pins in sorted(expected.items())}


def symbol(c,pins):
    (x,y),(xx,yy)=pins; cx=(x+xx)/2;cy=(y+yy)/2;angle=math.degrees(math.atan2(yy-y,xx-x)); typ=c['type']; prefix=TYPES[typ][0]
    lead='M-50 0 H-25 M25 0 H50'; body=''; extras=''
    if prefix=='R': body='M-25 0 l5 -9 8 18 8 -18 8 18 8 -18 8 18 5 -9'
    elif prefix=='C': lead='M-50 0 H-5 M5 0 H50';body='M-5 -17 V17 M5 -17 V17'
    elif prefix=='L': body='M-25 0 '+ ' '.join(['a6.25 12 0 0 1 12.5 0']*4);extras='<path d="M-25 -18 H25 M-25 -22 H25"/>' if typ=='inductor.ferrite' else ''
    elif typ=='voltage.battery': lead='M-50 0 H-7 M7 0 H50';body='M-7 -18 V18 M7 -11 V11';extras=''
    elif prefix in 'VI':
        lead='M-50 0 H-19 M19 0 H50';extras='<circle r="19"/>'
        body='M-12 0 H12 M6 -5 L12 0 L6 5' if prefix=='I' else 'M-12 0 H-4 M-8 -4 V4 M5 0 H12'
    else:
        lead='M-50 0 H-14 M14 0 H50';body='M-14 -14 L14 0 L-14 14 Z M14 -15 V15'
        if typ=='diode.light_emitting':
            extras='<path d="M-3 -18 l13 -13 m-6 0 h6 v6 M10 -16 l13 -13 m-6 0 h6 v6" class="led-rays"/>'
    # Current sign is physical terminal order, not screen order. Glow is illustrative.
    glow='<circle r="32" fill="#f5d65c" opacity=".32" stroke="none"/>' if typ=='diode.light_emitting' and c.get('current') is not None and c['current']>1e-5 else ''
    lx,ly=(cx,cy-52) if abs(yy-y)<1 else (cx+43,cy-7)
    anchor='middle' if abs(yy-y)<1 else 'start'
    polarity=''
    if typ=='voltage.battery':
        ux,uy=(xx-x)/100,(yy-y)/100
        for sign,d in (('+',-20),('−',20)):
            px,py=cx+ux*d-uy*22,cy+uy*d+ux*22
            polarity+=f'<text class="polarity" x="{px}" y="{py+4}">{sign}</text>'
    return (f'<g class="part" tabindex="0" role="button" aria-label="Inspect {ESC(c["id"])}" data-id="{ESC(c["id"])}">'
            f'<g transform="translate({cx} {cy}) rotate({angle})"><rect class="hit" x="-49" y="-30" width="98" height="60" rx="7"/>{glow}<path d="{lead}"/><path d="{body}"/>{extras}</g>'
            f'{polarity}<text class="part-name" x="{lx}" y="{ly}" text-anchor="{anchor}">{ESC(c["id"])}</text><text class="value" x="{lx}" y="{ly+17}" text-anchor="{anchor}">{ESC(value_label(c))}</text></g>')


STYLE='''svg{display:block;width:100%;height:auto;background:#fff}.wire{fill:none;stroke:#087f79;stroke-width:2.4;stroke-linecap:round;stroke-linejoin:round}.bridge-halo{fill:none;stroke:white;stroke-width:8;stroke-linejoin:round}.part{cursor:pointer;fill:none;stroke:#172b40;stroke-width:2.4;stroke-linejoin:round;stroke-linecap:round}.hit{fill:transparent;stroke:none}.part:hover .hit,.part:focus .hit,.part.selected .hit{fill:#dbeeed;stroke:#087f79;stroke-width:1.5}.part:focus{outline:none}text{font-family:system-ui,sans-serif;stroke:none;fill:#172b40;font-size:13px}.part-name{font-weight:700}.value{fill:#526777;font-size:12px}.node-label{fill:#08736f;font-size:12px;font-weight:600;paint-order:stroke;stroke:white;stroke-width:4px;stroke-linejoin:round}.polarity{font-size:12px;text-anchor:middle}.led-rays{stroke:#b68710}.flow{fill:#2563eb;stroke:#fff;stroke-width:.8;pointer-events:none}.ground{stroke:#087f79;stroke-width:2;fill:none} @media(prefers-reduced-motion:reduce){.flow{display:none}}'''


def render_svg(layout,voltage,ground):
    w,h=layout['width'],layout['height']; out=[f'<svg xmlns="http://www.w3.org/2000/svg" id="diagram" viewBox="0 0 {w} {h}" role="group" aria-label="Digital electrical schematic"><style>{STYLE}</style><defs><pattern id="grid" width="20" height="20" patternUnits="userSpaceOnUse"><circle cx="1" cy="1" r=".7" fill="#dce6eb"/></pattern></defs><rect width="100%" height="100%" fill="white"/><rect width="100%" height="100%" fill="url(#grid)"/>']
    # Draw stems first and bridge paths last, so their halo identifies nonconnecting crossings.
    for s in sorted(layout['segments'],key=lambda s:'Q' in s['path']):
        if 'Q' in s['path']: out.append(f'<path class="bridge-halo" d="{s["path"]}"/>')
        out.append(f'<path class="wire" data-net="{ESC(s["net"])}" d="{s["path"]}"/>')
    for n,x,y in layout['junctions']: out.append(f'<circle cx="{x}" cy="{y}" r="4" fill="#087f79"/>')
    count=0
    for k,s in enumerate(layout['segments']):
        i=s['current']
        if i is None or abs(i)<1e-9: continue
        count+=1; d=s['path']; reverse=i<0; duration=max(1.1,min(5.0,sum(math.dist(p,q) for p,q in zip(s['points'],s['points'][1:]))/100))
        for offset in (0,-duration/2):
            out.append(f'<circle class="flow" r="3.5"><animateMotion path="{d}" dur="{duration:.2f}s" begin="{offset:.2f}s" repeatCount="indefinite" keyPoints="{"1;0" if reverse else "0;1"}" keyTimes="0;1" calcMode="linear"/></circle>')
    for item in layout['parts']:out.append(symbol(item['c'],item['pins']))
    for n,x,y,dx,dy in layout['labels']:
        if n==ground:
            angle=math.degrees(math.atan2(dy,dx))-90
            out.append(f'<g class="ground" transform="translate({x} {y}) rotate({angle})"><path d="M0 0 V13 M-12 13 H12 M-8 19 H8 M-4 25 H4"/></g>')
        dist=42 if n==ground else 15;lx=x+dx*dist;ly=y+dy*dist+(4 if dx else 0)
        anchor='end' if dx<0 else ('start' if dx>0 else 'middle')
        out.append(f'<text class="node-label" x="{lx}" y="{ly}" text-anchor="{anchor}">{ESC(n)} · {ESC(fmt(voltage[n],"V"))}</text>')
    out.append('</svg>');return ''.join(out),count


PAGE='''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>InkCircuit | Digital simulation</title><style>
*{box-sizing:border-box}body{margin:0;background:#eef3f6;color:#172b40;font:15px system-ui,sans-serif}main{max-width:1450px;margin:auto;padding:24px}header{display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap}h1{margin:0;font-size:28px}h2{font-size:18px;margin:0 0 12px}p{line-height:1.5}.muted,small{color:#526777}.notice{padding:10px 14px;border:1px solid #e6c985;background:#fff8e7;border-radius:8px;font-size:13px}.layout{display:grid;grid-template-columns:minmax(0,1fr) 300px;gap:16px;margin-top:16px}section{background:white;border:1px solid #d7e1e7;border-radius:12px;padding:16px}.controls,#parts{display:flex;gap:8px;flex-wrap:wrap;margin:10px 0}button,a.button{font:inherit;display:inline-block;padding:8px 12px;border:1px solid #b5c8d2;border-radius:7px;background:white;color:#17354a;cursor:pointer;text-decoration:none}button:hover,a.button:hover,button:focus-visible{background:#e0f2ef;outline:2px solid #087f79}.canvas{overflow:auto;border:1px solid #e1e8ec;border-radius:8px}.canvas svg{min-width:__MINWIDTH__px}dl{display:grid;grid-template-columns:1fr 1.1fr;gap:10px}dt{color:#526777}dd{margin:0;font-weight:600;overflow-wrap:anywhere}li{margin:8px 0}summary{cursor:pointer}table{border-collapse:collapse;width:100%;font-size:13px}td,th{border-bottom:1px solid #e0e7eb;text-align:left;padding:7px}details{margin-top:16px} @media(max-width:850px){main{padding:12px}.layout{grid-template-columns:1fr}} </style></head><body><main><header><div><h1>InkCircuit</h1><small>Digital schematic · DC operating point · __NAME__</small></div><small>__MODE__ · __PARTCOUNT__ components · __NETCOUNT__ nets</small></header><p class="notice">__DEMO__Automatic candidate: graph connectivity and polarity are not independently verified. Digital drawing preserves the simulated graph; it does not correct recognition errors.</p><div class="layout"><section><h2>Digital circuit</h2><div class="controls"><button id="play">Play</button><button id="pause">Pause</button><button id="reset">Reset</button><button id="zoomout">−</button><button id="zoomin">+</button><a class="button" href="digital_schematic.svg" download>Export SVG</a>__HANDWRITTEN__</div><div class="canvas">__SVG__</div><p class="muted">Blue dots show conventional current direction on __ANIMATED__ resolved wire segments. Motion speed and LED glow are illustrative. Wire jumps are not junctions. Zero or indeterminate currents are not animated.</p></section><section><h2>Component inspector</h2><div id="parts"></div><h2 id="selected"></h2><dl id="stats" aria-live="polite"></dl><p class="muted">Signed voltage/current follow terminal order. Negative power means the component delivers power.</p><details><summary>Node voltages</summary><table><thead><tr><th>Node</th><th>Voltage</th></tr></thead><tbody>__NODES__</tbody></table></details><details><summary>Simulation assumptions</summary><ul>__ASSUMPTIONS__</ul></details></section></div></main><script>
const components=__DATA__;const svg=document.getElementById('diagram');const list=document.getElementById('parts');const stats=document.getElementById('stats');const fmt=(v,u)=>v==null?'Unavailable':Number(v).toPrecision(5)+' '+u;
function select(id){const c=components.find(x=>x.id===id);if(!c)return;document.getElementById('selected').textContent=c.id+' · '+c.type;for(const g of svg.querySelectorAll('.part'))g.classList.toggle('selected',g.dataset.id===id);stats.replaceChildren();for(const [k,v] of [['Value',fmt(c.value,c.unit||'')],['Terminal 1',c.connections[0].node+' '+c.connections[0].role],['Terminal 2',c.connections[1].node+' '+c.connections[1].role],['Voltage',fmt(c.voltage,'V')],['Current',fmt(c.current==null?null:c.current*1000,'mA')],['Power',fmt(c.power==null?null:c.power*1000,'mW')]]){const dt=document.createElement('dt'),dd=document.createElement('dd');dt.textContent=k;dd.textContent=v;stats.append(dt,dd)}}
for(const c of components){const b=document.createElement('button');b.textContent=c.id;b.onclick=()=>select(c.id);list.append(b)}for(const g of svg.querySelectorAll('.part')){g.onclick=()=>select(g.dataset.id);g.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();select(g.dataset.id)}}}document.getElementById('play').onclick=()=>svg.unpauseAnimations();document.getElementById('pause').onclick=()=>svg.pauseAnimations();document.getElementById('reset').onclick=()=>{svg.setCurrentTime(0);svg.pauseAnimations()};let zoom=1;const base=__MINWIDTH__;function setZoom(f){zoom=Math.min(4,Math.max(.5,zoom*f));svg.style.width=(zoom*100)+'%';svg.style.minWidth=(base*zoom)+'px'}document.getElementById('zoomin').onclick=()=>setZoom(1.25);document.getElementById('zoomout').onclick=()=>setZoom(.8);if(matchMedia('(prefers-reduced-motion: reduce)').matches)svg.pauseAnimations();select(components[0].id);
</script></body></html>'''


def build(run):
    status=json.loads((run/'status.json').read_text(encoding='utf-8'))
    if status.get('status')!='simulated_unverified' or status.get('errors'): raise ValueError('Run is not a successful simulation')
    graph=json.loads((run/'circuit_graph_auto.json').read_text(encoding='utf-8'));nodes=validate(graph)
    # Ensure the graph matches the actual netlist saved by the existing engine.
    if (run/'circuit.cir').read_text().split()!=netlist(graph).split(): raise ValueError('Graph and saved netlist differ; rerun simulation')
    log=(run/'simulation.log').read_text(errors='replace')
    if not re.search(r'(?i)No\.\s*of\s*Data\s*Rows\s*:\s*[1-9]\d*',log) or re.search(r'(?im)^\s*(error|fatal)\b|singular matrix|no convergence|simulation interrupted',log): raise ValueError('Simulation log does not confirm successful DC analysis')
    voltage,cs=electrical(graph,read_log(log))
    layout=cycle_layout(cs) if all(n==2 for n in nodes.values()) else bus_layout(cs,graph['ground'])
    topology=verify_layout(layout,cs)
    svg,count=render_svg(layout,voltage,graph['ground'])
    replacements=dict(DEMO='Demonstration using synthetic DC data. ' if any('Synthetic fixture' in a for a in graph.get('assumptions',[])) else '',NAME=ESC(Path(str(status.get('input',run.name))).parent.name or run.name), MODE=ESC(layout['mode']),PARTCOUNT=str(len(cs)),NETCOUNT=str(len(nodes)),MINWIDTH=str(min(600,layout['width'])),SVG=svg,ANIMATED=str(count),HANDWRITTEN='<a class="button" href="visual_simulation.html">Handwritten view</a>' if (run/'visual_simulation.html').is_file() else '',NODES=''.join(f'<tr><td>{ESC(n)}</td><td>{ESC(fmt(v,"V"))}</td></tr>' for n,v in voltage.items()),ASSUMPTIONS=''.join('<li>'+ESC(a)+'</li>' for a in graph.get('assumptions',status.get('assumptions',[]))),DATA=json.dumps(cs,allow_nan=False).replace('<','\\u003c'))
    page=re.sub(r'__([A-Z]+)__',lambda m:replacements[m[1]],PAGE)
    # Files are saved only after all checks pass.
    (run/'digital_schematic.svg').write_text(svg,encoding='utf-8')
    (run/'digital_topology.json').write_text(json.dumps(dict(layout=layout['mode'],net_terminals=topology,voltages=voltage,animated_segments=count,source_status=status['status'],recognition_verified=False),indent=2,allow_nan=False)+'\n',encoding='utf-8')
    results=dict(analysis='DC operating point',reference_node=graph['ground'],nodes=voltage,
                 components=[dict(id=c['id'],type=c['type'],value=c.get('value'),unit=c.get('unit'),
                                 voltage=c.get('voltage'),current=c.get('current'),power=c.get('power'),
                                 connections=c['connections']) for c in cs])
    (run/'simulation_results.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    out=run/'digital_simulation.html';out.write_text(page,encoding='utf-8')
    print('Layout:',layout['mode'],'| Components:',len(cs),'| Nets:',len(nodes),'| Animated segments:',count)
    print('Topology validation: PASS (against simulated graph, not original drawing)')
    print('Saved:',out);return out


def select_run(image,root):
    roots=[root] if root else [Path('outputs/lite_v3'),Path('outputs/lite_v2'),Path('outputs/lite')]
    for r in roots:
        folders=sorted((r/image.stem/'simulation_auto').glob('*/status.json'),reverse=True)
        if folders:return folders[0].parent  # never silently fall back past a failed latest run
    raise ValueError('No simulation run found; use --graph to execute Ngspice first')


def main():
    p=argparse.ArgumentParser(description=__doc__);group=p.add_mutually_exclusive_group(required=True)
    group.add_argument('--run',type=Path);group.add_argument('--image',type=Path);group.add_argument('--graph',type=Path,help='Run existing auto_simulate engine, then render')
    p.add_argument('--root',type=Path,help='Output root for --image; defaults to V3 then V2 then V1')
    a=p.parse_args()
    try:
        if a.graph:
            parent=a.graph.parent/'simulation_auto';before=set(parent.glob('*/status.json'))
            if not simulate_graph(a.graph,True):raise ValueError('Ngspice simulation skipped or failed')
            new=set(parent.glob('*/status.json'))-before
            if len(new)!=1:raise ValueError('Could not uniquely identify new simulation run')
            run=next(iter(new)).parent
        else:run=a.run or select_run(a.image,a.root)
        build(run)
    except (ValueError,KeyError,TypeError,OSError,ArithmeticError) as e:p.exit(1,'STOP: '+str(e)+'\n')

if __name__=='__main__':main()
