#!/usr/bin/env python3
"""InkCircuit DC visualization from existing successful auto_simulate output."""
import argparse
import base64
import html
import json
import math
import re
from collections import defaultdict, deque
from pathlib import Path
import cv2
import numpy as np
from skimage.morphology import skeletonize

NUMBER = r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?'

def read_log(log):
    values = {}
    for line in log.splitlines():
        m = re.fullmatch(r'\s*([\w#.@()\[\]-]+)\s*(?:=\s*|\s+)('+NUMBER+r')\s*', line)
        if m:
            v = float(m[2])
            if math.isfinite(v): values[m[1].lower()] = v
    return values

def electrical(graph, values):
    ground = graph['ground']
    cs = graph['components']
    nodes = sorted({p['node'] for c in cs for p in c['connections']})
    voltage = {n: 0.0 if n == ground else values.get(n.lower(), values.get('v('+n.lower()+')')) for n in nodes}
    if any(v is None for v in voltage.values()):
        raise ValueError('Missing node voltage in simulation.log: '+', '.join(n for n,v in voltage.items() if v is None))
    A = np.zeros((len(nodes), len(cs)))
    currents = []
    for j,c in enumerate(cs):
        a,b = [p['node'] for p in c['connections']]
        A[nodes.index(a),j] += 1; A[nodes.index(b),j] -= 1
        typ = c['type']; cid = c['id'].lower(); dv = voltage[a]-voltage[b]
        if typ == 'resistor': i = dv/c['value']
        elif typ == 'capacitor.unpolarized': i = 0.0
        elif typ == 'current.dc': i = c['value']
        else: i = values.get(cid+'#branch', values.get('@'+cid+'[id]'))
        currents.append(i)
    known = [j for j,i in enumerate(currents) if i is not None]
    unknown = [j for j,i in enumerate(currents) if i is None]
    if unknown:
        rhs = -A[:,known] @ np.array([currents[j] for j in known])
        x,_,rank,_ = np.linalg.lstsq(A[:,unknown],rhs,rcond=None)
        # Only infer unique currents consistent with Kirchhoff's current law.
        if rank == len(unknown) and np.max(np.abs(A[:,unknown] @ x-rhs)) < max(1e-7, 1e-4*np.max(np.abs(rhs))):
            for j,i in zip(unknown,x): currents[j] = float(i)
    details=[]
    for c,i in zip(cs,currents):
        a,b = [p['node'] for p in c['connections']]; dv = voltage[a]-voltage[b]
        details.append(dict(c, voltage=dv, current=i, power=None if i is None else dv*i))
    return voltage,details

def nearest(points, x,y, limit):
    d=(points[:,0]-y)**2+(points[:,1]-x)**2
    j=int(np.argmin(d))
    return tuple(map(int,points[j])) if d[j]<=limit**2 else None

def route(mask, p, q):
    # Skeletonize at native resolution for small drawings; cap work for large photos.
    h,w=mask.shape; scale=min(1.,1200/max(h,w))
    if scale<1:
        mask=cv2.resize(mask,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_AREA)
    skeleton=skeletonize(mask>0)
    points=np.argwhere(skeleton)
    if not len(points): return None
    limit=max(5,math.hypot(w,h)*.018*scale)
    a=nearest(points,p['x']*scale,p['y']*scale,limit)
    b=nearest(points,q['x']*scale,q['y']*scale,limit)
    if a is None or b is None or a==b: return None
    parent={a:None}; queue=deque([a]); H,W=skeleton.shape
    while queue and b not in parent:
        y,x=queue.popleft()
        for dy,dx in ((-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)):
            z=(y+dy,x+dx)
            if 0<=z[0]<H and 0<=z[1]<W and skeleton[z] and z not in parent:
                parent[z]=(y,x); queue.append(z)
    if b not in parent: return None
    path=[]; t=b
    while t is not None:
        path.append((t[1]/scale,t[0]/scale)); t=parent[t]
    path.reverse()
    arr=np.array(path,np.float32).reshape(-1,1,2)
    simplified=cv2.approxPolyDP(arr,1.3/scale,False).reshape(-1,2)
    return [(float(x),float(y)) for x,y in simplified]

def build(image, run, output):
    status=json.loads((run/'status.json').read_text())
    if status.get('status')!='simulated_unverified': raise ValueError('Select a successful simulation run, not a skipped or failed graph.')
    graph=json.loads((run/'circuit_graph_auto.json').read_text())
    voltage,cs=electrical(graph,read_log((run/'simulation.log').read_text()))
    bgr=cv2.imread(str(image)); mask=cv2.imread(str(run.parent.parent/'wire_binary.png'),0)
    if bgr is None or mask is None: raise ValueError('Image or wire_binary.png missing')
    h,w=bgr.shape[:2]
    if mask.shape!=(h,w): raise ValueError('Original image and wire mask dimensions differ')
    for c in cs:
        x,y,X,Y=c['bbox']
        if not (0<=x<X<=w and 0<=y<Y<=h): raise ValueError('Graph coordinates do not match image')
    contacts=defaultdict(list)
    for c in cs:
        for j,p in enumerate(c['connections']):
            i=c['current']; contacts[p['node']].append((p,None if i is None else (i if j==0 else -i)))
    # Each two-contact node has a uniquely directed path, if the wire pixels connect.
    # Branching nets are not animated: current division is not spatially resolved.
    animations=[]; skipped=0
    for n,ends in contacts.items():
        if len(ends)!=2: skipped+=1; continue
        (p,i),(q,j)=ends
        if i is None or j is None or abs(i+j)>max(1e-7,1e-4*max(abs(i),abs(j))): skipped+=1; continue
        if max(abs(i),abs(j))<1e-9: continue
        if i>0: p,q=q,p
        path=route(mask,p,q)
        if not path: skipped+=1; continue
        d='M '+' L '.join(f'{x:.1f},{y:.1f}' for x,y in path)
        animations.append(d)
    enc=base64.b64encode(cv2.imencode('.jpg',bgr,[cv2.IMWRITE_JPEG_QUALITY,94])[1]).decode()
    esc=lambda x:html.escape(str(x),quote=True)
    font=max(12,w*.014); rad=max(3,w*.0035)
    svg=[f'<image href="data:image/jpeg;base64,{enc}" width="{w}" height="{h}"/>']
    for c in cs:
        x,y,X,Y=c['bbox']; i=c['current']; typ=c['type']; cid=esc(c['id'])
        if typ=='diode.light_emitting' and i is not None and i>1e-5:
            opacity=min(.8,.20+abs(i)/.025)
            svg.append(f'<ellipse cx="{(x+X)/2}" cy="{(y+Y)/2}" rx="{max(12,(X-x)*.27)}" ry="{max(12,(Y-y)*.32)}" fill="#f6c944" opacity="{opacity:.2f}" filter="url(#glow)" pointer-events="none"/>')
        svg.append(f'<g class="part" tabindex="0" role="button" aria-label="Inspect {cid}" data-id="{cid}"><rect x="{x}" y="{y}" width="{X-x}" height="{Y-y}" rx="5" fill="transparent" stroke="#168d95" stroke-width="{max(2,w*.002)}" stroke-dasharray="8 5"/><text x="{x}" y="{max(font,y-5)}" font-size="{font}" fill="#124e59" stroke="white" stroke-width="3" paint-order="stroke">{cid}</text></g>')
    for n,ends in contacts.items():
        p=ends[0][0]; x,y=p['x'],p['y']; label=esc(f'{n} · {voltage[n]:.3g} V')
        svg.append(f'<circle cx="{x}" cy="{y}" r="{rad}" fill="#168d95" stroke="white"/><text x="{min(w-font*6,max(0,x+rad+3))}" y="{max(font,y-rad)}" font-size="{font}" fill="#17334c" stroke="white" stroke-width="4" paint-order="stroke" pointer-events="none">{label}</text>')
    for d in animations:
        for offset in (0,-1.2,-2.4):
            svg.append(f'<circle class="flow" r="{rad}" fill="#147db7" stroke="white" stroke-width="1.5" pointer-events="none"><animateMotion path="{d}" dur="3.6s" begin="{offset}s" repeatCount="indefinite"/></circle>')
    data=json.dumps(cs,allow_nan=False).replace('<','\\u003c')
    assumptions=''.join('<li>'+esc(a)+'</li>' for a in graph.get('assumptions',status.get('assumptions',[])))
    template='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>InkCircuit | DC simulation</title><style>
    *{box-sizing:border-box}body{margin:0;background:#edf2f5;color:#162e40;font:16px system-ui,sans-serif}main{max-width:1400px;margin:auto;padding:24px}header{display:flex;align-items:center;justify-content:space-between;gap:16px;flex-wrap:wrap}h1{font-size:28px;margin:0}small,.muted{color:#516679}.tag{background:#fff0d1;color:#74470a;padding:7px 12px;border-radius:20px;font-size:13px}section{background:white;border:1px solid #d6e1e7;border-radius:14px;padding:16px}.layout{display:grid;grid-template-columns:minmax(0,2fr) minmax(260px,1fr);gap:16px;margin-top:16px}.controls{display:flex;gap:8px;flex-wrap:wrap;margin:12px 0}button{padding:10px 14px;border-radius:8px;border:1px solid #a7bac6;background:#fff;color:#162e40;cursor:pointer;font:inherit}button:hover,button:focus-visible{background:#e1f2f3;outline:2px solid #168d95}svg{display:block;width:100%;height:auto;max-height:75vh}.part{cursor:pointer}.part:hover rect,.part:focus rect{fill:#168d9522;stroke:#0b6873;stroke-dasharray:none}.part:focus{outline:none}dl{display:grid;grid-template-columns:1fr 1fr;gap:12px}dt{color:#516679}dd{margin:0;font-weight:600}h2{font-size:19px;margin:0 0 12px}li{margin-bottom:8px}details{margin-top:16px}summary{cursor:pointer}#parts{display:flex;gap:8px;flex-wrap:wrap;margin:12px 0}@media(max-width:800px){main{padding:12px}.layout{grid-template-columns:1fr}svg{max-height:none}}@media(prefers-reduced-motion:reduce){.flow{display:none}}
    </style><main><header><div><h1>InkCircuit</h1><small>Handwritten circuit · DC operating point · __IMAGE__</small></div><span class="tag">Automatic candidate · unverified polarity</span></header><div class="layout"><section><h2>Circuit visualization</h2><div class="controls"><button id="play">Play</button><button id="pause">Pause</button><button id="reset">Reset animation</button></div><svg id="diagram" viewBox="0 0 __W__ __H__" aria-label="Detected circuit with simulated voltage and current overlays"><defs><filter id="glow"><feGaussianBlur stdDeviation="__BLUR__"/></filter></defs>__SVG__</svg><p class="muted">Blue dots show conventional current direction on resolved two-contact wire paths. Speed is illustrative, not physical. __SKIP__ nets could not be animated or have branching connections.</p></section><section><h2>Component details</h2><div id="parts"></div><h2 id="selected"></h2><dl id="stats" aria-live="polite"></dl><p class="muted">Signed power follows the passive sign convention: negative power means delivery. LED brightness is illustrative.</p><details><summary>Simulation assumptions</summary><ul>__ASSUMPTIONS__</ul></details></section></div></main><script>
    const components=__DATA__;const svg=document.getElementById('diagram');const list=document.getElementById('parts');const stats=document.getElementById('stats');const fmt=(v,u)=>v==null?'Unavailable':Number(v).toPrecision(5)+' '+u;function select(id){const c=components.find(v=>v.id===id);if(!c)return;document.getElementById('selected').textContent=c.id+' · '+c.type;stats.replaceChildren();for(const [k,v] of [['Value',fmt(c.value,c.unit||'')],['Terminal 1',c.connections[0].node+' '+c.connections[0].role],['Terminal 2',c.connections[1].node+' '+c.connections[1].role],['Voltage',fmt(c.voltage,'V')],['Current',fmt(c.current==null?null:c.current*1000,'mA')],['Power',fmt(c.power==null?null:c.power*1000,'mW')]]){const dt=document.createElement('dt'),dd=document.createElement('dd');dt.textContent=k;dd.textContent=v;stats.append(dt,dd)}}for(const c of components){const b=document.createElement('button');b.textContent=c.id;b.onclick=()=>select(c.id);list.append(b)}for(const g of svg.querySelectorAll('.part')){g.onclick=()=>select(g.dataset.id);g.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();select(g.dataset.id)}}}document.getElementById('play').onclick=()=>svg.unpauseAnimations();document.getElementById('pause').onclick=()=>svg.pauseAnimations();document.getElementById('reset').onclick=()=>{svg.setCurrentTime(0);svg.pauseAnimations()};if(matchMedia('(prefers-reduced-motion: reduce)').matches)svg.pauseAnimations();select(components[0].id);
    </script></html>'''
    replacements={'IMAGE':esc(image.name),'W':str(w),'H':str(h),'BLUR':str(max(5,w*.012)),'SVG':''.join(svg),'SKIP':str(skipped),'ASSUMPTIONS':assumptions,'DATA':data}
    # Single substitution pass so user-provided strings cannot trigger replacement.
    page=re.sub(r'__(IMAGE|W|H|BLUR|SVG|SKIP|ASSUMPTIONS|DATA)__',lambda m:replacements[m[1]],template)
    output.write_text(page,encoding='utf-8')
    print('Saved:',output,'\nAnimated wire paths:',len(animations),'\nNets without resolved animation:',skipped)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--image',type=Path,required=True)
    p.add_argument('--run',type=Path,help='Specific successful simulation run folder')
    p.add_argument('--root',type=Path,default=Path('outputs/lite_v2'))
    p.add_argument('--output',type=Path)
    a=p.parse_args()
    try:
        run=a.run
        if run is None:
            runs=sorted((a.root/a.image.stem/'simulation_auto').glob('*/status.json'),reverse=True)
            run=next((s.parent for s in runs if json.loads(s.read_text()).get('status')=='simulated_unverified'),None)
        if run is None: raise ValueError('No successful simulation run found. Execute auto_simulate.py first.')
        build(a.image,run,a.output or run/'visual_simulation.html')
    except (ValueError,KeyError,OSError,TypeError) as e: p.exit(1,'STOP: '+str(e)+'\n')

if __name__=='__main__': main()
