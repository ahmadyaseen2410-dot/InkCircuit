#!/usr/bin/env python3
"""InkCircuit: reusable HCD orchestration, reviewed graph validation, ngspice simulation.
Run --check first. No automatic downloads or modifications of upstream code.
"""
import argparse, base64, csv, hashlib, json, math, mimetypes, os, re, shutil, subprocess, sys
from collections import defaultdict, Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PASSIVE = {'resistor': ('R','ohm'), 'capacitor.unpolarized': ('C','f'),
           'capacitor.polarized': ('C','f'), 'inductor': ('L','h'), 'inductor.ferrite': ('L','h')}
ROLES = {'voltage.battery': ('V',('positive','negative'),'v'),
         'voltage.dc': ('V',('positive','negative'),'v'),
         'current.dc': ('I',('flowingfrom','flowingto'),'a'),
         'diode': ('D',('anode','cathode'),None),
         'diode.light_emitting': ('D',('anode','cathode'),None),
         'transistor.bjt': ('Q',('collector','base','emitter'),None),
         'transistor.fet': ('M',('drain','gate','source'),None)}
SKIP = {'text','junction','crossover','terminal','gnd','vss'}
MODELS = {'LED_GENERIC': 'D(IS=1e-18 N=2 RS=5)', 'D_GENERIC': 'D(IS=1e-14 N=1)',
          'NPN_GENERIC':'NPN(IS=1e-14 BF=100)', 'PNP_GENERIC':'PNP(IS=1e-14 BF=100)',
          'NMOS_GENERIC':'NMOS(LEVEL=1 VTO=1 KP=1m)', 'PMOS_GENERIC':'PMOS(LEVEL=1 VTO=-1 KP=1m)'}
SCRIPTS = ['scanify_folder.py','make_yolov10_crops_by_image.py','fuse_yolo_parseq.py',
           'suppress_component_regions.py','merge_points.py','remove_components.py','build_connections.py',
           'refine_component_types.py','infer_port_vitpose.py','build_final_json.py']

def dump(p, x):
    Path(p).write_text(json.dumps(x, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')

def read(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def norm(x): return re.sub(r'[^a-z0-9]', '', str(x or '').lower().replace('+','plus').replace('-','minus'))
def role(x): return {'plus':'positive','minus':'negative'}.get(norm(x), norm(x))
def finite(v): return isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v)

def value_of(text, unit):
    s = str(text).strip().replace('µ','u').replace('μ','u').replace('Ω','ohm').replace('ω','ohm')
    s = re.sub(r'\s+', '', s).replace('−','-')
    m = re.fullmatch(r'([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)(meg|[TGMkKmunpf])?(ohms?|[vVaAfFhH])?',s, re.I)
    if not m: return None
    number,prefix,suffix=m.groups(); suffix=(suffix or '').lower(); prefix=prefix or ''
    if suffix == 'ohms': suffix='ohm'
    # A bare F is a capacitance unit, not a femto prefix.
    if not suffix and prefix in ('F','f') and unit=='f': suffix,prefix='f',''
    if suffix and suffix!=unit: return None
    if not suffix and unit!='ohm': return None  # do not guess missing units for sources/reactive components
    scales={'':1,'T':1e12,'G':1e9,'M':1e6,'meg':1e6,'k':1e3,'K':1e3,'m':1e-3,'u':1e-6,'n':1e-9,'p':1e-12,'f':1e-15}
    if prefix.lower()=='meg': prefix='meg'
    if prefix not in scales: return None
    v=float(number)*scales[prefix]
    return v if math.isfinite(v) else None

def graph_from_hcd(src):
    epnet={}; grounds=set(); comps={int(c['id']):c for c in src['components']}
    for n in src['nets']:
        name='N'+str(n['id'])
        if any(comps.get(int(cid),{}).get('cls_name') in ('gnd','vss') for cid in n.get('component_ids',[])): grounds.add(name)
        for eid in n['endpoint_eids']:
            eid=int(eid)
            if eid in epnet: raise ValueError(f'Endpoint {eid} assigned to more than one net')
            epnet[eid]=name
    eps=defaultdict(list); texts=defaultdict(list)
    for e in src['endpoints']:
        if e.get('kind')=='terminal' and e.get('comp_id') is not None:
            eps[int(e['comp_id'])].append({'id':str(e['eid']), 'node':epnet.get(int(e['eid'])),
                'role':role(e.get('port_role')), 'x':e.get('x'), 'y':e.get('y'), 'role_confidence':e.get('port_conf')})
    for t in src.get('texts',[]):
        if t.get('matched_component_id') is not None: texts[int(t['matched_component_id'])].append(str(t.get('text','')))
    result=[]; count=Counter()
    for cid,c in sorted(comps.items()):
        typ=c.get('cls_name','unknown')
        refined=c.get('cls_name_refined','')
        if typ in SKIP: continue
        if refined=='current.dc': typ=refined
        spec=PASSIVE.get(typ) or ROLES.get(typ)
        prefix=spec[0] if spec else 'X'; count[prefix]+=1
        unit=spec[-1] if spec else None
        vals={v for t in texts[cid] if unit and (v:=value_of(t,unit)) is not None}
        ports=eps[cid]
        if typ in PASSIVE:
            for p in ports: p['role']='passive'
        subtype=str(c.get('subtype') or '')+' '+str(refined or '')
        model=None
        if typ=='diode': model='D_GENERIC'
        if typ=='diode.light_emitting': model='LED_GENERIC'
        if typ=='transistor.bjt':
            if 'pnp' in subtype.lower(): model='PNP_GENERIC'
            elif 'npn' in subtype.lower(): model='NPN_GENERIC'
        if typ=='transistor.fet':
            if re.search(r'pmos|pfet|p.channel',subtype,re.I): model='PMOS_GENERIC'
            elif re.search(r'nmos|nfet|n.channel',subtype,re.I): model='NMOS_GENERIC'
        result.append({'id':f'{prefix}{count[prefix]}','source_id':cid,'type':typ,'bbox':c.get('bbox'),
                       'value':next(iter(vals)) if len(vals)==1 else None,'unit':unit,'ocr':texts[cid],
                       'subtype':subtype.strip(),'model':model,'connections':ports})
    # Ground symbols with differing nets are the same SPICE reference by convention.
    for c in result:
        for p in c['connections']:
            if p['node'] in grounds: p['node']='0'
    return {'components':result, 'ground':'0' if grounds else None, 'source':'HCD predictions (not human verified)'}

def validate(graph):
    errors=[]; warnings=[]; ids=set(); occurrences=Counter(); adj=defaultdict(set)
    comps=graph.get('components',[])
    if not comps: errors.append('No components found')
    for c in comps:
        cid=str(c.get('id','')); typ=c.get('type'); ports=c.get('connections',[])
        spec=PASSIVE.get(typ) or ROLES.get(typ)
        if not spec: errors.append(f'{cid}: unsupported class {typ}'); continue
        if not re.fullmatch(spec[0]+r'[A-Za-z0-9_]+',cid) or cid.lower() in ids or cid.lower().startswith('v__ink_'): errors.append(f'{cid}: invalid or duplicate component ID')
        ids.add(cid.lower())
        expected=2 if typ in PASSIVE else len(spec[1])
        if len(ports)!=expected: errors.append(f'{cid}: expected {expected} terminals, got {len(ports)}')
        if typ in ROLES and sorted(role(p.get('role')) for p in ports)!=sorted(spec[1]): errors.append(f'{cid}: required roles {spec[1]}')
        if typ in ROLES and any(finite(p.get('role_confidence')) and p['role_confidence']<0.35 for p in ports):
            errors.append(f'{cid}: low-confidence terminal role; review and remove role_confidence after verifying')
        if spec[-1] is not None:
            v=c.get('value')
            if not finite(v) or (typ in PASSIVE and v<=0): errors.append(f'{cid}: missing/invalid {spec[-1]} value; OCR={c.get("ocr")}')
        allowed={'diode':{'D_GENERIC'},'diode.light_emitting':{'LED_GENERIC'},'transistor.bjt':{'NPN_GENERIC','PNP_GENERIC'},'transistor.fet':{'NMOS_GENERIC','PMOS_GENERIC'}}.get(typ)
        if allowed:
            if c.get('model') not in allowed: errors.append(f'{cid}: choose one of {sorted(allowed)}')
            else: warnings.append(f'{cid}: generic model {c["model"]}, not part-specific')
        nodes=[]
        for p in ports:
            n=p.get('node')
            if not isinstance(n,str) or not re.fullmatch(r'(?:0|[A-Za-z][A-Za-z0-9_]*)',n): errors.append(f'{cid}: unresolved/invalid node {n}'); continue
            n=n.upper(); nodes.append(n); occurrences[n]+=1
        if len(nodes)!=len(set(nodes)): errors.append(f'{cid}: terminals on same node; review short/tied pins')
        for n in nodes: adj[n].update(nodes)
    if not any(c.get('type') in ('voltage.battery','voltage.dc','current.dc') for c in comps): errors.append('No supported source detected')
    for n,k in occurrences.items():
        if k<2 and n!='0': errors.append(f'{n}: only one connected device terminal; review open wire')
    ground=graph.get('ground')
    if ground is None:
        if '0' in occurrences: ground='0'
        else:
            ground=next((p.get('node') for c in comps if c.get('type') in ('voltage.battery','voltage.dc') for p in c['connections'] if role(p.get('role'))=='negative'),None)
    ground=str(ground).upper() if ground is not None else None
    if ground not in occurrences: errors.append('No valid reference ground; set graph.ground to a node')
    else:
        seen=set(); todo=[ground]
        while todo:
            n=todo.pop()
            if n not in seen: seen.add(n); todo.extend(adj[n]-seen)
        if seen!=set(occurrences): errors.append('Disconnected electrical subgraphs')
        if '0' in occurrences and ground!='0': errors.append('Existing ground 0 must remain reference')
    return errors,warnings,ground

def netlist(graph, ground, tran=None):
    lines=['* InkCircuit generated circuit']; pins={}; vectors=[]; models=set()
    def nod(n): return '0' if n.upper()==ground else n.upper()
    # Zero-volt series sensors expose current into every terminal for all supported devices.
    for idx,c in enumerate(graph['components'],1):
        typ=c['type']; cid=c['id']; ports=c['connections']
        if typ in ROLES: ports=sorted(ports,key=lambda p: ROLES[typ][1].index(role(p['role'])))
        internal=[]; info=[]
        for j,p in enumerate(ports,1):
            n=nod(p['node']); inner=f'__inkpin_{idx}_{j}'; sensor=f'V__ink_{idx}_{j}'
            lines.append(f'{sensor} {n} {inner} 0'); internal.append(inner)
            info.append({'terminal':p.get('id',p.get('terminal',str(j))),'node':n,'role':p.get('role'),'vector':f'i({sensor.lower()})'}); vectors.append(f'i({sensor})')
        if typ in PASSIVE: tail=str(c['value'])
        elif typ in ('voltage.battery','voltage.dc','current.dc'): tail='DC '+str(c['value'])
        else:
            tail=c['model']; models.add(tail)
            if typ=='transistor.fet': internal.append(internal[2]) # bulk tied to source, explicit three-pin assumption
        lines.append(' '.join([cid,*internal,tail])); pins[cid]=info
    for m in sorted(models): lines.append(f'.model {m} {MODELS[m]}')
    ns=sorted({p['node'] for ps in pins.values() for p in ps if p['node']!='0'})
    vectors += [f'v({n})' for n in ns]
    analysis='op' if not tran else f'tran {tran[0]:.12g} {tran[1]:.12g}'
    lines += ['.control','set filetype=ascii',analysis,'write results.raw '+' '.join(vectors),'quit','.endc','.end']
    return '\n'.join(lines)+'\n',pins,ns

def parse_raw(path):
    text=Path(path).read_text(); head, sep, body=text.partition('Values:')
    if not sep or not re.search(r'Flags:\s*real\b',head,re.I): raise ValueError('Expected real ASCII ngspice raw output')
    n=int(re.search(r'No\. Variables:\s*(\d+)',head,re.I).group(1)); count=int(re.search(r'No\. Points:\s*(\d+)',head,re.I).group(1))
    names=[m.group(1).lower() for m in re.finditer(r'^\s*\d+\s+(\S+)\s+\S+\s*$',head.split('Variables:')[-1],re.M)]
    if len(names)!=n or count<1: raise ValueError('Invalid raw header')
    tokens=body.split(); rows=[]
    if len(tokens)!=count*(n+1): raise ValueError('Unexpected raw values count')
    for k in range(count):
        chunk=tokens[k*(n+1):(k+1)*(n+1)]
        if int(chunk[0])!=k: raise ValueError('Invalid raw point index')
        vals=list(map(float,chunk[1:]));
        if not all(map(math.isfinite,vals)): raise ValueError('Non-finite simulation result')
        rows.append(dict(zip(names,vals)))
    return rows

def simulate(graph,out,tran):
    errors,warnings,ground=validate(graph); dump(out/'validation.json',{'errors':errors,'warnings':warnings,'ground':ground})
    if errors: raise ValueError('Review required:\n'+'\n'.join(errors))
    if not shutil.which('ngspice'): raise ValueError('Install ngspice first: sudo apt install ngspice')
    if tran and (not all(map(math.isfinite,tran)) or not 0<tran[0]<tran[1] or tran[1]/tran[0]>200000): raise ValueError('Use 0 < STEP < STOP and at most 200000 nominal steps')
    cir,pins,ns=netlist(graph,ground,tran); (out/'circuit.cir').write_text(cir)
    raw=out/'results.raw'; raw.unlink(missing_ok=True)
    with (out/'simulation.log').open('w') as f:
        p=subprocess.run(['ngspice','-b','circuit.cir'],cwd=out,stdout=f,stderr=subprocess.STDOUT,timeout=180)
    log=(out/'simulation.log').read_text();
    if p.returncode or not raw.exists() or re.search(r'(?im)^\s*(?:fatal|error):|singular matrix|timestep too small',log): raise ValueError('ngspice failed or reported a convergence problem; see simulation.log')
    rows=parse_raw(raw); last=rows[-1]; volt={'0':0.0,**{n:last[f'v({n.lower()})'] for n in ns}}
    result={'status':'simulated_unverified','analysis':'transient' if tran else 'DC operating point','nodes':volt,'warnings':warnings,'components':{}}
    for cid,ps in pins.items():
        terms=[dict(p,current_A=last[p['vector']],voltage_V=volt[p['node']]) for p in ps]
        item={'terminals':terms,'power_W':sum(p['current_A']*p['voltage_V'] for p in terms)}
        if len(terms)==2: item.update(voltage_V=terms[0]['voltage_V']-terms[1]['voltage_V'],current_A=terms[0]['current_A'])
        result['components'][cid]=item
    if tran:
        with (out/'waveforms.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        result['time_s']=last.get('time')
    dump(out/'simulation_results.json',result); return result

def render(image,graph,result,out):
    payload=json.dumps({'graph':graph,'result':result},ensure_ascii=False).replace('<','\\u003c')
    mime=(mimetypes.guess_type(str(image))[0] or 'image/jpeg').split('/')[-1]
    encoded=base64.b64encode(image.read_bytes()).decode()
    html='''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>InkCircuit</title><style>body{font:16px system-ui;background:#101827;color:#e4edf8;margin:24px}main{display:grid;grid-template-columns:2fr 1fr;gap:20px}section{background:#202d40;padding:16px;border-radius:10px}svg{width:100%}rect{fill:transparent;stroke:#38bdf8;stroke-width:3;cursor:pointer}rect:hover{fill:#38bdf844}pre{white-space:pre-wrap;overflow-wrap:anywhere}button{margin:3px;padding:8px} @media(max-width:800px){main{grid-template-columns:1fr}}</style><h1>InkCircuit</h1><p>Simulation of recognized circuit — verify topology, values and device models against the drawing.</p><main><section><svg id="s"></svg></section><section><div id="buttons"></div><h2 id="name">Circuit results</h2><pre id="info"></pre><h3>Node voltages</h3><pre id="nodes"></pre><pre id="warnings"></pre></section></main><script>const d=__DATA__,s=document.getElementById('s'),NS='http://www.w3.org/2000/svg';function el(t,a){let e=document.createElementNS(NS,t);for(const [k,v] of Object.entries(a))e.setAttribute(k,v);s.append(e);return e}const img=new Image();img.onload=()=>{s.setAttribute('viewBox',`0 0 ${img.width} ${img.height}`);el('image',{href:img.src,width:img.width,height:img.height});for(const c of d.graph.components){if(Array.isArray(c.bbox)&&c.bbox.length===4){let [x,y,X,Y]=c.bbox;let r=el('rect',{x,y,width:X-x,height:Y-y});r.addEventListener('click',()=>show(c))}for(const p of c.connections)if(Number.isFinite(p.x)&&Number.isFinite(p.y))el('circle',{cx:p.x,cy:p.y,r:6,fill:'#22c55e','pointer-events':'none'});}};img.src='data:image/__MIME__;base64,__IMAGE__';function show(c){document.getElementById('name').textContent=c.id+' '+c.type;document.getElementById('info').textContent=JSON.stringify(d.result.components[c.id],null,2)}for(const c of d.graph.components){let b=document.createElement('button');b.textContent=c.id;b.onclick=()=>show(c);document.getElementById('buttons').append(b)}document.getElementById('nodes').textContent=JSON.stringify(d.result.nodes,null,2);document.getElementById('warnings').textContent=d.result.warnings.join('\\n');if(d.graph.components.length)show(d.graph.components[0]);</script>'''
    (out/'index.html').write_text(html.replace('__DATA__',payload).replace('__MIME__',mime).replace('__IMAGE__',encoded),encoding='utf-8')

def config(a, out=None):
    import yaml
    repo=a.repo.resolve(); cfg=yaml.safe_load((repo/'configs/paths.yaml').read_text()); w=cfg['weights']
    for k,v in list(w.items()): w[k]=str((repo/v).resolve())
    for k,rel in {'yolo_best':'yolo/finetuned.pt','parseq_ckpt':'parseq/best_parseq.pt','hawp_ckpt':'hawp/last_epoch_035.pth','bjt_ckpt':'dinov2/best_bjt_partial_ft.pt','fet_ckpt':'dinov2/best_mosfet_partial_ft.pt','dcsrc_ckpt':'dinov2/best_dcsrc_partial_ft.pt','pose2k_wts':'vitpose/best_coco_AP_epoch_30.pth','pose3k_wts':'vitpose/best_coco_AP_epoch_29.pth'}.items():
        candidate=a.weights_dir/rel
        if candidate.exists() or k=='yolo_best': w[k]=str(candidate.resolve())
    if a.hawp_weights: w['hawp_ckpt']=str(a.hawp_weights.resolve())
    if a.pose_dir:
        for k in ('pose2k_wts','pose3k_wts'): w[k]=str((a.pose_dir/Path(w[k]).name).resolve())
    if out:
        for section in ('paths','legacy'):
            for k,v in cfg[section].items():
                if isinstance(v,str) and v.startswith('outputs/run1'): cfg[section][k]=str(out/v.removeprefix('outputs/run1/')) if v!='outputs/run1' else str(out)
        cfg['paths']['src_img']=str(out/'input')
    return cfg

def check(a,cfg):
    errors=[]; repo=a.repo.resolve()
    needed=['yolo_best','parseq_ckpt','parseq_charset','hawp_cfg','hawp_ckpt']
    if not a.manual_roles: needed+=['bjt_ckpt','fet_ckpt','dcsrc_ckpt','pose2k_cfg','pose3k_cfg','pose2k_wts','pose3k_wts']
    for key in needed:
        p=Path(cfg['weights'][key]); print(('OK' if p.is_file() else 'MISSING'),key,p)
        if not p.is_file(): errors.append(f'Missing {key}')
    for script in SCRIPTS:
        if not (repo/'src/pipeline'/script).is_file(): errors.append(f'Missing HCD script {script}')
    if not a.manual_roles and not (repo/'third_party/mmpose/configs/_base_/default_runtime.py').exists(): errors.append('Initialize HCD git submodules')
    if a.device=='cpu':
        source=repo/'third_party/HAWP/hawp/fsl/model/models.py'
        if source.is_file() and any('register_buffer' in line and 'tspan' in line and '.cuda()' in line for line in source.read_text().splitlines()):
            errors.append('HAWP has hardcoded CUDA buffer initialization; apply the previously tested CPU patch before running')
    for label,py,mods in [('recognition',a.python,['torch','ultralytics','timm','cv2','yaml']),('HAWP',a.hawp_python,['torch','yacs','ninja'])]+([] if a.manual_roles else [('semantics',a.semantic_python,['torch','timm','mmcv','mmengine','mmpose','mmdet','mmpretrain'])]):
        code='import importlib.util,sys; m=[x for x in sys.argv[1:] if importlib.util.find_spec(x) is None]; print("Missing modules:",m); sys.exit(bool(m))'
        try:
            print('Checking',label,py); p=subprocess.run([py,'-c',code,*mods]);
            if p.returncode: errors.append(f'{label} dependencies missing')
        except OSError as e: errors.append(str(e))
    if not shutil.which('ngspice'): errors.append('ngspice not installed')
    if errors: raise ValueError('\n'.join(errors))
    print('Preflight passed (presence checks only; actual model loading not tested).')

def recognize(a,out,image,cfg):
    import yaml
    repo=a.repo.resolve(); stages=repo/'src/pipeline'; (out/'input').mkdir()
    # Stable internal filename avoids spaces/shell issues and keeps each run isolated.
    import cv2
    im=cv2.imread(str(image));
    if im is None: raise ValueError('Unreadable image')
    if not cv2.imwrite(str(out/'input/circuit.png'),im): raise ValueError('Cannot write input image')
    # Validate detector label mapping before the upstream scripts interpret numeric class IDs.
    code='from ultralytics import YOLO; import sys; m=YOLO(sys.argv[1]); n=m.names; expected=open(sys.argv[2]).read().splitlines(); actual=[n[i] for i in range(len(n))]; assert actual==expected, (actual,expected)'
    subprocess.run([a.python,'-c',code,cfg['weights']['yolo_best'],str(repo/cfg['paths']['classes_txt'])],check=True,cwd=repo)
    # CPU-only HAWP config. Known source-level .cuda() patch must already be applied on CPU.
    hcfg=yaml.safe_load(Path(cfg['weights']['hawp_cfg']).read_text()); hcfg['MODEL']['DEVICE']=a.device; hcfg['MODEL']['RESNETS']['PRETRAIN']=False
    (out/'hawp_config.yaml').write_text(yaml.safe_dump(hcfg)); cfg['weights']['hawp_cfg']=str(out/'hawp_config.yaml')
    cfgfile=out/'paths.yaml'; cfgfile.write_text(yaml.safe_dump(cfg,sort_keys=False))
    env=os.environ.copy(); env.update(HCD_PATHS_CONFIG=str(cfgfile),MPLBACKEND='Agg',OMP_NUM_THREADS='2',MAX_JOBS='2')
    env['PYTHONPATH']=os.pathsep.join([str(repo/'third_party/HAWP'),str(repo/'third_party/parseq-main'),str(repo),env.get('PYTHONPATH','')]);
    if a.device=='cpu': env['CUDA_VISIBLE_DEVICES']=''
    def run(name,cmd):
        print('\n==',name,'==',flush=True)
        with (out/'pipeline.log').open('a') as log:
            log.write('\n== '+name+' ==\n'); log.flush()
            p=subprocess.Popen(cmd,cwd=repo,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
            for line in p.stdout: print(line,end='',flush=True); log.write(line); log.flush()
            if p.wait(): raise RuntimeError(f'{name} failed; see {out}/pipeline.log')
    exp=Path(cfg['paths']['yolo_detect_exp']); exp.parent.mkdir(parents=True,exist_ok=True)
    run('YOLO',[a.python,'-c','from ultralytics import YOLO; import sys; YOLO(sys.argv[1]).predict(source=sys.argv[2], project=sys.argv[3], name=sys.argv[4], device=sys.argv[5], conf=float(sys.argv[6]), iou=.4, imgsz=640, save=True,save_txt=True,save_conf=True,save_crop=True,exist_ok=True)',cfg['weights']['yolo_best'],cfg['paths']['src_img'],str(exp.parent),exp.name,'cpu' if a.device=='cpu' else '0',str(a.conf)])
    def stage(name,py=a.python): run(name,[py,str(stages/name)])
    for name in SCRIPTS[:4]: stage(name)
    hp=Path(cfg['paths']['hawp_json']).parent
    run('HAWP',[a.hawp_python,'-u','-m','hawp.fsl.predict_circuit_batch_fixed','--config',cfg['weights']['hawp_cfg'],'--ckpt',cfg['weights']['hawp_ckpt'],'--input-dir',cfg['paths']['suppressed_img'],'--output-dir',str(hp),'--junc-th','0.25'])
    for name in SCRIPTS[4:7]: stage(name)
    if not a.manual_roles:
        for name in SCRIPTS[7:9]: stage(name,a.semantic_python)
    stage(SCRIPTS[9]); final=list(Path(cfg['paths']['final_result_root']).rglob('*.final.json'))
    if len(final)!=1: raise ValueError(f'Expected one final JSON, got {len(final)}')
    return graph_from_hcd(read(final[0])),out/'input/circuit.png'

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--image',type=Path); p.add_argument('--check',action='store_true'); p.add_argument('--repo',type=Path,default=ROOT.parent/'HCD_reference'); p.add_argument('--weights-dir',type=Path,default=ROOT/'modela/weights'); p.add_argument('--hawp-weights',type=Path); p.add_argument('--pose-dir',type=Path); p.add_argument('--python',default=sys.executable); p.add_argument('--hawp-python'); p.add_argument('--semantic-python'); p.add_argument('--device',choices=['cpu','cuda'],default='cpu'); p.add_argument('--conf',type=float,default=.25); p.add_argument('--manual-roles',action='store_true',help='Skip learned semantic stages; missing roles must be reviewed'); p.add_argument('--reviewed-graph',type=Path,help='Resume using a reviewed circuit_graph.json, no ML rerun'); p.add_argument('--final-json',type=Path,help='Import already generated HCD final JSON'); p.add_argument('--tran',type=float,nargs=2,metavar=('STEP','STOP')); p.add_argument('--output',type=Path,default=ROOT/'outputs/runs'); a=p.parse_args(); a.hawp_python=a.hawp_python or a.python; a.semantic_python=a.semantic_python or a.python
    if a.check: check(a,config(a)); return
    if not a.image or not a.image.is_file(): p.error('Provide an existing --image')
    if not 0<a.conf<=1: p.error('--conf must be in (0,1]')
    image=a.image.resolve(); name=re.sub(r'[^A-Za-z0-9_-]','_',image.stem); out=(a.output/name/datetime.now().strftime('%Y%m%d_%H%M%S_%f')).resolve(); out.mkdir(parents=True); print('Run folder:',out,flush=True)
    dump(out/'input_manifest.json',{'image':str(image),'sha256':hashlib.sha256(image.read_bytes()).hexdigest(),'manual_roles':a.manual_roles,'reviewed_graph':str(a.reviewed_graph) if a.reviewed_graph else None})
    if a.reviewed_graph:
        graph=read(a.reviewed_graph)
        # Compatibility with the original InkCircuit manually verified c2 graph.
        for c in graph.get('components',[]):
            if 'model' not in c and c.get('type') in ('diode','diode.light_emitting'):
                c['model']='LED_GENERIC' if c['type']=='diode.light_emitting' else 'D_GENERIC'
    elif a.final_json: graph=graph_from_hcd(read(a.final_json))
    else:
        cfg=config(a,out); check(a,cfg); graph,image=recognize(a,out,image,cfg)
    dump(out/'circuit_graph.json',graph)
    try: result=simulate(graph,out,a.tran)
    except ValueError:
        print('Graph saved for review:',out/'circuit_graph.json',flush=True); raise
    render(image,graph,result,out); print('Simulation results:',out/'simulation_results.json'); print('Open:',out/'index.html')

if __name__=='__main__':
    try: main()
    except (ValueError,RuntimeError,OSError,KeyError,subprocess.SubprocessError) as e: print('STOP:',e,file=sys.stderr); sys.exit(1)
