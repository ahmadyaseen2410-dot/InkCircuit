#!/usr/bin/env python3
"""InkCircuit lightweight connectivity: Stage 2 JSON + OpenCV, no model loading.
Assumes dark ink on light paper; detected crossovers are paired conservatively.
Outputs a candidate graph for human review; polarity is deliberately not guessed.
"""
import argparse
import json
import os
import time
from pathlib import Path
import math
from collections import Counter
import cv2
import numpy as np
from crossover_connectivity import split_crossovers

PASSIVE = {'resistor': 'ohm', 'capacitor.unpolarized': 'f', 'inductor': 'h', 'inductor.ferrite': 'h'}
SOURCES = {'voltage.battery', 'voltage.dc'}
DIODES = {'diode', 'diode.light_emitting'}
SUPPORTED = set(PASSIVE) | SOURCES | DIODES


def save(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')


def box(obj, w, h):
    vals = list(map(float, obj['bbox']))
    if len(vals) != 4 or not all(map(math.isfinite, vals)) or vals[0]>=vals[2] or vals[1]>=vals[3]:
        raise ValueError('Invalid bbox: '+str(obj))
    x,y,X,Y = vals
    x,y,X,Y = max(0,math.floor(x)),max(0,math.floor(y)),min(w,math.ceil(X)),min(h,math.ceil(Y))
    if x>=X or y>=Y: raise ValueError('Box outside image: '+str(obj))
    return x,y,X,Y


def analyze(image, meta, out, reach_ratio=.008, min_ratio=.012):
    _profile_started = time.perf_counter()
    _profile = {}
    _t = time.perf_counter()
    bgr=cv2.imread(str(image))
    _profile['image_read_seconds'] = time.perf_counter() - _t
    if bgr is None: raise ValueError('Cannot read image '+str(image))
    h,w=bgr.shape[:2]; diag=math.hypot(w,h)
    if Path(meta['image']).name!=image.name or meta['image_size']!=[w,h]:
        raise ValueError('Stage 2 JSON does not match image name or dimensions. Regenerate OCR for this image.')
    comps=meta['components']; texts=meta['texts']; structural=meta.get('structural',[])
    if not comps: raise ValueError('No components detected')
    ids=[str(c['id']) for c in comps]
    if len(set(ids))!=len(ids): raise ValueError('Duplicate component IDs')
    boxes=[box(c,w,h) for c in comps]; issues=[]; notes=[]
    if any(c['type'] not in SUPPORTED for c in comps): issues.append('Unsupported components present: '+', '.join(sorted({c['type'] for c in comps if c['type'] not in SUPPORTED})))
    for i,(x,y,X,Y) in enumerate(boxes):
        for j,(a,b,A,B) in enumerate(boxes[:i]):
            if max(x,a)<min(X,A) and max(y,b)<min(Y,B): issues.append(f'{ids[i]} and {ids[j]} overlap; review detection boxes')
    # Local contrast threshold, robust to uneven illumination; small close repairs tiny gaps only.
    _t = time.perf_counter()
    gray=cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
    block=max(15,round(diag*.025)|1)
    block=min(block, (min(w,h)-1)|1)
    if block<3: raise ValueError('Image too small')
    binary=cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY_INV,block,10)
    k=max(3, min(5, round(diag*.0015)|1))
    binary=cv2.morphologyEx(binary,cv2.MORPH_CLOSE,np.ones((k,k),np.uint8))
    # Mask *after* closing, so no symbol is accidentally bridged by morphology.
    for x,y,X,Y in boxes+[box(t,w,h) for t in texts]: binary[y:Y,x:X]=0
    _profile['opencv_preprocess_seconds'] = time.perf_counter() - _t
    cv2.setNumThreads(2)
    crosses=[box(s,w,h) for s in structural if s['type']=='crossover']
    junctions=[box(s,w,h) for s in structural if s['type']=='junction']
    _t = time.perf_counter()
    binary,count,lab,stats,cross_errors,cross_notes,cross_details=split_crossovers(
        binary,crosses,junctions,boxes+[box(t,w,h) for t in texts])
    _profile['crossover_and_connected_component_labeling_seconds'] = time.perf_counter() - _t
    issues.extend(cross_errors); notes.extend(cross_notes)
    reach=max(3,round(diag*reach_ratio)); minimum=max(5,round(diag*min_ratio))

    # Adaptive connectivity-aware filtering
    small = max(3, round(diag * .003))
    extended = max(reach + 2, round(reach * 1.75))

    eligible = np.zeros(count, dtype=bool)
    keep = np.zeros(count, dtype=bool)

    for n in range(1, count):
        span = max(
            stats[n, cv2.CC_STAT_WIDTH],
            stats[n, cv2.CC_STAT_HEIGHT]
        )
        area = stats[n, cv2.CC_STAT_AREA]

        eligible[n] = span >= small and area >= small
        keep[n] = span >= minimum and area >= minimum

    def find_contacts(bbox, radius, allowed):
        x, y, X, Y = bbox

        a, b = max(0, x-radius), max(0, y-radius)
        A, B = min(w, X+radius), min(h, Y+radius)

        region = lab[b:B, a:A]
        yy, xx = np.ogrid[b:B, a:A]

        d = np.maximum(
            np.maximum(x-xx, xx-(X-1)),
            np.maximum(y-yy, yy-(Y-1))
        )

        ring = (d > 0) & (d <= radius) & allowed[region]
        result = []

        for n in np.unique(region[ring]):
            ys, xs = np.where(ring & (region == n))

            if len(xs) < 2:
                continue

            distances = d[ys, xs]
            close = distances <= distances.min() + max(1, k//2)

            px = int(round(np.median(xs[close]))) + a
            py = int(round(np.median(ys[close]))) + b

            result.append((int(n), px, py))

        return sorted(result, key=lambda t: (t[2], t[1]))

    # Find short fragments that connect multiple components.
    _terminal_started = time.perf_counter()
    raw_contacts = [
        find_contacts(bbox, reach, eligible)
        for bbox in boxes
    ]

    support = Counter()

    for cs in raw_contacts:
        support.update({t[0] for t in cs})

    recovered = 0

    for n, total in support.items():
        if eligible[n] and total >= 2 and not keep[n]:
            keep[n] = True
            recovered += 1

    notes.append(f"Short wire fragments retained: {recovered}")

    contacts = [
        find_contacts(bbox, reach, keep)
        for bbox in boxes
    ]

    anchors = Counter(
        t[0] for cs in contacts for t in cs
    )

    # Recover a missing terminal only when one unique
    # additional candidate has existing connectivity evidence.
    for i, cs in enumerate(contacts):
        if comps[i]["type"] not in SUPPORTED or len(cs) != 1:
            continue

        existing = {t[0] for t in cs}

        nearby = find_contacts(boxes[i], extended, keep)

        alternatives = [
            t for t in nearby
            if t[0] not in existing and anchors[t[0]] >= 1
        ]

        if len(alternatives) == 1:
            cs.append(alternatives[0])
            cs.sort(key=lambda t: (t[2], t[1]))

            issues.append(
                f"{ids[i]}: recovered terminal using expanded "
                "search; verify connection"
            )

    binary[~keep[lab]] = 0
    _profile['terminal_contact_detection_seconds'] = time.perf_counter() - _terminal_started

    _graph_started = time.perf_counter()
    nodes={n:f'N{i}' for i,n in enumerate(sorted({t[0] for cs in contacts for t in cs}),1)}
    graph={'source':'YOLO/PARSeq metadata + OpenCV candidate connectivity; review required', 'ground':None,'components':[]}
    colors=[(30,120,250),(40,180,30),(220,70,40),(180,60,200),(10,180,190),(160,90,20)]
    preview=bgr.copy(); wire_view=np.full_like(bgr,255)
    palette=np.full((count,3),255,np.uint8)
    palette[keep]=(180,180,180)
    for n in nodes: palette[n]=colors[(int(nodes[n][1:])-1)%len(colors)]
    wire_view=palette[lab]; mask=binary>0; preview[mask]=(preview[mask].astype(float)*.25+wire_view[mask].astype(float)*.75).astype(np.uint8)
    scale=max(.45,diag/2100); thickness=max(1,round(scale*2)); radius=max(4,round(diag*.003))
    uses=Counter()
    for c,bbox,cs in zip(comps,boxes,contacts):
        cid=str(c['id']); typ=c['type']; labels=c.get('labels') or []
        if typ=='diode' and any(str(t).strip().upper()=='LED' for t in labels):
            typ='diode.light_emitting'; notes.append(f'{cid}: LED subtype inferred from OCR label; verify')
        model='LED_GENERIC' if typ=='diode.light_emitting' else 'D_GENERIC' if typ=='diode' else None
        pins=[]
        for i,(n,x,y) in enumerate(cs,1):
            node=nodes[n]; uses[node]+=1; pid=f'P{i}'
            pins.append({'id':pid,'node':node,'role':'passive' if typ in PASSIVE else '', 'x':x,'y':y})
            color=colors[(int(node[1:])-1)%len(colors)]
            cv2.circle(preview,(x,y),radius,(255,255,255),-1); cv2.circle(preview,(x,y),radius,color,thickness+1)
            label=f'{cid}:{pid}/{node}'; pos=(max(0,min(x+radius,w-int(len(label)*scale*12))),max(15,y-radius))
            cv2.putText(preview,label,pos,cv2.FONT_HERSHEY_SIMPLEX,scale,(255,255,255),thickness+3,cv2.LINE_AA)
            cv2.putText(preview,label,pos,cv2.FONT_HERSHEY_SIMPLEX,scale,(15,15,15),thickness,cv2.LINE_AA)
        if typ in SUPPORTED and len(pins)!=2: issues.append(f'{cid}: expected 2 distinct wire nets, found {len(pins)}')
        unit=PASSIVE.get(typ,'v' if typ in SOURCES else None)
        val=c.get('value')
        if unit and (not isinstance(val,(int,float)) or isinstance(val,bool) or not math.isfinite(val) or (typ in PASSIVE and val<=0) or str(c.get('unit','')).lower()!=unit): issues.append(f'{cid}: missing/invalid {unit} value; review OCR')
        if typ=='voltage.dc': notes.append(f'{cid}: verify it is a DC voltage source, not a current source')
        graph['components'].append({'id':cid,'type':typ,'value':val,'unit':unit,'bbox':list(bbox),'ocr':labels,'model':model,'connections':pins})
        x,y,X,Y=bbox; cv2.rectangle(preview,(x,y),(X-1,Y-1),(90,100,100),thickness)
        cv2.putText(preview,cid,(x,max(15,y-5)),cv2.FONT_HERSHEY_SIMPLEX,scale,(10,10,10),thickness,cv2.LINE_AA)
    for n,num in uses.items():
        if num<2: issues.append(f'{n}: only one component contact; possible open wire')
    if not any(c['type'] in SOURCES for c in graph['components']): issues.append('No supported DC voltage source detected')
    out.mkdir(parents=True,exist_ok=True)
    save(out/'crossovers.json',cross_details)
    save(out/'circuit_graph.json',graph); save(out/'review.json',{'status':'review_required','issues':issues,'notes':notes,'assumptions':['Detected crossovers paired geometrically; unrecognized crossings remain possible','Logical wire nets may bridge crossover mask gaps','All values, source polarity and diode orientation require review'],'reach_px':reach,'min_wire_span_px':minimum})
    for name,img in [('wire_binary.png',binary),('wire_nodes.png',wire_view),('connectivity.jpg',preview)]:
        if not cv2.imwrite(str(out/name),img): raise OSError('Cannot save '+name)
    _profile['graph_construction_and_preview_overlay_seconds'] = time.perf_counter() - _graph_started
    _profile['total_analyze_seconds'] = time.perf_counter() - _profile_started
    _profile_file = os.environ.get('INKCIRCUIT_PROFILE_FILE')
    if _profile_file:
        try:
            Path(_profile_file).write_text(json.dumps(_profile, allow_nan=False, indent=2), encoding='utf-8')
        except OSError as exc:
            print('Profiling sidecar unavailable:', str(exc))
    print(f'{image.name}: {len(comps)} components, {len(nodes)} candidate nodes')
    for c in graph['components']:
        print(c['id'],c['type'],c['value'],[(p['id'],p['node'],(p['x'],p['y'])) for p in c['connections']])
    for issue in issues: print('REVIEW:',issue)
    for note in notes: print('NOTE:',note)
    print('Saved:',out, '\nConfirm connectivity and polarity before simulation.')
    return graph,issues


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--image',type=Path,required=True); p.add_argument('--meta',type=Path)
    p.add_argument('--output',type=Path,default=Path('outputs/lite'))
    p.add_argument('--reach',type=float,default=.008,help='Contact search radius as fraction of image diagonal')
    p.add_argument('--min-wire',type=float,default=.012,help='Minimum wire fragment span as fraction of image diagonal')
    a=p.parse_args()
    if not 0<a.reach<=.05 or not 0<a.min_wire<=.1: p.error('Invalid reach or minimum wire span')
    meta=a.meta or Path('outputs/ocr/results')/(a.image.stem+'.json')
    try: analyze(a.image,json.loads(meta.read_text(encoding='utf-8')),a.output/a.image.stem,a.reach,a.min_wire)
    except (ValueError,KeyError,TypeError,OSError) as e: p.exit(1,'STOP: '+str(e)+'\n')

if __name__=='__main__': main()
