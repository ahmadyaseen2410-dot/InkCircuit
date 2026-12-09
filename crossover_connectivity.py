"""Conservative crossover separation for InkCircuit (CPU/OpenCV).
YOLO crossover boxes are cut out, then four local arms are paired by direction.
Unresolved boxes remain blocking review issues. No image-specific coordinates.
"""
import math
import cv2
import numpy as np


def overlap(a, b):
    return max(a[0], b[0]) < min(a[2], b[2]) and max(a[1], b[1]) < min(a[3], b[3])


def split_crossovers(binary, crosses, junctions=(), masked_boxes=()):
    """Return binary, count, logical labels, stats, errors, notes, diagnostics.
    Boxes use clipped xyxy integer coordinates. Logical labels may be disjoint
    pixel regions joined through a detected crossover; pixel gaps are intentional.
    """
    h, w = binary.shape
    cut = binary.copy()
    errors, notes, details = [], [], []
    selected = []
    for i, rect in enumerate(crosses, 1):
        x, y, X, Y = rect
        pad = max(1, round(min(X-x, Y-y)*.08))
        r = (max(0,x-pad), max(0,y-pad), min(w,X+pad), min(h,Y+pad))
        band = max(2, min(8, round(min(X-x,Y-y)*.12)))
        a,b,A,B = r
        outer = (a-band,b-band,A+band,B+band)
        selected.append((i, r, outer))
    valid=[]
    for i,r,outer in selected:
        why = None
        if outer[0]<0 or outer[1]<0 or outer[2]>w or outer[3]>h:
            why='too close to image boundary'
        elif any(overlap(outer,t) for t in masked_boxes):
            why='near component or text mask'
        elif any(overlap(outer,t) for t in junctions):
            why='conflicting junction detection'
        elif any(i!=j and overlap(outer,o) for j,_,o in selected):
            why='overlapping crossover neighborhoods'
        if why:
            errors.append(f'Crossover {i}: unresolved ({why})')
            details.append({'index':i,'box':list(r),'status':'unresolved','reason':why})
        else:
            a,b,A,B=r; cut[b:B,a:A]=0
            valid.append((i,r,outer))
    count, lab, stats, _ = cv2.connectedComponentsWithStats(cut, connectivity=8)
    parent=list(range(count))
    def root(a):
        while parent[a]!=a:
            parent[a]=parent[parent[a]]; a=parent[a]
        return a
    def union(a,b):
        a,b=root(a),root(b)
        if a!=b: parent[max(a,b)]=min(a,b)
    for i,r,outer in valid:
        a,b,A,B=r; x,y,X,Y=outer
        local = cut[y:Y,x:X].copy()
        region = lab[y:Y,x:X]
        num, groups = cv2.connectedComponents(local, connectivity=8)
        cx,cy=(a+A-1)/2,(b+B-1)/2
        yy,xx=np.ogrid[y:Y,x:X]
        dist=np.maximum(np.maximum(a-xx,xx-(A-1)),np.maximum(b-yy,yy-(B-1)))
        arms=[]; why=None
        for j in range(1,num):
            touching=(groups==j)&(dist==1)
            if not np.any(touching): continue
            labels=np.unique(region[groups==j]); labels=labels[labels>0]
            if len(labels)!=1:
                why='arm does not map to a unique fragment'; break
            ys,xs=np.where(touching)
            px,py=float(xs.mean()+x),float(ys.mean()+y)
            dx,dy=px-cx,py-cy; length=math.hypot(dx,dy)
            if length<1:
                why='degenerate arm'; break
            arms.append((int(labels[0]),np.array([dx,dy])/length,[round(px,2),round(py,2)]))
        pairing=None
        if not why and len(arms)!=4: why=f'expected 4 arms, found {len(arms)}'
        if not why:
            options=[((0,1),(2,3)),((0,2),(1,3)),((0,3),(1,2))]
            scores=[]
            for pairs in options:
                dots=[float(arms[u][1]@arms[v][1]) for u,v in pairs]
                scores.append((sum(dots),max(dots),pairs))
            scores.sort(key=lambda q:q[0])
            score,worst,pairing=scores[0]
            if worst>-.75 or scores[1][0]-score<.30:
                why='ambiguous direction pairing'
            else:
                u,v=pairing[0]; s,t=pairing[1]
                if {root(arms[u][0]),root(arms[v][0])}&{root(arms[s][0]),root(arms[t][0])}:
                    why='two paths already share an outside wire fragment'
        entry={'index':i,'box':list(r),'arms':[{'fragment':a[0],'point':a[2]} for a in arms]}
        if why:
            errors.append(f'Crossover {i}: unresolved ({why})'); entry.update(status='unresolved',reason=why)
        else:
            for u,v in pairing: union(arms[u][0],arms[v][0])
            entry.update(status='paired_candidate',pairs=[list(p) for p in pairing])
            notes.append(f'Crossover {i}: paired four arms by geometry; candidate only')
        details.append(entry)
    # Compact logical labels and aggregate fragment statistics without allocating
    # extra full-image coordinate grids. Keep zero reserved for background.
    roots=[root(i) for i in range(count)]
    mapping={r:i for i,r in enumerate(sorted(set(roots)))}
    lut=np.array([mapping[r] for r in roots],dtype=np.int32)
    if len(mapping)!=count:
        new=np.zeros((len(mapping),5),dtype=np.int32)
        new[0]=stats[0]
        for i in range(1,count):
            j=lut[i]; x,y,W,H,area=map(int,stats[i])
            if new[j,4]==0: new[j]=stats[i]
            else:
                a,b,ww,hh,old=map(int,new[j]); A=max(a+ww,x+W); B=max(b+hh,y+H)
                a=min(a,x); b=min(b,y); new[j]=[a,b,A-a,B-b,old+area]
        lab=lut[lab]; stats=new; count=len(mapping)
    # Check final logical labels, including unions from later crossings.
    # Sharing a net through an external path can be legitimate, but this
    # conservative implementation cannot verify that interpretation.
    for entry in details:
        if entry['status']!='paired_candidate': continue
        u,v=entry['pairs'][0]; s,t=entry['pairs'][1]
        arms=entry['arms']
        if root(arms[u]['fragment'])==root(arms[s]['fragment']):
            entry.update(status='unresolved',reason='paired paths merge elsewhere')
            errors.append(f"Crossover {entry['index']}: unresolved (paired paths merge elsewhere)")
    return cut,count,lab,stats,errors,notes,details


def install(target):
    """Patch the existing V2 file, preserving its terminal recovery code."""
    from pathlib import Path
    import shutil
    target=Path(target)
    code=target.read_text()
    if 'from crossover_connectivity import split_crossovers' in code:
        print('Crossover upgrade already installed'); return
    if 'Short wire fragments retained:' not in code:
        raise SystemExit('Expected the V2 connectivity script with adaptive filtering. No changes made.')
    replacements=[
        ('import numpy as np\n','import numpy as np\nfrom crossover_connectivity import split_crossovers\n'),
        ("    if any(c['type']=='crossover' for c in structural): issues.append('Crossover detected: this prototype cannot separate crossing wires. Review manually.')\n",''),
        ('    count, lab, stats, _=cv2.connectedComponentsWithStats(binary,connectivity=8)\n',
         "    crosses=[box(s,w,h) for s in structural if s['type']=='crossover']\n"
         "    junctions=[box(s,w,h) for s in structural if s['type']=='junction']\n"
         "    binary,count,lab,stats,cross_errors,cross_notes,cross_details=split_crossovers(\n"
         "        binary,crosses,junctions,boxes+[box(t,w,h) for t in texts])\n"
         "    issues.extend(cross_errors); notes.extend(cross_notes)\n"),
        ("    out.mkdir(parents=True,exist_ok=True)\n", "    out.mkdir(parents=True,exist_ok=True)\n    save(out/'crossovers.json',cross_details)\n"),
        ("'No unconnected crossings','All electrical connections continuous in binary mask'", "'Detected crossovers paired geometrically; unrecognized crossings remain possible','Logical wire nets may bridge crossover mask gaps'"),
        ('Assumes dark ink on light paper, continuous wires, no unconnected crossings.', 'Assumes dark ink on light paper; detected crossovers are paired conservatively.'),
    ]
    for old,new in replacements:
        if code.count(old)!=1:
            raise SystemExit('Patch anchor mismatch; no changes made: '+old[:100])
        code=code.replace(old,new,1)
    compile(code,str(target),'exec')
    backup=target.with_name(target.stem+'_v2_backup.py')
    if not backup.exists(): shutil.copy2(target,backup)
    target.write_text(code)
    print('Crossover upgrade installed; backup:',backup)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--install', metavar='V2_SCRIPT')
    args=parser.parse_args()
    if args.install:
        install(args.install)
        raise SystemExit(0)
    # Synthetic checks; no real circuit images or YOLO required.
    def canvas(): return np.zeros((160,160),np.uint8)
    for diagonal in (False,True):
        im=canvas()
        if diagonal:
            cv2.line(im,(15,15),(145,145),255,3); cv2.line(im,(15,145),(145,15),255,3)
            pts=[(20,20),(140,140),(20,140),(140,20)]
        else:
            cv2.line(im,(10,80),(150,80),255,3); cv2.line(im,(80,10),(80,150),255,3)
            pts=[(20,80),(140,80),(80,20),(80,140)]
        _,_,lab,_,err,_,_=split_crossovers(im,[(68,68,92,92)])
        p,q,r,s=[lab[y,x] for x,y in pts]
        assert not err and p==q and r==s and p!=r and p>0 and r>0, err
    im=canvas(); cv2.line(im,(10,80),(150,80),255,3); cv2.line(im,(80,10),(80,80),255,3)
    assert split_crossovers(im,[(68,68,92,92)])[4]
    im=canvas(); cv2.line(im,(10,80),(150,80),255,3); cv2.line(im,(80,10),(80,150),255,3)
    assert split_crossovers(im,[(68,68,92,92)],[(77,77,83,83)])[4]
    _,_,lab,_,err,_,_=split_crossovers(im,[])
    assert not err and lab[80,20]==lab[20,80]>0
    im=canvas(); cv2.line(im,(10,80),(150,80),255,3)
    for x in (50,110): cv2.line(im,(x,10),(x,150),255,3)
    _,_,lab,_,err,_,_=split_crossovers(im,[(40,70,60,90),(100,70,120,90)])
    assert not err and lab[80,20]==lab[80,140] and len({lab[80,20],lab[20,50],lab[20,110]})==3,err
    print('6 synthetic crossover checks passed')
