"""Evaluate a trusted Ultralytics detection checkpoint against mapped YOLO box labels."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import time

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import psutil
import torch
from ultralytics import YOLO, __version__


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


def csv_file(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def iou(a, b):
    intersection = np.maximum(0, np.minimum(a[:, None, 2:4], b[None, :, 2:4]) -
                              np.maximum(a[:, None, :2], b[None, :, :2])).prod(axis=2)
    aa = (a[:, 2:4] - a[:, :2]).prod(axis=1)
    bb = (b[:, 2:4] - b[:, :2]).prod(axis=1)
    return intersection / np.maximum(aa[:, None] + bb[None, :] - intersection, 1e-12)


def match(p, g, overlap, threshold, same_class):
    paired = {}
    used = set()
    for pi in range(len(p)):
        candidates = [gi for gi in np.argsort(-overlap[pi], kind="stable")
                      if gi not in used and overlap[pi, gi] >= threshold and
                      (not same_class or p[pi, 5] == g[gi, 4])]
        if candidates:
            gi = int(candidates[0])
            used.add(gi)
            paired[pi] = gi
    return paired


def ratio(a, b):
    return a / b if b else None


def f1(p, r):
    return 2*p*r/(p+r) if p and r else (0.0 if r is not None else None)


def labels(path, mapping, w, h, audit):
    out = []
    if not path.is_file():
        audit["missing_sidecars"] += 1
        return None
    seen = set()
    source_counts = Counter()
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            cid, x, y, bw, bh = map(float, line.split())
            xyxy = (x-bw/2, y-bh/2, x+bw/2, y+bh/2)
            if (not np.isfinite((cid, x, y, bw, bh)).all() or cid < 0 or
                    cid != int(cid) or bw <= 0 or bh <= 0 or
                    min(xyxy) < -0.000002 or max(xyxy) > 1.000002):
                raise ValueError("invalid normalized box")
        except ValueError as exc:
            audit["invalid_label_rows"].append([str(path), number, str(exc)])
            return None
        key = (int(cid), *xyxy)
        source_counts[str(int(cid))] += 1
        if key in seen:
            audit["duplicate_annotation_rows"] += 1
            continue
        seen.add(key)
        if int(cid) in mapping:
            out.append((*np.clip(np.array(xyxy), 0, 1)*[w,h,w,h], mapping[int(cid)]))
    audit["source_class_instances"].update(source_counts)
    return np.array(out, dtype=float).reshape(-1, 5)


def transform(image, gt, condition, rng):
    h, w = image.shape[:2]
    if condition in ("rotate90", "skew"):
        if condition == "rotate90":
            matrix = np.array([[0, 1, 0], [-1, 0, w]], dtype=float)
            image = cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
        else:
            matrix = np.array([[.9, .10*w/h, 0], [.025*h/w, .95, .01*h]])
            image = cv2.warpAffine(image, matrix, (w,h), borderValue=(255,255,255))
        if len(gt):
            x,y,X,Y = gt[:, :4].T
            corners = np.stack((np.stack((x,y),1), np.stack((x,Y),1),
                                np.stack((X,y),1), np.stack((X,Y),1)),1)
            warped = corners @ matrix[:, :2].T + matrix[:, 2]
            gt = gt.copy()
            gt[:, :4] = np.concatenate((warped.min(axis=1), warped.max(axis=1)), axis=1)
    elif condition == "low_resolution":
        scale = min(1, 320/max(h,w))
        small = cv2.resize(image, (max(1,round(w*scale)),max(1,round(h*scale))),
                           interpolation=cv2.INTER_AREA)
        image = cv2.resize(small,(w,h),interpolation=cv2.INTER_LINEAR)
    elif condition == "blur":
        image = cv2.GaussianBlur(image, (0,0), 2.0*max(h,w)/640)
    elif condition == "noise":
        image = np.clip(image.astype(np.float32)+rng.normal(0,18,(h,w,1)),0,255).astype(np.uint8)
    elif condition == "shadow":
        y,x = np.ogrid[:h,:w]
        shading = 1-.55*np.clip((x/w+.4*y/h-.35)/.65,0,1)
        image = (image*shading[:,:,None]).astype(np.uint8)
    return image, gt


def plot_curve(path, x, curves, names, xlabel, ylabel):
    fig, ax = plt.subplots(figsize=(8,5))
    if curves:
        for cid, y in curves.items():
            ax.plot(x,y,alpha=.65,label=names[cid])
        ax.plot(x,np.mean(list(curves.values()),axis=0),color="black",label="macro")
        if len(curves) <= 16:
            ax.legend(fontsize=8)
    ax.set(xlim=(0,1),ylim=(0,1),xlabel=xlabel,ylabel=ylabel)
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(path,dpi=150)
    plt.close(fig)


def scores(records, names, mapped, conf, minimum, evidence, out):
    ious = np.linspace(.5,.95,10)
    points = np.linspace(0,1,101)
    confidence_grid = np.linspace(0,1,201)
    confmat = np.zeros((len(mapped)+1,len(mapped)+1),dtype=int)
    index = {cid:i for i,cid in enumerate(mapped)}
    ranked = defaultdict(list)
    support = Counter()
    counts = defaultdict(Counter)
    img_rows = []
    cases = []
    errors = Counter()
    for rec in records:
        p,g = rec["pred"],rec["gt"]
        if g is None:
            img_rows.append(dict(image=rec["file"],width=rec["width"],height=rec["height"],
                                 latency_ms=rec["ms"],predictions=int(sum(p[:,4]>=conf)),
                                 instances=None,tp=None,fp=None,fn=None))
            continue
        p = p[np.isin(p[:,5],mapped)]
        overlap = iou(p,g)
        # Class-aware scoring uses confidence-ordered, one-to-one matching.
        hits = [match(p,g,overlap,t,True) for t in ious]
        for pi,pred in enumerate(p):
            ranked[int(pred[5])].append((pred[4], [pi in result for result in hits]))
        support.update(map(int,g[:,4]))
        fixed = p[:,4]>=conf
        fixed_match = {pi:gi for pi,gi in hits[0].items() if fixed[pi]}
        gt_hit = set(fixed_match.values())
        fp = [pi for pi in np.flatnonzero(fixed) if pi not in fixed_match]
        fn = [gi for gi in range(len(g)) if gi not in gt_hit]
        for pi in fixed_match:
            counts[int(p[pi,5])]["tp"] += 1
        for pi in fp:
            cid = int(p[pi,5])
            counts[cid]["fp"] += 1
            q = overlap[pi]
            if np.any((q>=.5)&(g[:,4]==cid)):
                errors["duplicate_same_class"] += 1
            elif np.any(q>=.5):
                errors["overlap_different_class"] += 1
            elif np.any((q>=.1)&(g[:,4]==cid)):
                errors["poor_localization_same_class"] += 1
            else:
                errors["background_or_unlabeled"] += 1
        for gi in fn:
            counts[int(g[gi,4])]["fn"] += 1
        scale = rec["imgsz"]/max(rec["width"],rec["height"])
        for gi, box in enumerate(g):
            if (box[2]-box[0])*(box[3]-box[1])*scale**2 < 32**2:
                errors["small_instances"] += 1
                errors["small_misses"] += gi in fn
        pp = p[fixed]
        blind = match(pp,g,overlap[fixed],.5,False)
        for pi,gi in blind.items():
            confmat[index[int(g[gi,4])],index[int(pp[pi,5])]] += 1
        for pi in set(range(len(pp)))-blind.keys():
            confmat[-1,index[int(pp[pi,5])]] += 1
        for gi in set(range(len(g)))-set(blind.values()):
            confmat[index[int(g[gi,4])],-1] += 1
        img_rows.append(dict(image=rec["file"],width=rec["width"],height=rec["height"],
                             latency_ms=rec["ms"],predictions=len(pp),instances=len(g),
                             tp=len(fixed_match),fp=len(fp),fn=len(fn)))
        cases.append((len(fp)+len(fn), len(fixed_match), rec, pp, g, fixed_match, fp, fn))

    rows, pr, cf = [], {}, {}
    total = Counter()
    for cid,name in names.items():
        n = support[cid]
        d = counts[cid]
        total.update(d)
        precision,recall = ratio(d["tp"],d["tp"]+d["fp"]),ratio(d["tp"],n)
        ap = None
        if n:
            sorted_preds = sorted(ranked[cid], key=lambda item:-item[0])
            if sorted_preds:
                confs = -np.array([v[0] for v in sorted_preds])
                cumulative = np.array([v[1] for v in sorted_preds]).cumsum(axis=0)
                recalls = cumulative/n
                precisions = cumulative/np.arange(1,len(cumulative)+1)[:,None]
                envelope = np.maximum.accumulate(precisions[::-1],axis=0)[::-1]
                curves = []
                for j in range(len(ious)):
                    inds = np.searchsorted(recalls[:,j],points,side="left")
                    curves.append(np.r_[envelope[:,j],0][inds])
                ap = np.mean(curves,axis=1)
                kept = np.searchsorted(confs,-confidence_grid,side="right")
                tp = np.r_[0,cumulative[:,0]][kept]
                cf[cid] = 2*tp/(kept+n)
                pr[cid] = curves[0]
            else:
                ap = np.zeros(len(ious))
                pr[cid] = np.zeros(len(points))
                cf[cid] = np.zeros(len(confidence_grid))
        if evidence != "held_out" or n < minimum:
            rating = "Insufficient evaluation data"
        elif (precision or 0)>=.85 and (recall or 0)>=.85 and ap[0]>=.90 and ap.mean()>=.65:
            rating = "Reliable"
        elif (recall or 0)<.50 or ap[0]<.50:
            rating = "Poorly performing"
        else:
            rating = "Needs improvement"
        rows.append(dict(class_id=cid,name=name,instances=n,predictions=d["tp"]+d["fp"] if cid in mapped else None,
                         tp=d["tp"] if cid in mapped else None,fp=d["fp"] if cid in mapped else None,
                         fn=d["fn"] if cid in mapped else None,precision=precision,recall=recall,
                         f1=f1(precision,recall),ap50=float(ap[0]) if ap is not None else None,
                         ap50_95=float(ap.mean()) if ap is not None else None,rating=rating))
    precision = ratio(total["tp"],total["tp"]+total["fp"])
    recall = ratio(total["tp"],total["tp"]+total["fn"])
    aps = [r for r in rows if r["ap50"] is not None]
    metrics = dict(scored_images=sum(r["instances"] is not None for r in img_rows),
                   instances=sum(support.values()), classes_with_ground_truth=len(aps),
                   tp=total["tp"],fp=total["fp"],fn=total["fn"],
                   map50=float(np.mean([r["ap50"] for r in aps])) if aps else None,
                   map50_95=float(np.mean([r["ap50_95"] for r in aps])) if aps else None,
                   precision=precision,recall=recall,f1=f1(precision,recall), errors=dict(errors))
    csv_file(out/"per_class_metrics.csv",rows)
    csv_file(out/"per_image_results.csv",img_rows)
    ticks = [names[c] for c in mapped]+["unmatched"]
    save_json(out/"confusion_counts.json",dict(labels=ticks,counts=confmat.tolist()))
    fig, ax = plt.subplots(figsize=(max(6,len(ticks)*.26),max(5,len(ticks)*.24)))
    ax.imshow(np.log1p(confmat),cmap="Blues")
    if len(ticks)<=15:
        for (y,x),v in np.ndenumerate(confmat):
            ax.text(x,y,str(v),ha="center",va="center",fontsize=8)
    ax.set(xticks=range(len(ticks)),yticks=range(len(ticks)),
           yticklabels=ticks,xlabel="Predicted class",ylabel="Ground-truth class")
    ax.set_xticklabels(ticks,rotation=60,ha="right")
    fig.tight_layout()
    fig.savefig(out/"confusion_matrix.png",dpi=150)
    plt.close(fig)
    plot_curve(out/"precision_recall_curve.png",points,pr,names,"Recall","Interpolated precision (IoU 0.50)")
    plot_curve(out/"f1_confidence_curve.png",confidence_grid,cf,names,"Confidence","F1 (IoU 0.50)")
    return metrics,cases


def overlay(case, names, destination):
    error_count, tp_count, rec, preds, gt, paired, fp, fn = case
    im = cv2.imread(rec["path"])
    im,_ = transform(im, gt, rec["condition"], np.random.default_rng(rec["seed"]))
    scale = min(1, 1000/max(im.shape[:2]))
    h,w = im.shape[:2]
    canvas = cv2.resize(im,(round(w*scale),round(h*scale)))
    left,right = canvas.copy(),canvas.copy()
    def draw(target, box, text, color):
        x,y,X,Y = np.round(box[:4]*scale).astype(int)
        cv2.rectangle(target,(x,y),(X,Y),color,2)
        cv2.putText(target,text,(x,max(12,y-3)),cv2.FONT_HERSHEY_SIMPLEX,.42,color,1,cv2.LINE_AA)
    for i,row in enumerate(gt):
        draw(left,row,names[int(row[4])],(20,20,200) if i in fn else (20,125,20))
    for i,row in enumerate(preds):
        draw(right,row,f"{names[int(row[5])]} {row[4]:.2f}",(20,20,200) if i in fp else (20,125,20))
    panel = np.concatenate((left,right),axis=1)
    return cv2.imwrite(str(destination),panel)


def profile(model, weights):
    net = model.model
    return dict(sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
                size_bytes=weights.stat().st_size,architecture=net.yaml["yaml_file"],
                head=type(net.model[-1]).__name__,parameters=sum(p.numel() for p in net.parameters()),
                stride=net.stride.tolist(),classes=model.names, torch_version=torch.__version__,
                ultralytics_version=__version__,training={k:model.ckpt.get(k) for k in
                ("date","version","train_args","train_metrics","train_results")})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights",type=Path,required=True)
    ap.add_argument("--images",type=Path,required=True)
    ap.add_argument("--labels",type=Path,required=True)
    ap.add_argument("--mapping",type=Path,required=True,help="JSON mapping source IDs to checkpoint class names.")
    ap.add_argument("--exclude-gt",action="append",default=[],metavar="IMAGE",
                    help="Retain inference but exclude an explicitly identified image from scoring.")
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--evidence",choices=("diagnostic","held_out"),default="diagnostic")
    ap.add_argument("--device",default="auto")
    ap.add_argument("--imgsz",type=int,default=640)
    ap.add_argument("--conf",type=float,default=.25)
    ap.add_argument("--ap-floor",type=float,default=.001)
    ap.add_argument("--max-det",type=int,default=956)
    ap.add_argument("--threads",type=int,default=4)
    ap.add_argument("--minimum",type=int,default=30)
    ap.add_argument("--robustness",action="store_true")
    ap.add_argument("--robustness-limit",type=int,default=0,
                    help="Use a deterministic hash-ordered sample of valid labeled images for perturbations.")
    ap.add_argument("--robustness-only",action="store_true")
    ap.add_argument("--profile-only",action="store_true")
    args = ap.parse_args()
    if not 0 < args.ap_floor <= args.conf <= 1 or min(args.imgsz,args.threads,args.minimum,args.max_det)<1:
        ap.error("invalid confidence, image size, thread count, support or detection cap")
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    device = ("0" if torch.cuda.is_available() else "cpu") if args.device=="auto" else args.device
    process = psutil.Process()
    initial_rss = process.memory_info().rss
    model = YOLO(str(args.weights.resolve()))
    args.output.mkdir(parents=True,exist_ok=False)
    meta = profile(model,args.weights)
    save_json(args.output/"checkpoint.json",meta)
    if args.profile_only:
        return
    names = model.names
    ids = {v:k for k,v in names.items()}
    source_map = json.loads(args.mapping.read_text(encoding="utf-8-sig"))
    mapping = {int(k):ids[v] for k,v in source_map.items()}
    mapped = sorted(set(mapping.values()))
    audit = dict(missing_sidecars=0,invalid_label_rows=[],duplicate_annotation_rows=0,
                 source_class_instances=Counter(),missing_images=[],orphan_sidecars=[],
                 excluded_ground_truth=[],ambiguous_sidecars=[])
    inputs = sorted(p for p in args.images.rglob("*") if p.suffix.lower() in
                    (".jpg",".jpeg",".png",".bmp",".webp",".tif",".tiff"))
    if not inputs:
        ap.error("no input images")
    paths, hashes, dhashes = [],defaultdict(list),{}
    candidates = Counter(p.relative_to(args.images).with_suffix(".txt") for p in inputs
                         if p.relative_to(args.images).as_posix() not in args.exclude_gt)
    for p in inputs:
        im = cv2.imread(str(p))
        rel = p.relative_to(args.images)
        if im is None:
            audit["missing_images"].append(str(rel))
            continue
        key = rel.as_posix()
        hashes[hashlib.sha256(p.read_bytes()).hexdigest()].append(key)
        gray = cv2.resize(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),(17,16),interpolation=cv2.INTER_AREA)
        bits = np.packbits(gray[:,1:]>gray[:,:-1])
        dhashes[key] = int.from_bytes(bits,"big")
        h,w = im.shape[:2]
        sidecar = rel.with_suffix(".txt")
        gt = None
        if key in args.exclude_gt:
            audit["excluded_ground_truth"].append(key)
        elif candidates[sidecar] > 1:
            audit["ambiguous_sidecars"].append(key)
        else:
            gt = labels(args.labels / sidecar,mapping,w,h,audit)
        paths.append((p,key,gt))
    expected = {p.relative_to(args.images).with_suffix(".txt").as_posix() for p in inputs}
    audit["orphan_sidecars"] = [p.relative_to(args.labels).as_posix() for p in sorted(args.labels.rglob("*.txt"))
                                if p.relative_to(args.labels).as_posix() not in expected]
    audit["exact_duplicate_groups"] = [v for v in hashes.values() if len(v)>1]
    keys = list(dhashes)
    # 256-bit gradient hash. Candidate screen, with no assertion of semantic duplication.
    audit["near_duplicate_candidates_hamming_le_12"] = [[a,b] for i,a in enumerate(keys) for b in keys[i+1:]
        if bin(dhashes[a]^dhashes[b]).count("1")<=12]
    save_json(args.output/"audit.json",audit)
    save_json(args.output/"dataset_manifest.json",dict(content_hashes=hashes,
                                                       gradient_hashes={k:f"{v:064x}" for k,v in dhashes.items()},
                                                       source_to_checkpoint=source_map))
    conditions = [] if args.robustness_only else ["clean"]
    if args.robustness or args.robustness_only:
        conditions += ["rotate90","skew","low_resolution","blur","noise","shadow"]
    totals = {}
    kwargs = dict(device=device,imgsz=args.imgsz,conf=args.ap_floor,
                  max_det=args.max_det,verbose=False,rect=False)
    if hasattr(model.model.model[-1],"max_det"):
        model.model.model[-1].max_det = args.max_det
    warm = np.full((args.imgsz,args.imgsz,3),255,dtype=np.uint8)
    model.predict(warm,**kwargs)
    for _ in range(2):
        model.predict(warm,**kwargs)
    valid = [row for row in paths if row[2] is not None]
    # Keep the same sample and noise seeds for each perturbation.
    if args.robustness_limit:
        valid = sorted(valid,key=lambda row:hashlib.sha256(row[1].encode()).digest())[:args.robustness_limit]
    save_json(args.output/"robustness_manifest.json",[row[1] for row in valid] if len(conditions)>1 else [])
    if device!="cpu":
        torch.cuda.reset_peak_memory_stats()
    for condition in conditions:
        out = args.output if condition=="clean" else args.output/"robustness"/condition
        (out/"predictions").mkdir(parents=True)
        (out/"failure_examples").mkdir()
        (out/"success_examples").mkdir()
        records = []
        rss = process.memory_info().rss
        selected = paths if condition=="clean" else valid
        for i,(p,key,gt) in enumerate(selected):
            im = cv2.imread(str(p))
            h,w = im.shape[:2]
            seed = 42+i
            im, transformed = transform(im,gt if gt is not None else np.empty((0,5)),
                                        condition,np.random.default_rng(seed))
            start = time.perf_counter()
            result = model.predict(im,**kwargs)[0]
            ms = (time.perf_counter()-start)*1000
            box = result.boxes.data.cpu().numpy().astype(float)
            pred = box[np.argsort(-box[:,4],kind="stable")]
            row = dict(file=key,path=str(p),width=im.shape[1],height=im.shape[0],
                       imgsz=args.imgsz,condition=condition,seed=seed,ms=ms,
                       gt=transformed if gt is not None else None,pred=pred)
            records.append(row)
            rss = max(rss,process.memory_info().rss)
            payload = dict(image=key,condition=condition,latency_ms=ms,speed=result.speed,
                           ground_truth=transformed.tolist() if gt is not None else None,
                           predictions=pred.tolist(),
                           prediction_fields=["x1","y1","x2","y2","confidence","class_id"])
            save_json(out/"predictions"/f"{i:05d}.json",payload)
            if (i+1)%25==0:
                print(condition,i+1,"/",len(selected),flush=True)
        metrics,cases = scores(records,names,mapped,args.conf,args.minimum,args.evidence,out)
        latency = [r["ms"] for r in records]
        metrics.update(dict(evidence=args.evidence,images=len(records),condition=condition,device=device,backend="torch",
                            threads=args.threads,imgsz=args.imgsz,confidence=args.conf,ap_floor=args.ap_floor,
                            max_det=args.max_det,latency_mean_ms=float(np.mean(latency)),
                            latency_p50_ms=float(np.median(latency)),latency_p95_ms=float(np.percentile(latency,95)),
                            initial_process_rss_bytes=initial_rss,sampled_peak_process_rss_bytes=rss,
                            gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated() if device!="cpu" else None,
                            model_size_bytes=meta["size_bytes"],model_sha256=meta["sha256"]))
        save_json(out/"metrics.json",metrics)
        for folder, chosen in (
            ("failure_examples",sorted([c for c in cases if c[0]],key=lambda c:-c[0])[:8]),
            ("success_examples",sorted([c for c in cases if c[1]],key=lambda c:(c[0],-c[1]))[:5])):
            for i,case in enumerate(chosen):
                overlay(case,names,out/folder/f"{i:02d}_{Path(case[2]['file']).stem}.jpg")
        totals[condition] = metrics
    save_json(args.output/"conditions.json",totals)


if __name__ == "__main__":
    main()

