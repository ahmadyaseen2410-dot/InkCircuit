"""InkCircuit crop experiment: conservative ink-region cropping, optional YOLO A/B inference."""
import cv2 as cv, numpy as np
from pathlib import Path

def crop_circuit(image, padding=.04):
    h,w=image.shape[:2]; s=min(1.,1100/max(h,w)); a=cv.resize(image,None,fx=s,fy=s,interpolation=cv.INTER_AREA) if s<1 else image
    H,W=a.shape[:2]; gray=cv.cvtColor(a,cv.COLOR_BGR2GRAY); k=max(15, int(min(H,W)*.045)|1)
    bg=cv.morphologyEx(gray,cv.MORPH_CLOSE,cv.getStructuringElement(cv.MORPH_ELLIPSE,(k,k)))
    contrast=cv.subtract(bg,gray)
    mask=(contrast>=26).astype('uint8')*255
    n,labels,stats,_=cv.connectedComponentsWithStats(mask,8)
    eligible=[]
    for i,(x,y,bw,bh,area) in enumerate(stats[1:],1):
        if area<max(8, H*W*0.000012):continue
        if (bw>.72*W and bh<.06*H) or (bh>.72*H and bw<.06*W):continue
        if (x<=1 or y<=1 or x+bw>=W-1 or y+bh>=H-1):continue
        if area/(bw*bh)>.65 and (bw>.15*W or bh>.15*H):continue
        eligible.append(i)
    cores=[i for i in eligible if stats[i,2]>=.25*W and stats[i,3]>=.20*H and stats[i,4]/(stats[i,2]*stats[i,3])<.4]
    if not cores: return image,(0,0,w,h),mask
    core=max(cores,key=lambda i:stats[i,4]); x,y,bw,bh,_=stats[core]; m=.18*max(bw,bh)
    keep=np.zeros(n,np.uint8)
    outside=0; inside=0
    for i in eligible:
        a,b,c,d,area=stats[i]
        if a+c>=x-m and a<=x+bw+m and b+d>=y-m and b<=y+bh+m:
            keep[i]=255; inside+=area
        else: outside+=area
    if outside>inside*.12:return image,(0,0,w,h),mask
    clean=keep[labels]
    ys,xs=np.where(clean>0)
    if len(xs)<50:return image,(0,0,w,h),clean
    x0,y0,x1,y1=xs.min(),ys.min(),xs.max(),ys.max()
    pad=max(12,padding*max(x1-x0,y1-y0))
    l=max(0,int(np.floor((x0-pad)/s)));t=max(0,int(np.floor((y0-pad)/s)));r=min(w,int(np.ceil((x1+pad+1)/s)));b=min(h,int(np.ceil((y1+pad+1)/s)))
    if (r-l)*(b-t)<.06*w*h or max(w,h)/max(r-l,b-t)<1.05: return image,(0,0,w,h),clean
    return image[t:b,l:r],(l,t,r,b),clean


def main():
    import argparse, json, time
    from collections import Counter
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('inputs'))
    parser.add_argument('--weights', type=Path, help='Optional local YOLO checkpoint')
    parser.add_argument('--output', type=Path, default=Path('outputs/optimization/crop_v1'))
    parser.add_argument('--imgsz', type=int, default=640)
    args = parser.parse_args()
    if not args.source.exists(): parser.error(f'Source not found: {args.source}')
    files = [args.source] if args.source.is_file() else sorted(p for p in args.source.iterdir() if p.suffix.lower() in {'.jpg','.jpeg','.png','.webp','.bmp','.tif','.tiff'})
    if not files: parser.error('No images found')
    model = None
    if args.weights:
        if not args.weights.is_file(): parser.error(f'Weights not found: {args.weights}')
        from ultralytics import YOLO
        model = YOLO(str(args.weights))
        model.model.model[-1].max_det = 956
    args.output.mkdir(parents=True, exist_ok=True)
    records = []
    for f in files:
        image = cv.imread(str(f))
        if image is None:
            print(f'Skipping unreadable image: {f}'); continue
        folder = args.output / f.name.replace('.', '_')
        folder.mkdir(exist_ok=True)
        start = time.perf_counter()
        crop, (l,t,r,b), _ = crop_circuit(image)
        crop_ms = (time.perf_counter()-start)*1000
        h,w = image.shape[:2]; ch,cw = crop.shape[:2]
        vis = image.copy()
        cv.rectangle(vis,(l,t),(r-1,b-1),(30,180,0),max(2,int(max(h,w)/250)))
        cv.imwrite(str(folder/'crop_region.png'),vis)
        cv.imwrite(str(folder/'cropped.png'),crop)
        rec = dict(image=str(f), original_size=[w,h], cropped_size=[cw,ch], crop_xyxy=[l,t,r,b], area_removed_pct=round(100*(1-cw*ch/(w*h)),2), theoretical_scale_gain=round(max(w,h)/max(cw,ch),3), crop_ms=round(crop_ms,2))
        if model is not None:
            for name, pixels, (dx,dy) in [('original',image,(0,0)),('cropped',crop,(l,t))]:
                result = model.predict(pixels,imgsz=args.imgsz,conf=.25,device='cpu',max_det=956,verbose=False)[0]
                result.save(filename=str(folder/f'{name}_predictions.jpg'))
                detections=[]
                for box in result.boxes:
                    x1,y1,x2,y2 = box.xyxy[0].tolist()
                    detections.append(dict(label=model.names[int(box.cls.item())],confidence=round(box.conf.item(),4),xyxy_original=[round(x1+dx,2),round(y1+dy,2),round(x2+dx,2),round(y2+dy,2)]))
                rec[name]=dict(counts=dict(Counter(d['label'] for d in detections)),inference_ms=result.speed['inference'],detections=detections)
        records.append(rec)
        print(json.dumps({k:v if k not in ('original','cropped') else {a:b for a,b in v.items() if a!='detections'} for k,v in rec.items()}))
    (args.output/'results.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
    print('Results:',args.output/'results.json')

if __name__ == '__main__':
    main()

