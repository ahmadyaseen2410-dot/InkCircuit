"""InkCircuit stage 3.1: batch junction candidates from Stage 2 image/JSON pairs.
Run from project root. Uses the HCD HAWP implementation and a tensor-only checkpoint.
"""
import argparse
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys

# Separate interpreter so recognition and HAWP do not share model memory.
WORKER = r'''
import sys
import torch
from hawp.fsl.config import cfg
from hawp.fsl.model import build_model
from hawp.fsl.dataset.build import build_transform
from hawp.fsl.predict_circuit_batch_fixed import run_inference_junc_only
config, checkpoint, source, output, threshold, device = sys.argv[1:]
torch.set_num_threads(int(__import__('os').environ['OMP_NUM_THREADS']))
cfg.merge_from_file(config)
cfg.MODEL.DEVICE = device
cfg.MODEL.RESNETS.PRETRAIN = False
cfg.freeze()
state = torch.load(checkpoint, map_location='cpu', weights_only=True)
state = state.get('model', state)
if not isinstance(state, dict) or not state or not all(isinstance(v, torch.Tensor) for v in state.values()):
    raise ValueError('Expected a tensor-only HAWP checkpoint')
model = build_model(cfg)
model.load_state_dict(state, strict=True)
del state
model = model.to(device).eval()
run_inference_junc_only(model, build_transform(cfg), source, torch.device(device), output, float(threshold))
'''


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--images', nargs='+', type=Path)
    p.add_argument('--ocr-dir', type=Path, default=Path('outputs/ocr/results'))
    p.add_argument('--repo', type=Path, default=Path.home()/'Desktop/HCD_reference')
    p.add_argument('--weights', type=Path, help='Tensor-only HAWP checkpoint')
    p.add_argument('--hawp-python', default=sys.executable)
    p.add_argument('--output', type=Path, default=Path('outputs/stage3'))
    p.add_argument('--device', choices=['cpu','cuda'], default='cpu')
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--threshold', type=float, default=0.25)
    p.add_argument('--check', action='store_true')
    a = p.parse_args()
    if not 0 <= a.threshold <= 1 or a.threads < 1:
        p.error('Threshold must be in [0,1] and threads must be positive')
    repo = a.repo.resolve()
    weights = (a.weights or repo/'weights/hawp/last_epoch_035.pth').resolve()
    config = repo/'configs/config.yaml'
    module = repo/'third_party/HAWP/hawp/fsl/predict_circuit_batch_fixed.py'
    required = [config, module, weights]
    for path in required:
        print(('OK' if path.is_file() else 'MISSING'), path, flush=True)
    if not all(path.is_file() for path in required):
        return 1
    env = os.environ.copy()
    env['PYTHONPATH'] = str(repo/'third_party/HAWP') + os.pathsep + env.get('PYTHONPATH','')
    env['MPLBACKEND'] = 'Agg'
    env['OMP_NUM_THREADS'] = str(a.threads)
    if a.device == 'cpu':
        env['CUDA_VISIBLE_DEVICES'] = ''
    if a.check:
        import cv2
        print('OpenCV:', cv2.__version__, flush=True)
        return subprocess.call([a.hawp_python,'-c',
            'import torch; from hawp.fsl.model import build_model; from hawp.fsl.predict_circuit_batch_fixed import run_inference_junc_only; print("HAWP imports OK; torch",torch.__version__)'], cwd=repo, env=env)
    if not a.images:
        p.error('Provide --images with one or more image paths')
    import cv2
    from math import isfinite
    prepared = []
    stems = set()
    for img_path in a.images:
        img_path = img_path.resolve()
        name = img_path.stem
        if name in stems:
            raise ValueError(f'Duplicate image stem: {name}')
        stems.add(name)
        meta = a.ocr_dir/f'{name}.json'
        data = json.loads(meta.read_text())
        if Path(data['image']).name != img_path.name:
            raise ValueError(f'{meta}: image name mismatch')
        image = cv2.imread(str(img_path))
        if image is None:
            raise ValueError(f'Cannot read {img_path}')
        h,w = image.shape[:2]
        if data['image_size'] != [w,h]:
            raise ValueError(f'{meta}: image size mismatch')
        for group in ('components','texts','structural'):
            for obj in data[group]:
                if obj['type'] == 'junction':
                    continue
                x1,y1,x2,y2 = map(float,obj['bbox'])
                if not all(map(isfinite,(x1,y1,x2,y2))) or not (x1<x2 and y1<y2):
                    raise ValueError(f'{meta}: invalid bounding box')
                x1,x2 = max(0,int(x1)),min(w-1,int(x2))
                y1,y2 = max(0,int(y1)),min(h-1,int(y2))
                if x1<=x2 and y1<=y2:
                    cv2.rectangle(image,(x1,y1),(x2,y2),(128,123,130),-1)
        prepared.append((name,img_path,meta,image,w,h))
    run = (a.output/datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')).resolve()
    masked = run/'masked'
    masked.mkdir(parents=True,exist_ok=False)
    for name,_,_,image,_,_ in prepared:
        if not cv2.imwrite(str(masked/f'{name}.png'),image):
            raise OSError(f'Failed to save {name}')
    print('Run folder:',run,flush=True)
    print('Processing',len(prepared),'images in one HAWP session',flush=True)
    pred = run/'hawp'
    subprocess.run([a.hawp_python,'-u','-c',WORKER,str(config),str(weights),str(masked),str(pred),str(a.threshold),a.device],cwd=repo,env=env,check=True)
    manifest=[]
    for name,img_path,meta,_,w,h in prepared:
        f=pred/'json'/f'{name}.json'
        obj=json.loads(f.read_text())
        points,scores=obj['junctions_pred'],obj['junctions_score']
        if len(points)!=len(scores) or any(len(pt)!=2 or not all(map(isfinite,pt)) for pt in points) or any(not isfinite(s) or not 0<=s<=1 for s in scores):
            raise ValueError(f'Malformed HAWP result: {f}')
        manifest.append({'image':str(img_path),'ocr':str(meta.resolve()),'size':[w,h],'prediction':str(f),'raw_candidates':len(points),'threshold':a.threshold})
        print(f'{name}: {len(points)} raw junction candidates')
    (run/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print('Saved batch results:',run)
    return 0

if __name__=='__main__':
    sys.exit(main())
