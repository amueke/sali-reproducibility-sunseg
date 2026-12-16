"""
SALI inference on SUN-SEG (released checkpoint), resumable and memory-safe.

Same procedure as repos/SALI/test_video.py (same dataloader, same frame order, 352x352 input,
memory read every frame, memory write every 5th frame, bilinear upsample to GT size, min-max
normalisation, saved as uint8 PNG). Additions:
  * resume: cases whose maps are all present are skipped (the memory bank resets per case,
    so skipping whole cases does not change any output);
  * GPU cache emptied at the start of every case, peak memory logged per case;
  * --chunk N (default 256): the long-term memory matching is computed in blocks of N query
    positions. Top-k softmax is taken over the memory axis independently for every query
    position, so this is mathematically identical to the original, only lighter on GPU memory.
    Use --chunk 0 for the original un-chunked code.
Usage (WSL, env 'sali'):
  python /mnt/c/Users/amuek/Projects/vps-repro/scripts/sali_infer.py
"""
import os, sys, argparse, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SALI = os.path.join(ROOT, 'repos', 'SALI')
sys.path[:0] = [SALI, os.path.join(SALI, 'dataloaders')]
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'max_split_size_mb:128')

import numpy as np, torch, torch.nn.functional as F, imageio
from types import SimpleNamespace
from tqdm import tqdm

ap = argparse.ArgumentParser()
ap.add_argument('--splits', nargs='+', default=['TestEasyDataset/Unseen', 'TestHardDataset/Unseen'])
ap.add_argument('--ckpt', default=os.path.join(ROOT, 'weights', 'SALI', 'Net_epoch_8_best.pth'))
ap.add_argument('--chunk', type=int, default=256)
ap.add_argument('--mem_freq', type=int, default=5)
ap.add_argument('--testsize', type=int, default=352)
ap.add_argument('--raw', action='store_true')
ap.add_argument('--dataset_root', default=os.path.join(ROOT, 'data', 'SUN-SEG'))
ap.add_argument('--out_root', default=os.path.join(ROOT, 'preds', 'own', 'SALI'))
a = ap.parse_args()

from lib import VideoModel as Network
from lib import long_term
from dataloaders import test_dataloader

if a.chunk > 0:
    def match_memory_chunked(self, keyQ, valueQ, keyM_outer=None, valueM_outer=None):
        readout_mems = []
        if (keyM_outer is not None) and (valueM_outer is not None):
            keyM = [x.flatten(start_dim=-2) for x in keyM_outer] if len(keyM_outer[0].shape) == 4 else keyM_outer
            valueM = [x.flatten(start_dim=-2) for x in valueM_outer] if len(valueM_outer[0].shape) == 4 else valueM_outer
        else:
            keyM, valueM = self.mem_ks, self.mem_vs
        for i in range(self.num_values):
            key_query, value_query = keyQ[i], valueQ[i]
            key_mem, value_mem = keyM[i], valueM[i]
            qk = key_query.flatten(start_dim=-2)
            count = self.CountUsage and (None not in self.mem_ks)
            outs, usage = [], None
            for s in range(0, qk.shape[-1], a.chunk):
                aff = self._global_matching(key_mem, qk[..., s:s + a.chunk])
                if count:
                    aff, u = long_term.softmax_w_top(aff, top=self.top_k, return_usage=True)
                    usage = u if usage is None else usage + u
                else:
                    aff = long_term.softmax_w_top(aff, top=self.top_k, return_usage=False)
                outs.append(torch.bmm(value_mem, aff))
                del aff
            if count:
                self.update_usage(usage_new=usage, scale=i)
            b, c_k, h, w = value_query.shape
            readout_mems.append(torch.cat([torch.cat(outs, -1).view(b, -1, h, w), value_query], dim=1))
        return readout_mems
    long_term.MemoryBank.match_memory = match_memory_chunked

opt = SimpleNamespace(trainsize=a.testsize, testsize=a.testsize, pretrained_weights=None,
                      dataset_root=a.dataset_root, mem_freq=a.mem_freq)
model = Network(opt)
print('loading from:', a.ckpt)
model.load_state_dict(torch.load(a.ckpt, map_location='cuda:0'))
model.eval().cuda(0)
log = open(os.path.join(ROOT, 'notes', 'sali_infer_memory.log'), 'a')
log.write(f'\n=== {time.ctime()} chunk={a.chunk} ckpt={os.path.basename(a.ckpt)}\n')

for split in a.splits:
    opt.testsplit = split
    L = test_dataloader(opt)
    out_root = os.path.join(a.out_root, split)
    # resume: drop whole cases that are already complete
    keep = []
    for k in range(L.size):
        scene = L.image_list[k][0].split('/')[-2]
        name = L.image_list[k][0].split('/')[-1].replace('jpg', 'png')
        keep.append(scene)
    from collections import Counter
    need = Counter(keep)
    done_cases = {c for c, n in need.items()
                  if os.path.isdir(os.path.join(out_root, c)) and len(os.listdir(os.path.join(out_root, c))) >= n}
    idx = [k for k in range(L.size) if keep[k] not in done_cases]
    L.image_list = [L.image_list[k] for k in idx]; L.gt_list = [L.gt_list[k] for k in idx]
    L.case_idx = [L.case_idx[k] for k in idx]; L.size = len(idx); L.index = 0
    print(f'{split}: {len(done_cases)} cases already done, {L.size} frames to run')
    cur = None
    with torch.no_grad():
        for _ in tqdm(range(L.size)):
            images, gt, name, scene, case_idx = L.load_data()
            if scene != cur:
                if cur is not None:
                    log.write(f'{split} {cur} peak_GB={torch.cuda.max_memory_allocated()/1e9:.2f}\n'); log.flush()
                torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); cur = scene
            gt = np.asarray(gt, np.float32); gt /= (gt.max() + 1e-8)
            images = [x.cuda() for x in images]
            if case_idx == 0:
                model.mem_bank.clear_memory()
                res = model(images, [case_idx], mode='val', use_mem=False, add_mem=True)[-1]
            elif case_idx % a.mem_freq == 0:
                res = model(images, [case_idx], mode='val', use_mem=True, add_mem=True)[-1]
            else:
                res = model(images, [case_idx], mode='val', use_mem=True, add_mem=False)[-1]
            res = F.upsample(res, size=gt.shape, mode='bilinear', align_corners=False)
            res = res.sigmoid().data.cpu().numpy().squeeze()
            if not a.raw: res = (res - res.min()) / (res.max() - res.min() + 1e-8)
            os.makedirs(os.path.join(out_root, scene), exist_ok=True)
            imageio.imwrite(os.path.join(out_root, scene, name[0].replace('jpg', 'png')), np.uint8(res * 255))
    if cur is not None:
        log.write(f'{split} {cur} peak_GB={torch.cuda.max_memory_allocated()/1e9:.2f}\n'); log.flush()
    n = sum(len(os.listdir(os.path.join(out_root, c))) for c in os.listdir(out_root))
    print(f'{split}: {n} maps in {out_root}')
print('Next (Windows): python scripts\\eval_resumable.py --pred_set own --models SALI --workers 16')
