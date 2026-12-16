"""Run the released PNS+ checkpoint on SUN-SEG Easy-Unseen and Hard-Unseen with the repo's own
test code (repos/VPS/scripts/my_test.py: AutoTest, Test_Dataset, 256x448 input, 5-frame clips)
and copy the maps to preds/own/PNSPlus/<split>/<case>/*.png.
Usage (WSL, env 'pns'):  python /mnt/c/Users/amuek/Projects/vps-repro/scripts/run_pnsplus.py"""
import os, sys, shutil, glob
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VPS = os.path.join(ROOT, 'repos', 'VPS')
CKPT = os.path.join(ROOT, 'weights', 'PNSPlus', 'PNSPlus.pth')
if not os.path.isfile(CKPT):
    sys.exit(f'Checkpoint not found: {CKPT}  (download PNSPlus.pth from the VPS README)')
os.chdir(VPS); sys.path[:0] = [VPS, os.path.join(VPS, 'scripts'), os.path.join(VPS, 'lib', 'module', 'PNS')]  # last = built self_cuda_backend .so
sys.argv = [sys.argv[0], '--video_testset_root', os.path.join(ROOT, 'data_ext', 'PolypGen_vps_pns')]
# PNSNet() normally downloads ImageNet Res2Net weights from an external bucket before the
# checkpoint overwrites them. Skip that download: every weight is then loaded from PNSPlus.pth
# (load_state_dict is strict, so a missing weight would raise an error).
import lib.module.PNSPlusNetwork as _net
_orig = _net.res2net50_v1b_26w_4s
_net.res2net50_v1b_26w_4s = lambda pretrained=False, **kw: _orig(pretrained=False, **kw)
import my_test                                   # official test code, unchanged
splits = ['Positive', 'Negative']
at = my_test.AutoTest(splits, my_test.config.video_testset_root, CKPT)
at.test()
for s in splits:
    src = os.path.join(VPS, at.tag_dir, s)
    dst = os.path.join(ROOT, 'preds_ext', 'PolypGen', 'PNSPlus', s)
    os.makedirs(dst, exist_ok=True)
    for case in os.listdir(src):
        shutil.copytree(os.path.join(src, case), os.path.join(dst, case), dirs_exist_ok=True)
    print(s, 'maps copied:', len(glob.glob(os.path.join(dst, '*', '*.png'))))
print('Next (Windows): python scripts\\eval_resumable.py --pred_set own --models PNSPlus --workers 16')
