"""Run the released PNS+ checkpoint on PICCOLO (all splits) with PNS+'s own test code, as for
PolypGen (run_pnsplus_ext.py), then save the maps as preds_ext/PICCOLO/PNSPlus/<Split>/<seq>/<idx>.png
so that paperA_piccolo.py scores them with the same rules as SALI."""
import os, sys, shutil, glob, re
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VPS = os.path.join(ROOT, 'repos', 'VPS')
CKPT = os.path.join(ROOT, 'weights', 'PNSPlus', 'PNSPlus.pth')
DATA = os.path.join(ROOT, 'data_ext', 'PICCOLO_vps_pns')
if not os.path.isfile(CKPT):
    sys.exit(f'Checkpoint not found: {CKPT}')
splits = [s for s in ('Test', 'Validation', 'Train') if os.path.isdir(os.path.join(DATA, s))]
os.chdir(VPS); sys.path[:0] = [VPS, os.path.join(VPS, 'scripts'), os.path.join(VPS, 'lib', 'module', 'PNS')]
sys.argv = [sys.argv[0], '--video_testset_root', DATA]
import lib.module.PNSPlusNetwork as _net          # skip the ImageNet download; PNSPlus.pth sets every weight
_orig = _net.res2net50_v1b_26w_4s
_net.res2net50_v1b_26w_4s = lambda pretrained=False, **kw: _orig(pretrained=False, **kw)
import my_test                                     # official test code, unchanged
at = my_test.AutoTest(splits, my_test.config.video_testset_root, CKPT)
at.test()
pat = re.compile(r'_image(\d+)\.png$')
for s in splits:
    src = os.path.join(VPS, at.tag_dir, s)
    dst = os.path.join(ROOT, 'preds_ext', 'PICCOLO', 'PNSPlus', s)
    n = 0
    for seq in os.listdir(src):
        os.makedirs(os.path.join(dst, seq), exist_ok=True)
        for f in os.listdir(os.path.join(src, seq)):
            m = pat.search(f)
            if m:
                shutil.copyfile(os.path.join(src, seq, f), os.path.join(dst, seq, m.group(1) + '.png')); n += 1
    print(s, 'maps saved:', n)
