#!/bin/bash
#SBATCH --job-name=sali-env
#SBATCH --partition=dgx
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --output=env-%j.out
set -e
cd $WORK_ROOT
export PIP_CACHE_DIR=$WORK_ROOT/pipcache
rm -rf envs/sali
/usr/bin/python3 -m venv --without-pip envs/sali
source envs/sali/bin/activate
curl -sSL https://bootstrap.pypa.io/get-pip.py -o get-pip.py
python get-pip.py "pip<24"
rm -f get-pip.py
python -m pip install torch==1.13.1+cu117 torchvision==0.14.1+cu117 --extra-index-url https://download.pytorch.org/whl/cu117
python -m pip install "numpy<2" "setuptools<70"
python -m pip install --no-deps timm==0.5.4
python -m pip install "opencv-python==4.10.0.84"
grep -v -E "timm|opencv" vps-repro/repos/SALI/requirements.txt > reqs_no_timm.txt
python -m pip install -r reqs_no_timm.txt
python -c "import torch, timm; print(torch.__version__, torch.version.cuda, timm.__version__)"
echo "env ready"
