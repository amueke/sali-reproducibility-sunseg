# Reproducibility of SALI on SUN-SEG

Code, training settings and per-seed results for:

> Mueke, A., Yildiz, O., Subasi, A. (2026). *Reproducibility and evaluation protocol sensitivity in video polyp segmentation: A multi-seed audit of SALI on SUN-SEG.* CSCI 2026, Research Track on Pattern Recognition and Computer Vision (RTPC). In press.

and the follow-up failure analysis:

> Mueke, A., Yildiz, O., Subasi, A. *Where and why video polyp segmentation fails: a cross-model, cross-dataset failure analysis.* Submitted.

This repository contains **no images, annotations, prediction maps or trained weights**. The SUN Colonoscopy Video Database and SUN-SEG annotations must be requested from their providers (see *Data* below). SALI's own code and released weights are at https://github.com/Scatteredrain/SALI.

## What is here

| Folder | Contents |
| --- | --- |
| `configs/` | SLURM training and test scripts for every run: the published recipe, the recipe without weight decay, and the controlled changes (448×448 input, edge head, hard negatives), each with seeds 2021, 2022 and 2023 |
| `patches/` | The changes we made to SALI's public code, as diffs against commit `1e64786` (23 Dec 2024) |
| `scripts/` | Inference (`sali_infer.py`, `run_pnsplus.py`), scoring with the official toolbox (`eval_resumable.py`, `run_eval.py`), comparison with the published table (`compare.py`), per-frame failure analysis and figure scripts |
| `scripts/csci/` | `tables_and_stats.py` reproduces Tables 2–6 of the CSCI paper, including the paired t-tests; `make_figs.py` redraws Figs. 2, 3, 5, 6 and 7; `fig1_overview.tex` is Fig. 1. Fig. 4 shows SUN frames, so only its script (`scripts/qual_figure.py`) is here |
| `results/` | `per_seed_scores.csv`: toolbox scores for every configuration, seed and checkpoint on both Unseen splits; `published.csv`: SALI's published values; `comparison.csv`: released weights against published values; `toolbox_scores/`: released and re-run PNS+ and SALI maps and the 13 benchmark models; `validation_curves_hard_seen.csv`: Hard-Seen Dice per epoch |
| `env/` | Environment setup (PyTorch 1.13.1, CUDA 11.7) |

## Differences between SALI's paper and its released code

We trained with the recipe stated in the paper. The released code differs in three settings. These are differences, not errors, and we report them so that others can reproduce either version.

| Setting | SALI paper | Released code | This study |
| --- | --- | --- | --- |
| Weight decay | 10⁻⁴ | Not set | 10⁻⁴ (as in the paper) |
| Random seed | Not stated | Parsed but not applied | 2021, 2022, 2023, applied to Python, NumPy and PyTorch |
| Epochs and schedule | 30 epochs, constant learning rate | 200 epochs, decay at epoch 50 | 30 epochs (the decay is never reached) |

DataLoader worker seeds are not fixed, so runs are seeded but not bit-identical.

### What the patches change

`patches/SALI_changes.diff` (published recipe) changes only `train_video.py`:

- applies `--seed` to Python, NumPy and PyTorch, with cuDNN in deterministic mode;
- sets Adam `weight_decay=1e-4`, as stated in the paper;
- saves a checkpoint after every epoch, so that both the best-on-validation and the final checkpoint can be scored;
- runs on one GPU (`device_ids=[0]` instead of `[0, 1]`);
- rebuilds the training loader every 5 epochs with the `dataset_root` argument, matching the loader's signature.

The 30-epoch schedule is set on the command line (`--epoch 31`, see `configs/`). `patches/SALI_hn_changes.diff` makes the same changes and adds the hard-negative loss used in the follow-up paper: binary cross-entropy on the background pixels with the highest loss, three times as many as the polyp pixels in each frame, weight 1.0. The other diff entry (`lib/ops_align/version.py`) is written automatically when the CUDA ops are built.

## Reproducing the results

1. **Get the data.** Request the SUN Colonoscopy Video Database (Misawa et al., 2021) and the SUN-SEG annotations (Ji et al., 2022) from their providers, and arrange them as SUN-SEG expects.
2. **Get SALI.** Download https://github.com/Scatteredrain/SALI at commit `1e64786` into one folder per configuration under `repos/`, and apply the matching patch with `patch -p1 < patches/<name>.diff` from inside that folder:

   | Folder | Patch | Configuration |
   | --- | --- | --- |
   | `repos/SALI` | `SALI_changes.diff` | Published recipe; also used for 448×448 input (`--trainsize 448`) |
   | `repos/SALI_nowd` | `SALI_nowd_changes.diff` | Published recipe without weight decay, as in the released code |
   | `repos/SALI_edge` | `SALI_edge_changes.diff` | Edge head |
   | `repos/SALI_hn` | `SALI_hn_changes.diff` | Hard-negative loss |
   | `repos/SALI_gate` | `SALI_gate_changes.diff` | Confidence-gated memory (inference only) |
3. **Set up the environment** with `env/install_env.sh`, then build SALI's CUDA ops as described in its README.
4. **Set paths.** The scripts use three environment variables in place of our cluster paths: `REPO_ROOT` (this repository with SALI's code under `repos/`), `ENV_ROOT` (the folder holding the Python environments) and `WORK_ROOT` (a working folder for logs). The `#SBATCH` lines are for our SLURM cluster; adjust partition and resources to yours.
5. **Train** with the scripts in `configs/` (one A100, about 20 hours per run). The best checkpoint is chosen by Hard-Seen Dice; the final checkpoint is epoch 30.
6. **Score** with the official SUN-SEG toolbox (commit `4b2d87e`) via `scripts/eval_resumable.py`, and compare with the published table with `scripts/compare.py`.

## Reproducing the paper's tables and figures

The tables and figures of the CSCI paper are computed from `results/` alone, without the data or a GPU:

```bash
pip install numpy pandas scipy matplotlib
python scripts/csci/tables_and_stats.py   # prints Tables 2-6
python scripts/csci/make_figs.py          # writes figures/fig2...fig7 (PDF and PNG)
```

Scores in `per_seed_scores.csv` are stored to three decimals, so a recomputed p-value can differ from the paper in the third decimal (Easy-Unseen sensitivity, Table 5: 0.034 here, 0.035 in the paper).

Configuration names in `per_seed_scores.csv`: `published_recipe` (Tables 2–6), `no_weight_decay` (Table 3, Fig. 3); `448_input`, `edge_head` and `hard_negatives` are used in the follow-up paper.

`configs/exploratory/` holds the earlier unseeded run mentioned in Section 4.2 of the CSCI paper (11 epochs, batch size 8, no seed). It is kept for completeness and is not part of the reported tables.

The scripts `paperA_perframe.py`, `paperA_polypgen.py`, `polypgen_to_vps.py`, `make_figs.py` and `pg_*.sh` belong to the follow-up failure analysis. Their per-frame inputs are computed from SUN and PolypGen predictions and are not distributed.

## Evaluation conventions

The official toolbox drops the first and last frame of each clip (8,566 of 8,640 Hard-Unseen frames are scored). It reports both mean and maximum variants of Eφ and Dice; SALI's published Dice is the maximum variant. Maximum sensitivity is 100% for every model and is not informative.

## Data

- SUN Colonoscopy Video Database: Misawa et al., *Gastrointestinal Endoscopy* 93, 960–967.e3 (2021); Itoh et al., *IJCARS* 17, 2051–2063 (2022). Available from its providers on approval of an access request.
- SUN-SEG: Ji et al., *Machine Intelligence Research* 19, 531–549 (2022).
- PolypGen (follow-up paper only): Ali et al., *Scientific Data* 10, 75 (2023); doi:10.7303/syn26376615.

## Citation

See `CITATION.cff`.

## Licence

Our scripts are released under the MIT licence (see `LICENSE`). SALI's code, the SUN-SEG toolbox and the datasets keep their own licences and terms of use.
