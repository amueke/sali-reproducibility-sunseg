# Paper A: cross-model, cross-dataset failure analysis

Scripts for "Where and why video polyp segmentation fails: a cross-model, cross-dataset failure
analysis" (submitted to *Computers in Biology and Medicine*). Run every script from the repository
root, or set `REPO_ROOT`. Shell scripts are SLURM jobs written for one A100 GPU.

No images, annotations, predictions, weights or clinical metadata are distributed here. SUN-SEG and
PICCOLO are available from their providers on request; PolypGen is openly available for academic use.

## 1. SUN-SEG Hard-Unseen (per-frame scoring of SALI seeds, PNS+ and the benchmark models)

| Script | Purpose |
|---|---|
| `scripts/paperA_perframe.py` | Per-frame Dice, recall, precision and area for every prediction set; writes `results/paperA/perframe_hard.csv.gz` and `results/paperA/case_meta.csv` |
| `scripts/fp_check.py` | Small, flat Hard-Unseen cases: reference vs hard-negative SALI (over-segmentation and false positives) |

## 2. PolypGen (external test, polyp-free frames, hard negatives)

| Script | Purpose |
|---|---|
| `scripts/polypgen_to_vps.py` | Convert PolypGen sequences to the SUN-SEG layout |
| `scripts/sali_infer_ext.py` | SALI inference on an external dataset (raw probability maps) |
| `scripts/pg_sali.sh`, `scripts/pg_sali_raw.sh`, `scripts/pg_hn_raw.sh` | SALI (reference and hard-negative) on PolypGen |
| `scripts/run_pnsplus_ext.py`, `scripts/pg_pnsplus.sh` | PNS+ on PolypGen |
| `scripts/paperA_polypgen.py` | Per-frame scoring; writes `results/paperA/perframe_polypgen.csv.gz` |

## 3. PICCOLO (lesion type, Section 4.8)

PICCOLO release 0.1 (76 lesions, 3,433 frames), obtained from the Basque Biobank. All three splits are
used as test data. Clinical metadata (Paris class, size, histology) is converted by hand from the
release's spreadsheet to `data_ext/PICCOLO/piccolo_metadata.csv`
(columns: `lesion, video, n_polyps, polyp_id, size_mm, paris, nice, prelim_dx, dx, histology, set, paris_code, seq`).

| Order | Script | Purpose |
|---|---|---|
| 1 | `scripts/piccolo_to_vps.py --jpg` | Convert to `data_ext/PICCOLO_vps/<Split>/{Frame,GT,Void}/<seq>/`, write `index.csv` |
| 2 | `sbatch scripts/piccolo_sali.sh ref <seed> "Test Validation Train"` | SALI, seeds 2021–2023, best and final checkpoints (`hn` for the hard-negative model) |
| 3 | `sbatch scripts/piccolo_pnsplus.sh` (runs `piccolo_pns_prep.py`, then `run_pnsplus_piccolo.py`) | PNS+ on PICCOLO |
| 4 | `scripts/paperA_piccolo.py` | Per-frame scoring with and without the void border; writes `results/paperA/perframe_piccolo.csv.gz` |
| 5 | `scripts/paperA_piccolo_groups.py` | Failure rates by lesion group, lesion-level permutation tests; writes `results/paperA/piccolo_by_lesion.csv` |
| 6 | `scripts/paperA_piccolo_frameinfo.py` | Frame gaps and image size; writes `results/paperA/piccolo_frame_info.csv` |
| 7 | `scripts/paperA_confound.py` | Odds ratios of failure by lesion group adjusted for apparent size (GEE clustered by lesion), PICCOLO and SUN-SEG |

`paperA_confound.py` needs `statsmodels`. Odds ratios and their confidence intervals are deterministic;
bootstrap intervals for raw failure rates vary in the first decimal with the random seed.

Definitions used throughout: failure = frame Dice < 0.5; frames with an empty mask are excluded from
Dice and failure rates; small flat = Paris 0-IIa, 0-IIa/c or 0-IIb and ≤ 7 mm; large flat = the same
classes > 7 mm; protruded = Is, Ip, Isp/Ips.
