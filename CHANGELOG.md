# Changelog

## v1.1 (2026-12)
Scripts for Paper A ("Where and why video polyp segmentation fails: a cross-model, cross-dataset
failure analysis"). See `docs/PAPER_A.md`.
- SUN-SEG per-frame scoring and false-positive checks for all prediction sets.
- PolypGen conversion, SALI and PNS+ inference, and scoring.
- PICCOLO conversion, SALI and PNS+ inference, scoring, lesion-group analysis and the
  size-adjusted odds-ratio model (`paperA_confound.py`).
- Cluster-specific paths replaced by `REPO_ROOT` (default: repository root).
- `protocol/`: dated lock-box declarations for the follow-up study.

## v1.0-csci2026
Code, training settings and per-seed scores for "Reproducibility and evaluation protocol sensitivity
in video polyp segmentation: A multi-seed audit of SALI on SUN-SEG" (CSCI-RTPC 2026).
