# PulseVessel

PulseVessel maps retinal vessels in handheld fundus video. Each frame is segmented with Monte Carlo dropout, an annealed particle filter aligns the frames to a reference frame by matching vessel centrelines, and the aligned vessel probabilities are fused with weights from frame quality and predictive variance. The registered frames also support an exploratory analysis of vessel-width oscillation near the optic disc for spontaneous venous pulsation (SVP).

This repository holds the code, the fine-tuned weights and the per-video result files of the manuscript "Sequential Monte Carlo Registration For Calibrated Retinal Vessel Mapping In Handheld Fundus Videos" (V. Vanitha, submitted to Medical Image Analysis). All experiments use the public RVD dataset of handheld fundus videos.

## Installation

```bash
git clone https://github.com/vanithamagesh/PulseVessel.git
cd PulseVessel
pip install -r requirements.txt
```

The experiments used Python 3.13, PyTorch 2.15 and OpenCV 5.1.

## Contents

| Part of the method | Code |
|---|---|
| PulseVessel-Net and per-frame segmentation with Monte Carlo dropout | `dcgnet/model.py`, `dcgnet/uq.py`, `dcgvideo/predictors.py` |
| Fine-tuning and keyframe evaluation on RVD | `scripts/rvd_keyframes.py`, `dcgvideo/rvd.py` |
| Simulator of handheld fundus video (camera motion, optics, pulsation) | `dcgvideo/sim/` |
| Annealed particle-filter registration (chamfer likelihood, annealing layers, bounded refinement, rescue search, gate) | `dcgvideo/smc/filter.py`, `likelihood.py`, `refine.py`, `pipeline.py` |
| Fusion of the registered frames and frame quality | `dcgvideo/smc/fusion.py`, `dcgvideo/quality.py` |
| Baselines: ECC stabilisation, vessel ICP, SIFT with RANSAC | `dcgvideo/stabilize.py`, `scripts/media_video.py` |
| Vessel width near the optic disc and the pulsation scores | `dcgvideo/svp/`, `scripts/rvd_svp_profiles.py`, `scripts/rvd_svp_learn.py` |
| Real-video experiments, label transfer, fusion variants, temperature scaling | `scripts/media_video.py`, `scripts/media_analysis.py` |
| Registration error on real keyframes with simulated motion | `scripts/media_semisynth.py` |
| Training videos registered again with the refinement safeguard | `scripts/media_a3_safeguard.py` |
| Numbers quoted in the manuscript | `scripts/media_report.py`, `scripts/media_manuscript_stats.py` |
| Figures | `scripts/paper_figures.py`, `scripts/media_figures.py`, `scripts/media_case_figure.py`, `scripts/media_journal_figures.py` |
| Training of the segmentation network on DRIVE and CHASE_DB1, used to initialise PulseVessel-Net | `dcgnet/`, `scripts/train_eval.py`, `scripts/evaluate.py` |
| Ablation of the registration components: 13 configurations on 200 simulated clips in each of two motion regimes | `scripts/colab/registration_ablation.py` |
| Label-offset check on the training keyframes and fine-tuning of the native-resolution decoder on realigned annotations | `scripts/colab/decoder_finetune.py` |
| Weight of the average of the two decoders (PulseVessel-Net-NRA), chosen on the validation keyframes | `scripts/colab/decoder_average.py` |
| Test-set evaluation of PulseVessel-Net, PulseVessel-Net-NR and PulseVessel-Net-NRA at equal false-positive counts | `scripts/colab/decoder_test.py` |
| Multiframe reconstruction of the keyframe (PulseVessel-Net-NRA-MF) | `scripts/colab/keyframe_reconstruction.py` |
| FR-UNet retrained on the RVD split | `scripts/colab/frunet_baseline.py` |
| Keyframe overlap measures (mIoU, mAcc, mFscore) | `scripts/colab/keyframe_overlap.py` |
| Tests | `tests/` |

PulseVessel-Net is the network in `dcgnet/model.py` with spatial dropout (`p_drop=0.1`) kept active at test time, fine-tuned on the RVD training keyframes.

## Weights and results

- `checkpoints/pulsevessel_rvd_finetune_512.pt`: PulseVessel-Net fine-tuned on RVD at 512 pixels, with its validation threshold of 0.36.
- `checkpoints/V8_best8.pt`: the native-resolution detail decoder (PulseVessel-Net-NR) used by every thin-vessel script, SHA-256 491efa33601e9450994624a449af5adcb7afb8bb487db133017dbe4789d55606. Set `V8_PATH` at the top of each script in `scripts/colab/` to this file.
- `results/rvd/medIA/`: per-video results of every journal experiment (`raw/` for the real-video runs, `B4_raw/` for the semi-synthetic test, `A1` to `B5` summaries) and `manuscript_stats.json`. `RESULTS_medIA.md` in the same folder records the settings and run times of each experiment.
- `results/rvd/analysis_final/` and `results/rvd/figures_final/`: pixel-level bins and maps of the final runs with per-video dropout seeding, from which the real-image figures are drawn.
- `results/synthetic/`: simulated benchmark. `results/ablation/` holds an earlier pilot on 10 clips.
- `results/ablation_v2/`: the ablation reported in the manuscript, with 13 configurations on 200 clips in each of the standard and strong regimes (`results.jsonl` for every run, `ablation_v2_summary.md` and `.json` for the tables and the paired annealing tests).
- `results/thin_vessel/`: thin-vessel experiments on the RVD keyframes. `finetune/` holds the label offsets of the 970 training keyframes and the fine-tuning history, `average/` the validation choice of the decoder weight, `test/` the single test-set evaluation at the strict, middle and lenient points, `reconstruction/` the validation choice and test results of the multiframe reconstruction, and `overlap/` the keyframe overlap measures.
- `results/frunet/`: FR-UNet retrained on the RVD split, with its training log, the cutoffs chosen on the validation keyframes, the test results at the published cutoff, at the four matched false-positive counts and with dual-threshold iteration, the paired differences against PulseVessel-Net-NRA (`test_pairs_vs_nra.csv`), the pixel counts, and probability maps of six validation keyframes. Each folder has a `run.json` with the settings, and `counts_test.npz` files hold the per-keyframe pixel counts at every cutoff.
- `medIA_results_v1.0.zip` and `pulsevessel_cases_v1.0.zip`: the archived journal result files and the label-transfer case material.

## Data

RVD is available from Zenodo (record 8287928) under the CC BY-NC-ND 4.0 licence. `scripts/rvd_prepare.py` downloads and unpacks it into `data/rvd`:

```bash
python scripts/rvd_prepare.py --root data/rvd --videos eval
```

## Reproducing the journal results

On a CPU, three dropout passes take about 3 minutes per video and the particle filter about 6 seconds. The scripts accept `--shard k/n` to split the videos over several processes.

```bash
W=checkpoints/pulsevessel_rvd_finetune_512.pt
python scripts/media_video.py --root data/rvd --weights $W --split testing      # 118 test videos
python scripts/media_video.py --root data/rvd --weights $W --split validation   # 32 validation videos
python scripts/media_semisynth.py --root data/rvd --weights $W --regime standard
python scripts/media_semisynth.py --root data/rvd --weights $W --regime strong
python scripts/media_a3_safeguard.py
for item in a2 a4 a5 a6 b1 b2 b3 b4; do python scripts/media_analysis.py $item; done
python scripts/media_report.py
python scripts/media_manuscript_stats.py
python scripts/media_journal_figures.py --out results/rvd/journal_figures
```

The thin-vessel experiments and the ablation run on a Colab GPU. Each script in `scripts/colab/` is one Colab cell, with the same notebook in `notebooks/colab/`. Set the paths at the top of the cell and run them in this order: `decoder_finetune`, `decoder_average`, `decoder_test` and `keyframe_reconstruction`. `frunet_baseline` and `keyframe_overlap` can run at any time. Every choice is made on the validation keyframes, and the test keyframes are scored once.

```bash
python scripts/colab/registration_ablation.py --out runs_ablation_v2 --device cuda
python scripts/colab/registration_ablation.py --out runs_ablation_v2 --analyse-only
```

`scripts/media_journal_figures.py` draws the real-video figures of the manuscript at 600 dpi from the stored result files and prints the numbers that the text quotes. The simulated benchmark and the ablation are run with `bash scripts/run_synthetic.sh`, and `notebooks/PulseVessel_RVD_Colab.ipynb` trains PulseVessel-Net on a Colab GPU. Further notes on the video package are in [docs/VIDEO.md](docs/VIDEO.md).

## Citation

Citation details will be added when the manuscript is published.

## Licence

The code is released under the MIT Licence. The FR-UNet model definition in `scripts/colab/frunet_baseline.py` is taken from its authors' repository under the MIT Licence, reproduced in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). RVD, DRIVE and CHASE_DB1 are subject to the terms of their providers.
