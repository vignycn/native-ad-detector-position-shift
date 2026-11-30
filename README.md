# native-ad-detector-position-shift

Code and saved model outputs for a study of why detectors of LLM-generated native ads fail when moved between the two public versions of the Webis Generated Native Ads dataset (2024 and 2025), and of whether their confidence can still be trusted when they do.

The study covers:

- bidirectional cross-version transfer (train on 2024, test on 2025, and the reverse) with five random seeds per model;
- calibration (ECE, Brier, Balanced Brier Score) and selective prediction (risk–coverage, AURC, coverage at 1% risk);
- a position intervention that cuts the ad sentence out of a response and re-inserts it at the start, middle or end;
- three remedies: position-randomised training, label smoothing, and recalibration on a few labelled target samples.

Code comments are written in Chinese.

## Contents

| Path | Purpose |
|---|---|
| `data.py` | Dataset loading, leave-one-group-out splits, ad relocation and position augmentation |
| `metrics.py` | ECE, Brier, Balanced Brier Score, temperature scaling, risk–coverage, AURC |
| `run.py` | Train one detector and evaluate it on in-distribution, cross-version and relocated test sets |
| `summarize.py` | Mean ± standard deviation over seeds for every model, training set and test set |
| `analyze.py` | Bootstrap confidence intervals and few-shot target recalibration from saved logits |
| `figures.py` | The three figures of the paper |
| `selftest.py` | Checks of the metrics against hand-computed values and an end-to-end run on synthetic data |
| `results/` | Outputs of the MiniLM and logistic-regression runs (Apple M3 Max) |
| `results-gpu/` | Outputs of the MPNet and ModernBERT runs (NVIDIA RTX 4080 SUPER) |
| `figures/` | Rendered figures (PDF and PNG) |

Each run writes a `.json` file with all metrics and a `.npz` file with the raw logits and labels of every test set, so every table and figure can be recomputed without training.

## Setup

Python 3.12 and the packages in `requirements.txt`:

```bash
pip install -r requirements.txt
```

## Data

The datasets are not redistributed here. Download them from Zenodo (both CC BY 4.0) and unpack them so that the `responses-*.jsonl` files sit directly in the two folders below:

| Folder | Dataset |
|---|---|
| `corpus/wgna24/` | Webis Generated Native Ads 2024 (v3), https://zenodo.org/records/15270283 |
| `corpus/wgna25/` | Webis Generated Native Ads 2025, https://zenodo.org/records/19736790 |

`corpus/wgna25/` must also contain `insertion_metadata.jsonl` and `insertion_prompts.csv`.

## Recomputing the tables and figures from the saved outputs

```bash
python summarize.py              # MiniLM and logistic regression
python summarize.py results-gpu  # MPNet and ModernBERT
python analyze.py                # bootstrap intervals and few-shot recalibration
python figures.py                # writes figures/Fig1–Fig3 (Fig1 needs the datasets)
```

## Re-running the experiments

One run trains a detector on one dataset version and evaluates it on its own test set, on the other version, and on the relocated variants of both:

```bash
# baseline with the position intervention
python run.py --data corpus/wgna24 --model sentence-transformers/all-MiniLM-L6-v2 --seed 0 \
    --extra-test wgna25=corpus/wgna25 --relocate

# position-randomised training
python run.py --data corpus/wgna24 --model sentence-transformers/all-MiniLM-L6-v2 --seed 0 \
    --extra-test wgna25=corpus/wgna25 --relocate --augment-position

# label smoothing
python run.py --data corpus/wgna24 --model sentence-transformers/all-MiniLM-L6-v2 --seed 0 \
    --extra-test wgna25=corpus/wgna25 --label-smoothing 0.1

# leave one prompt type out (2025 version only)
python run.py --data corpus/wgna25 --model sentence-transformers/all-MiniLM-L6-v2 --seed 0 --shift prompt_type
```

Swap `wgna24` and `wgna25` for the other direction. Models used: `lr` (TF-IDF + logistic regression), `sentence-transformers/all-MiniLM-L6-v2`, `sentence-transformers/all-mpnet-base-v2`, `answerdotai/ModernBERT-base`; seeds 0–4.

Training settings are fixed for all encoders: 2 epochs, AdamW, learning rate 2e-5, batch size 16, maximum length 512 tokens, no warm-up, no gradient clipping. Numbers can differ slightly across hardware.

Run the checks with:

```bash
python selftest.py
```

## Licence

Code: MIT (see `LICENSE`). The datasets keep their own licence (CC BY 4.0).
