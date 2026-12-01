# native-ad-detector-position-shift

Code and saved model outputs for a study of why detectors of LLM-generated native ads fail when moved between the two public versions of the Webis Generated Native Ads dataset (2024 and 2025), whether their confidence can still be trusted when they do, and which remedies help.

The study covers:

- bidirectional cross-version transfer (train on 2024, test on 2025, and the reverse) with five random seeds per model;
- calibration (ECE, Brier, Balanced Brier Score) and selective prediction (risk–coverage, AURC, coverage at 1% risk);
- a position intervention that cuts the ad sentence out of a response and re-inserts it at the start, middle or end;
- leave-one-prompt-type-out experiments inside the 2025 version, with the same position intervention;
- a breakdown of the remaining gap by ad attributes (prompt type, generating LLM, number of ad sentences, length, search engine, topic);
- a sentence-level detector that cannot see where a sentence stands in the response, used as a control;
- an external check of the position effect on LLMAdBench, where the dataset authors wrote an ad for the same advertiser into each response at four different positions;
- remedies: position-randomised training, label smoothing, recalibration on a few labelled target samples, and adding a few labelled target samples to the training set (with a target-only control).

Code comments are written in Chinese.

## Contents

| Path | Purpose |
|---|---|
| `data.py` | Dataset loading, leave-one-group-out splits, ad relocation, position augmentation, sentence splitting, LLMAdBench loader |
| `metrics.py` | ECE, Brier, Balanced Brier Score, temperature scaling, risk–coverage, AURC |
| `run.py` | Train one detector and evaluate it on in-distribution, cross-version, relocated and external test sets |
| `summarize.py` | Mean ± standard deviation over seeds for every model, training set, training variant and test set |
| `compare.py` | Paired comparisons with 95% confidence intervals and Bonferroni thresholds: position intervention, training variants against the baseline, held-out prompt types, LLMAdBench; threshold-free metrics (AUROC, average precision, F1 at the best threshold) |
| `decompose.py` | Recall by ad attribute, the step-by-step alignment of 2025 ads to the 2024 version, and a multi-factor regression of detection on ad attributes |
| `overlap.py` | Checks that no query or response of one dataset's test set appears in another dataset's training or validation set |
| `analyze.py` | Bootstrap confidence intervals and few-shot target recalibration from saved logits |
| `ensemble.py` | Five-seed ensembles, agreement between seeds, and two-level (seed and sample) bootstrap intervals from saved logits |
| `figures.py` | The figures of the paper |
| `selftest.py` | Checks of the metrics against hand-computed values and an end-to-end run on synthetic data |
| `queue-local.sh`, `queue-only.sh`, `queue-std.sh` | The run queues used for the supplementary experiments |
| `results/`, `results-ext/` | Outputs of the MiniLM and logistic-regression runs (Apple M3 Max); `results-ext/` holds the baseline re-run with the LLMAdBench test sets |
| `results-gpu/` | MPNet and ModernBERT: baseline, position intervention, position-randomised training, standard-recipe check for MPNet (NVIDIA RTX 4080 SUPER) |
| `results-5090/`, `results-5090-ext/` | MPNet and ModernBERT: sentence-level detector, few-shot target data and its target-only control, standard-recipe check for ModernBERT; `results-5090-ext/` holds the baseline re-run on this GPU with the LLMAdBench test sets, used as the same-machine reference (NVIDIA RTX 5090) |
| `figures/` | Rendered figures (PDF and PNG) |

Each run writes a `.json` file with all metrics and a `.npz` file with the raw logits and labels of every test set, so every table and figure can be recomputed without training. File names end in the training variant (`posaug`, `ls0.1`, `sent`, `shot200`, `only200`, `only200-ep20`, `std`; none for the baseline) and the seed.

## Setup

Python 3.12 and the packages in `requirements.txt`:

```bash
pip install -r requirements.txt
```

## Data

The datasets are not redistributed here. Download them (all CC BY 4.0) and unpack them so that the files sit directly in the folders below:

| Folder | Dataset |
|---|---|
| `corpus/wgna24/` | Webis Generated Native Ads 2024 (v3), https://zenodo.org/records/15270283 |
| `corpus/wgna25/` | Webis Generated Native Ads 2025, https://zenodo.org/records/19736790 |
| `corpus/llmadbench/` | `Unlabeled.parquet` from LLMAdBench, https://huggingface.co/datasets/ruiai-work/LLMADBENCH |

`corpus/wgna25/` must also contain `insertion_metadata.jsonl` and `insertion_prompts.csv`.

## Recomputing the tables and figures from the saved outputs

```bash
python summarize.py              # MiniLM and logistic regression
python summarize.py results-gpu  # MPNet and ModernBERT
python compare.py                # paired comparisons, confidence intervals, held-out prompt types, LLMAdBench
python decompose.py              # recall by ad attribute, step-by-step alignment, regression (needs the datasets)
python overlap.py                # query and response overlap between the datasets (needs the datasets)
python analyze.py                # bootstrap intervals and few-shot recalibration
python ensemble.py               # five-seed ensembles and two-level bootstrap intervals
python figures.py                # writes figures/Fig1–Fig6 (Fig1 and Fig4 need the datasets)
```

## Re-running the experiments

One run trains a detector on one dataset version and evaluates it on its own test set, on the other version, and on the relocated variants of both:

```bash
M=sentence-transformers/all-MiniLM-L6-v2

# baseline with the position intervention
python run.py --data corpus/wgna24 --model $M --seed 0 --extra-test wgna25=corpus/wgna25 --relocate

# baseline, also evaluated on the four LLMAdBench position sets
python run.py --data corpus/wgna24 --model $M --seed 0 --extra-test wgna25=corpus/wgna25 \
    --extra-test llmad=corpus/llmadbench --results-dir results-ext

# position-randomised training
python run.py --data corpus/wgna24 --model $M --seed 0 --extra-test wgna25=corpus/wgna25 --relocate --augment-position

# label smoothing
python run.py --data corpus/wgna24 --model $M --seed 0 --extra-test wgna25=corpus/wgna25 --label-smoothing 0.1

# sentence-level detector
python run.py --data corpus/wgna24 --model $M --seed 0 --extra-test wgna25=corpus/wgna25 \
    --extra-test llmad=corpus/llmadbench --sentence-level --batch-size 32

# add 200 labelled target training samples to the source training set
python run.py --data corpus/wgna24 --model $M --seed 0 --extra-test wgna25=corpus/wgna25 \
    --target-shots 200 --target-data corpus/wgna25

# control: train on those 200 target samples only, for 20 epochs
python run.py --data corpus/wgna24 --model $M --seed 0 --extra-test wgna25=corpus/wgna25 \
    --target-shots 200 --target-data corpus/wgna25 --target-only --epochs 20

# standard fine-tuning recipe (linear warm-up and decay, gradient clipping)
python run.py --data corpus/wgna24 --model sentence-transformers/all-mpnet-base-v2 --seed 0 \
    --extra-test wgna25=corpus/wgna25 --relocate --standard-recipe

# leave one prompt type out (2025 version only), with the position intervention on the held-out type
python run.py --data corpus/wgna25 --model $M --seed 0 --shift prompt_type --relocate
```

Swap `wgna24` and `wgna25` for the other direction. Models used: `lr` (TF-IDF + logistic regression), `sentence-transformers/all-MiniLM-L6-v2`, `sentence-transformers/all-mpnet-base-v2`, `answerdotai/ModernBERT-base`; seeds 0–4.

Unless an option says otherwise, training settings are fixed for all encoders: 2 epochs, AdamW, learning rate 2e-5, batch size 16, maximum length 512 tokens (128 for the sentence-level detector), no warm-up, no gradient clipping. Numbers can differ slightly across hardware and library versions; `requirements.txt` lists the versions used on the Apple machine.

Run the checks with:

```bash
python selftest.py
```

## Licence

Code: MIT (see `LICENSE`). The datasets keep their own licences (CC BY 4.0).
