# native-ad-detector-position-shift

Code and saved model outputs for a study of why detectors of LLM-generated native ads fail when moved between the two public versions of the Webis Generated Native Ads dataset (2024 and 2025), whether their confidence can still be trusted when they do, and which remedies help.

The study covers:

- bidirectional cross-version transfer (train on 2024, test on 2025, and the reverse) with four fine-tuned encoders and five random seeds per model;
- calibration (ECE, Brier, Balanced Brier Score) and selective prediction (risk–coverage, AURC, coverage at 1% risk);
- a position intervention that cuts the ad sentence out of a response and re-inserts it at five relative positions (0, 0.25, 0.5, 0.75, 1), with two controls: re-insertion in place, and collapsing whitespace without moving anything;
- leave-one-prompt-type-out experiments inside the 2025 version, with the same position intervention;
- a breakdown of the remaining gap by ad attributes (prompt type, generating LLM, number of ad sentences, length, search engine, topic);
- a sentence-level detector that cannot see where a sentence stands in the response, used as a control;
- an external check of the position effect on LLMAdBench, where the dataset authors wrote an ad for the same advertiser into each response at four different positions;
- a zero-shot LLM detector (no training) as a reference point;
- remedies: position-randomised training, training on whitespace-normalised text, label smoothing, recalibration on a few labelled target samples, and three ways of using a few labelled target samples (pooling them with the source training set, training on them alone, and continuing to fine-tune the source-trained detector on them);
- a robustness check under a second training recipe without learning-rate warm-up.

Code comments are written in Chinese.

## Contents

| Path | Purpose |
|---|---|
| `data.py` | Dataset loading, leave-one-group-out splits, ad relocation, position augmentation, whitespace normalisation, sentence splitting, LLMAdBench loader |
| `metrics.py` | ECE, Brier, Balanced Brier Score, temperature scaling, risk–coverage, AURC |
| `run.py` | Train one detector and evaluate it on in-distribution, cross-version, relocated and external test sets |
| `zeroshot.py` | Zero-shot detection with an instruction-tuned LLM, evaluated on the same test sets |
| `summarize.py` | Mean ± standard deviation over seeds for every model, training set, training variant and test set |
| `compare.py` | Paired comparisons with 95% confidence intervals and Bonferroni thresholds: position intervention, training variants against the baseline, the three uses of target data against each other, held-out prompt types, LLMAdBench (also split by which 2024 split each ad's seed sentence comes from; this part needs the datasets), threshold-free metrics (AUROC, average precision, F1 at the best threshold), whitespace normalisation at test time, and the zero-shot detector |
| `decompose.py` | Recall by ad attribute, the step-by-step alignment of 2025 ads to the 2024 version, and a multi-factor regression of detection on ad attributes |
| `overlap.py` | Checks that no query or response of one dataset's test set appears in another dataset's training or validation set; traces the seed sentence of every LLMAdBench ad to its split of the 2024 version and measures how far the rewritten ads differ from their seeds |
| `analyze.py` | Few-shot target recalibration (temperature and Platt scaling) from saved logits |
| `ensemble.py` | Five-seed ensembles, agreement between seeds, and two-level (seed and sample) bootstrap intervals from saved logits |
| `figures.py` | The figures of the paper |
| `selftest.py` | Checks of the metrics against hand-computed values and an end-to-end run on synthetic data |
| `queue-rerun.sh`, `queue-extra.sh`, `queue-zeroshot.sh` | The run queues of the main setting |
| `queue-local.sh`, `queue-only.sh`, `queue-std.sh` | The run queues used earlier under the original recipe |
| `results-std/` | **Main setting.** All runs under the standard fine-tuning recipe, trained on one NVIDIA RTX 5090: four encoders, both directions, five seeds, every training variant; plus the logistic-regression baseline and the zero-shot detector |
| `results/`, `results-ext/`, `results-gpu/`, `results-5090/`, `results-5090-ext/` | **Original recipe** (no warm-up, no gradient clipping), used only for the robustness check: MiniLM on an Apple M3 Max, MPNet and ModernBERT on an RTX 4080 SUPER and an RTX 5090 |
| `figures/` | Rendered figures (PDF and PNG) |

Each run writes a `.json` file with all metrics and a `.npz` file with the raw logits and labels of every test set, so every table and figure can be recomputed without training. File names end in the training variant and the seed. Variants: none (baseline), `posaug` (position-randomised training), `sent` (sentence-level), `ls0.1` (label smoothing), `ws` (whitespace-normalised training), `shotK` (K target samples pooled with the source training set), `onlyK-ep20` (trained on those K target samples alone for 20 epochs), `seqK-ep10` (the baseline run continued on those K target samples for 10 epochs), `zeroshot`. Runs under the standard recipe carry an additional `std`.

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

All scripts read the main setting (`results-std/`) by default.

```bash
python summarize.py              # mean ± SD of every metric
python compare.py                # paired comparisons, confidence intervals, held-out prompt types, LLMAdBench, zero-shot
python decompose.py              # recall by ad attribute, step-by-step alignment, regression (needs the datasets)
python overlap.py                # query and response overlap between the datasets, source of the LLMAdBench ad seeds (needs the datasets)
python analyze.py                # few-shot recalibration
python ensemble.py               # five-seed ensembles and two-level bootstrap intervals
python figures.py                # writes figures/Fig1–Fig6 (Fig1 and Fig4 need the datasets)
```

For the original recipe:

```bash
python compare.py --original     # the same comparisons on the original-recipe runs
python summarize.py results      # MiniLM and logistic regression; likewise results-gpu, results-5090
```

## Re-running the experiments

One run trains a detector on one dataset version and evaluates it on its own test set, on the other version, and on the relocated variants of both. The main setting adds `--standard-recipe --results-dir results-std` to every command; `queue-rerun.sh` and `queue-extra.sh` list the exact commands.

```bash
M=sentence-transformers/all-MiniLM-L6-v2
STD="--standard-recipe --results-dir results-std"
BASE="--data corpus/wgna24 --model $M --seed 0 --extra-test wgna25=corpus/wgna25"
EXT="--extra-test llmad=corpus/llmadbench --relocate"

# baseline with the position intervention and the LLMAdBench test sets; then continue
# fine-tuning the trained model on 50, 200 and 1000 labelled target samples for 10 epochs each
python run.py $BASE $EXT --target-data corpus/wgna25 --then-target-shots 50 200 1000 --then-epochs 10 $STD

# position-randomised training
python run.py $BASE $EXT --augment-position $STD

# sentence-level detector
python run.py $BASE $EXT --sentence-level --batch-size 32 $STD

# pool 200 labelled target training samples with the source training set
python run.py $BASE --relocate --target-shots 200 --target-data corpus/wgna25 $STD

# train on those 200 target samples only, for 20 epochs
python run.py $BASE --target-shots 200 --target-data corpus/wgna25 --target-only --epochs 20 $STD

# train and test on whitespace-normalised text
python run.py $BASE --relocate --collapse-whitespace $STD

# label smoothing
python run.py $BASE --label-smoothing 0.1 $STD

# leave one prompt type out (2025 version only), with the position intervention on the held-out type
python run.py --data corpus/wgna25 --model $M --seed 0 --shift prompt_type --relocate $STD

# zero-shot LLM detector
python zeroshot.py --model microsoft/Phi-3.5-mini-instruct
```

Swap `wgna24` and `wgna25` for the other direction. Models used: `lr` (TF-IDF + logistic regression), `sentence-transformers/all-MiniLM-L6-v2`, `sentence-transformers/all-mpnet-base-v2`, `answerdotai/ModernBERT-base`, `microsoft/deberta-v3-base`; seeds 0–4. Without `--standard-recipe` the commands reproduce the original recipe.

Training settings are fixed for all encoders unless an option says otherwise: 2 epochs, AdamW, learning rate 2e-5, batch size 16, maximum length 512 tokens (128 for the sentence-level detector). The standard recipe adds a linear warm-up over the first 10% of the steps, linear decay to zero, and gradient clipping at 1.0; the original recipe uses a constant learning rate without clipping.

Numbers can differ slightly across hardware and library versions, and transfer scores of single seeds are more sensitive to this than in-distribution scores. `requirements.txt` lists the versions on the Apple machine used for the analysis. The main-setting runs used Python 3.12.3, PyTorch 2.8.0 (CUDA 12.8), transformers 5.23.0, scikit-learn 1.9.1, SciPy 1.18.1 and NumPy 2.3.2 on the RTX 5090.

Run the checks with:

```bash
python selftest.py
```

## Licence

Code: MIT (see `LICENSE`). The datasets keep their own licences (CC BY 4.0).
