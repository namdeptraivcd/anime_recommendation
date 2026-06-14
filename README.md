# anime_recommendation

Anime recommendation models and evaluation scripts.

## Setup

Use the `nlp` conda environment because the base Python environment may not have `torch`.

```bash
conda activate nlp
```

If you do not activate the environment, run scripts with:

```bash
/Users/apple/miniconda3/envs/nlp/bin/python <script.py>
```

## Required Files

Put processed data in:

```text
processed_data/
```

Put saved model checkpoints in:

```text
saved_models/
```

For `MF_svm`, the loader expects these files:

```text
saved_models/mf_best.pth
saved_models/linear_svm_l6_best.pth
saved_models/svm_scaler.pkl
```

`processed_data/` and `saved_models/` are ignored by Git.

## Select Default Model

Set the default model in `config.yaml`:

```yaml
recommender: "MF_svm"
```

Supported model names:

```text
MF_logistic
MF_bpr
MF_svm
GMF
MLP
NeuMF
NFM
```

## Run Recommendation

Interactive recommendation with the model from `config.yaml`:

```bash
python main.py
```

Command-line recommendation:

```bash
python sample.py --user-id 0 --top-n 10
```

Run a specific model:

```bash
python sample.py --model MF_svm --user-id 0 --top-n 10
```

Quick test with fewer candidate anime:

```bash
python sample.py --model MF_svm --user-id 0 --top-n 10 --max-candidates 100
```

Save recommendations to CSV:

```bash
python sample.py --model MF_svm --user-id 0 --top-n 10 --output recommendations.csv
```

Include anime the user has already seen:

```bash
python sample.py --model MF_svm --user-id 0 --top-n 10 --include-seen
```

## Train Model

`train.py` trains the model selected in `config.yaml`.

```bash
python train.py
```

The trained checkpoint is saved to:

```text
saved_models/<model_name>.pth
```

## Evaluate Model

Sampled ranking evaluation:

```bash
python evaluate.py --model MF_svm --eval sampled
```

Full-corpus evaluation:

```bash
python evaluate.py --model MF_svm --eval full
```

Run both sampled and full-corpus evaluation:

```bash
python evaluate.py --model MF_svm --eval both
```

Evaluate specific K values:

```bash
python evaluate.py --model MF_svm --eval full --k-list 5 10 20
```

Quick sampled evaluation:

```bash
python evaluate.py --model MF_svm --eval sampled --max-sampled-users 1000
```

Quick full-corpus evaluation:

```bash
python evaluate.py --model MF_svm --eval full --max-full-users 100
```

## Evaluate All Models

Sampled evaluation for all saved models:

```bash
for m in MF_logistic MF_bpr MF_svm GMF MLP NeuMF NFM; do
  echo "===== $m ====="
  python evaluate.py --model $m --eval sampled
done
```

Full-corpus evaluation for all saved models:

```bash
for m in MF_logistic MF_bpr MF_svm GMF MLP NeuMF NFM; do
  echo "===== $m ====="
  python evaluate.py --model $m --eval full
done
```

## Preprocess Data

Run preprocessing with default paths:

```bash
python preprocess.py
```

Custom input/output paths:

```bash
python preprocess.py \
  --rating-path path/to/rating.csv \
  --anime-path path/to/anime.csv \
  --out-dir processed_data
```
