# Sparse Spam Classifier

Train a linear spam classification head (`spam_head`) over frozen sparse vocabulary embeddings (`ModernBertWithSparseHeadModel`) and lexical null-hypothesis baselines.

<img alt="Sparse Spam Classifier" src="https://repository-images.githubusercontent.com/1478394330/d991bfcb-07cd-483e-bbba-2cf31634ab3a" style="width: 100%; height: auto;" />

## Installation

```bash
# Clone the repository
git clone https://github.com/approximated-intelligence/sparse-spam-classifier
cd sparse-spam-classifier

# Install dependencies (requires uv)
uv sync --extra cuda  # or: uv sync --extra cpu
```
## Sparse Modes (`--sparse-mode`)

All training and encoding scripts support four `--sparse-mode` choices stored in `config.json`:

| Mode | Description | Neural Backbone |
| --- | --- | --- |
| `learned` *(default)* | Contextual `ReLU(activation_head(hidden))` scatter-reduced (`amax`) over vocabulary IDs | Yes |
| `binary` | Multi-hot token presence (`1.0` per unique non-special token ID) | No (tokenizer-only) |
| `count` | Raw subword occurrence counts per email | No (tokenizer-only) |
| `log1p` | Sublinear `log1p(count)` term frequency per email | No (tokenizer-only) |
## Local Maildir Training & Inspection

```bash
# Train directly on local Maildir folders (CPU or GPU)
uv run --extra cpu python train_spam.py \
  --model ./checkpoints-mmarco/checkpoint-100000 --sparse-mode learned \
  --ham ./maildir/ham --spam ./maildir/spam \
  --epochs 3 --batch-size 32 --grad-accum 1 --lr 5e-3 --output-dir ./checkpoints-spam

# Inspect token-level logit attribution & evaluate on Maildir folders
PYTHONPATH=. uv run --extra cpu python tools/inspect_spam_checkpoint.py ./checkpoints-spam \
  --ham ./maildir/eval_ham --spam ./maildir/eval_spam
```
### Split-Host Streaming Spam Training (via Jump Host)

Stream anonymous `SPSF` sparse records from a CPU mail host to a GPU training host without raw email text leaving the mail server:

```bash
# Option A: Pull from mail host to GPU host locally
ssh -J user@jump-host user@mail-host \
  "cd /path/to/repo && ./tools/run_opt.sh uv run --extra cpu python encode_sparse_stdout.py \
    --model ./checkpoints-mmarco/checkpoint-100000 \
    --ham ./maildir/ham --spam ./maildir/spam --limit 20000 \
    --max-length 2048 --batch-size 32 --manifest ./manifest.tsv" \
  | uv run --extra cuda python train_spam_stdin.py \
    --model ./checkpoints-mmarco/checkpoint-100000 \
    --epochs 5 --batch-size 64 --grad-accum 4 --lr 5e-3 \
    --output-dir ./checkpoints-spam \
  | tee train.log

# Option B: Push from mail host locally to remote GPU host
./tools/run_opt.sh uv run --extra cpu python encode_sparse_stdout.py \
  --model ./checkpoints-mmarco/checkpoint-100000 \
  --ham ./maildir/ham --spam ./maildir/spam --limit 20000 \
  --max-length 2048 --batch-size 32 --manifest ./manifest.tsv \
  | ssh -J user2@jump-host2 user@gpu-host \
    "cd /path/to/repo && uv run --extra cuda python train_spam_stdin.py \
      --model ./checkpoints-mmarco/checkpoint-100000 \
      --epochs 5 --batch-size 64 --grad-accum 4 --lr 5e-3 \
      --output-dir ./checkpoints-spam" \
  | tee train.log

# Option C: Orchestrate both remotely from a third host (mail host to GPU host)
ssh -J user@jump-host user@mail-host \
  "cd /path/to/repo && ./tools/run_opt.sh uv run --extra cpu python encode_sparse_stdout.py \
    --model ./checkpoints-mmarco/checkpoint-100000 \
    --ham ./maildir/ham --spam ./maildir/spam --limit 20000 \
    --max-length 2048 --batch-size 32 --manifest ./manifest.tsv" \
  | ssh -J user2@jump-host2 user@gpu-host \
    "cd /path/to/repo && uv run --extra cuda python train_spam_stdin.py \
      --model ./checkpoints-mmarco/checkpoint-100000 \
      --epochs 5 --batch-size 64 --grad-accum 4 --lr 5e-3 \
      --output-dir ./checkpoints-spam" \
  | tee train.log
```

#### Resolving Misclassified Samples Locally (`tools/local_resolver.py`)

`train_spam_stdin.py` logs repeatedly misclassified records by anonymous `sample#<idx>`. On the mail host, resolve those indices back to local file paths and `Message-ID`s using either the `--manifest` TSV or identical Maildir sampling flags (`--ham`, `--spam`, `--limit` with `seed=42`):

```bash
# Using the manifest written during encoding (recommended)
PYTHONPATH=. uv run --extra cpu python tools/local_resolver.py --manifest ./manifest.tsv train.log

# Or deterministically re-sampling the same Maildir directories without a manifest
PYTHONPATH=. uv run --extra cpu python tools/local_resolver.py \
  --ham ./maildir/ham --spam ./maildir/spam --limit 20000 train.log
```
## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE.md) file for details.
