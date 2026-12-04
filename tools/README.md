# Tools

Utilities for checkpoint evaluation, Maildir inference, 4-quadrant auditing, corpus normalization, and CPU pinning.

## Evaluation & Inspection

* **`checkpoint_eval.py`**: Evaluate a saved checkpoint on a disjoint `--offset` / `--limit` split (`ROC-AUC`, `PR-AUC`, threshold sweep, `Recall @ target FPR`, and `verdict` quadrant summary).
  ```bash
  uv run --extra cpu python tools/checkpoint_eval.py \
    --model ./checkpoints-spam --ham ./maildir/ham --spam ./maildir/spam --offset 440000 --limit 20000
  ```
* **`checkpoint_inspect.py`**: Attribute per-email token logit drivers (`--file` or Maildir error dump) or list top global SPAM / HAM / high-evidence tokens (`--top-vocab N`).
  ```bash
  uv run --extra cpu python tools/checkpoint_inspect.py --model ./checkpoints-spam --top-vocab 25
  uv run --extra cpu python tools/checkpoint_inspect.py --model ./checkpoints-spam --file ./sample.eml
  ```
* **`diagnose_eval_gap.py`**: Verify forward-pass equivalence between `BagOfTokensSpamModel` and `encode_sparse_stdout.py` across sequence lengths and splits.

## 3-Way Maildir Triage & Quadrant Auditing

* **`infer_maildir.py`**: Stream 3-way `HAM` / `UNC` / `SPAM` inference with `(st_dev, st_ino)` hardlink caching, emitting `inferred_label`, `ham_logit`, `spam_logit`, `verdict`, `evidence`, `spam_prob`, and `path`.
  ```bash
  uv run --extra cpu python tools/infer_maildir.py \
    --model ./checkpoints-spam --dir /path/to/maildir \
    --ham-threshold 0.25 --spam-threshold 0.85 --batch-size 256 > triage.tsv
  ```
* **`infer_plot_histogram.py`**: Read `infer_maildir.py` TSV from stdin, print `±3σ` quantile tables, and render a 5×4 Seaborn distribution PNG.
  ```bash
  uv run --extra cpu python tools/infer_plot_histogram.py --title "Maildir Triage" --output triage_5x4.png < triage.tsv
  ```
* **`infer_audit_quadrants.py`**: Cross-tabulate `infer_maildir.py` TSV across `Folder (HAM / SPAM / CONFUSED)` × `4 Quadrants` × `Inferred (HAM / UNC / SPAM)` and emit actionable flips/resolutions sorted by `|verdict|`.
  ```bash
  uv run --extra cpu python tools/infer_audit_quadrants.py triage.tsv --output-tsv corpus_disagreements.tsv
  ```
* **`cleanup_mails.py`**: Move flagged emails from `infer_audit_quadrants.py` TSV into review Maildirs (`ham_to_spam`, `spam_to_ham`, `confused_to_ham`, `confused_to_spam`, `confused_to_confused`), preserving original filenames.
  ```bash
  uv run --extra cpu python tools/cleanup_mails.py corpus_disagreements.tsv ./sorted_review --dry-run
  ```

## Corpus Preparation & Diagnostics

* **`corpus_normalize.py`**: Pre-flatten and content-deduplicate raw Maildirs into `<dest>/CC/<hash>` with hardlinked directory mirrors.
  ```bash
  find /path/to/maildir -type f -print0 \
    | uv run --extra cpu python tools/corpus_normalize.py ./flattened --strip-prefix /path/to/maildir -0
  ```
* **`corpus_audit.py`**: Benchmark `normalize_email` speed, Tier-1 byte signal frequencies, charset fallbacks, and untruncated token-length sigma tails.
* **`corpus_audit_mojibake.py` & `corpus_refresh_tsv.py`**: Detect mojibake / lying charsets in raw Maildirs and surgically refresh affected flattened files in-place.
* **`corpus_find_cross_labels.py`**: Find `Message-ID`s present in both `--ham` and `--spam` directories.
* **`corpus_preview.py` & `corpus_verify_idempotency.py`**: Preview normalized output or verify round-trip normalization idempotency.
* **`maildir_repair_passthrough.py`**: Repair malformed headers/charsets in raw Maildirs while preserving filenames and `(st_dev, st_ino)` hardlinks.
* **`inspect_unreachable_tokens.py`**: List non-NFC tokens in a saved tokenizer unreachable under NFC normalization.

## Split-Host Training & Runtime Helpers

* **`train_resolve_samples.py`**: Resolve anonymous `sample#<idx>` lines from `train_spam_stdin.py` logs back to local file paths and `Message-ID`s.
* **`logs_clean.py`**: Strip ANSI escape codes and `tqdm` progress bars from training logs.
* **`run_opt.sh` & `run_ecores.sh`**: NUMA- and core-aware CPU affinity wrappers (`P-cores` vs `E-cores`) for split-host encoding/training pipelines (`local_pipe.sh`, `pull_gpu_host.sh`, `push_gpu_host.sh`).
