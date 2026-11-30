bash tools/run_opt.sh uv run --extra cpu encode_sparse_stdout.py \
  --model ./checkpoints-mmarco/checkpoint-100000 \
  --ham ./maildir/ham --spam ./maildir/spam \
  --offset 0 --limit 100000 --max-length 2048 --manifest train_manifest.tsv \
| bash tools/run_ecores.sh uv run --extra cpu train_spam_stdin.py \
  --base-model ./checkpoints-mmarco/checkpoint-100000 \
  --epochs 5 --batch-size 64 --grad-accum 4 --lr 5e-3
