ssh -J user@jump-host user@mail-host \
  "cd /path/to/repo && python encode_sparse_stdout.py --ham ./maildir/ham --spam ./maildir/spam --limit 20000" \
  | python train_spam_stdin.py --epochs 5 --lr 5e-3
