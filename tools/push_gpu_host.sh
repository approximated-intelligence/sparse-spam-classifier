python encode_sparse_stdout.py --ham ./maildir/ham --spam ./maildir/spam --limit 20000 \
  | ssh -J user@jump-host user@gpu-host \
    "cd /path/to/repo && python train_spam_stdin.py --epochs 5 --lr 5e-3"
