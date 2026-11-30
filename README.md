# Sparse Spam Classifier

A PyTorch-based framework for training a linear spam classification head (`spam_head`) over frozen sparse vocabulary embeddings (`ModernBertWithSparseHeadModel`) and lexical null-hypothesis baselines (`--sparse-mode` `learned`, `binary`, `count`, `log1p`).

## Sparse Modes (`--sparse-mode`)

| Mode | Description | Neural Backbone Required |
| --- | --- | --- |
| `learned` | Contextual `ReLU(activation_head(hidden))` scatter-reduced (`amax`) over vocabulary IDs | Yes |
| `binary` | Multi-hot token presence (`1.0` per unique non-special token ID) | No (tokenizer-only) |
| `count` | Raw subword occurrence counts per email | No (tokenizer-only) |
| `log1p` | Sublinear `log1p(count)` term frequency per email | No (tokenizer-only) |
## Installation

```bash
# Clone the repository
git clone <repository-url>
cd embedding-distillation

# Install dependencies (requires uv)
uv sync --extra cuda  # or: uv sync --extra cpu
```
## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE.md) file for details.
