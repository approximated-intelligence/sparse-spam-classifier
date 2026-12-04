import torch

SPARSE_MODES = ("learned", "binary", "count", "log1p", "softlog")
SPARSE_MODE_TO_ID = {m: i for i, m in enumerate(SPARSE_MODES)}
ID_TO_SPARSE_MODE = {i: m for i, m in enumerate(SPARSE_MODES)}
import torch.nn as nn
from transformers import (
    AutoConfig,
    AutoModel,
    AutoModelForMaskedLM,
    ModernBertConfig,
    ModernBertForMaskedLM,
    ModernBertModel,
    PretrainedConfig,
    PreTrainedModel,
)


class ModernBertWithActivationHeadConfig(ModernBertConfig):
    model_type = "modern-bert-with-activation-head"


class ModernBertWithActivationHeadModel(ModernBertForMaskedLM):
    config_class = ModernBertWithActivationHeadConfig

    def __init__(self, config: ModernBertConfig):
        if not isinstance(config, ModernBertWithActivationHeadConfig):
            config = ModernBertWithActivationHeadConfig.from_dict(config.to_dict())
        super().__init__(config)
        self.activation_head = nn.Linear(
            self.head.dense.in_features,
            1,
            bias=False,
            device=self.head.dense.weight.device,
        )
        self.post_init()

    def setup_for_training(self):
        for p in self.model.parameters():
            p.requires_grad = False
        for p in self.head.parameters():
            p.requires_grad = False
        for p in self.decoder.parameters():
            p.requires_grad = False
        for p in self.activation_head.parameters():
            p.requires_grad = True
        return self

    def forward(self, input_ids, attention_mask, **kwargs):
        with torch.no_grad():
            hidden = self.model(
                input_ids=input_ids, attention_mask=attention_mask
            ).last_hidden_state.detach()
        if self.training:
            scores = torch.relu(self.activation_head(hidden))
            mask = attention_mask.unsqueeze(-1)
            embeddings = torch.sum(scores * mask * hidden, dim=1) / mask.sum(
                dim=1
            ).clamp(min=1)
        else:
            with torch.no_grad():
                scores = torch.relu(self.activation_head(hidden))
                mask = attention_mask.unsqueeze(-1)
                embeddings = torch.sum(scores * mask * hidden, dim=1) / mask.sum(
                    dim=1
                ).clamp(min=1)
        return {"embeddings": embeddings}

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, **kwargs):
        return ModernBertModel.from_pretrained.__func__(
            cls, pretrained_model_name_or_path, **kwargs
        )


AutoConfig.register(
    "modern-bert-with-activation-head", ModernBertWithActivationHeadConfig
)
AutoModel.register(
    ModernBertWithActivationHeadConfig, ModernBertWithActivationHeadModel
)
AutoModelForMaskedLM.register(
    ModernBertWithActivationHeadConfig, ModernBertWithActivationHeadModel
)


class ModernBertWithSparseHeadConfig(ModernBertConfig):
    model_type = "modern-bert-with-sparse-head"

    def __init__(self, spam_bias: bool = True, **kwargs):
        super().__init__(**kwargs)
        self.spam_bias = bool(spam_bias)


class ModernBertWithSparseHeadModel(ModernBertForMaskedLM):
    config_class = ModernBertWithSparseHeadConfig

    def __init__(self, config: ModernBertConfig):
        if not isinstance(config, ModernBertWithSparseHeadConfig):
            config = ModernBertWithSparseHeadConfig.from_dict(config.to_dict())
        super().__init__(config)
        self.activation_head = nn.Linear(
            self.head.dense.in_features,
            1,
            bias=False,
            device=self.head.dense.weight.device,
        )
        self.post_init()

    def setup_for_training(self):
        for p in self.model.parameters():
            p.requires_grad = False
        for p in self.head.parameters():
            p.requires_grad = False
        for p in self.decoder.parameters():
            p.requires_grad = False
        for p in self.activation_head.parameters():
            p.requires_grad = True
        return self

    def forward(self, input_ids, attention_mask, **kwargs):
        batch_size, seq_len = input_ids.shape
        vocab_size = self.model.config.vocab_size
        with torch.no_grad():
            hidden = self.model(
                input_ids=input_ids, attention_mask=attention_mask
            ).last_hidden_state.detach()
        if self.training:
            scores = torch.relu(self.activation_head(hidden)).squeeze(-1)
            embeddings = torch.zeros(
                batch_size, vocab_size, dtype=hidden.dtype, device=hidden.device
            )
            token_mask = attention_mask
            embeddings = embeddings.scatter_reduce_(
                dim=1,
                index=input_ids,
                src=scores * token_mask,
                reduce="amax",
                include_self=False,
            )
        else:
            with torch.no_grad():
                scores = torch.relu(self.activation_head(hidden)).squeeze(-1)
                embeddings = torch.zeros(
                    batch_size, vocab_size, dtype=hidden.dtype, device=hidden.device
                )
                token_mask = attention_mask * self.valid_token_mask[input_ids]
                embeddings = embeddings.scatter_reduce_(
                    dim=1,
                    index=input_ids,
                    src=scores * token_mask,
                    reduce="amax",
                    include_self=False,
                )
        return {"embeddings": embeddings}

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, **kwargs):
        model = ModernBertModel.from_pretrained.__func__(
            cls, pretrained_model_name_or_path, **kwargs
        )
        valid_token_mask = torch.ones(
            model.config.vocab_size,
            dtype=torch.bool,
            device=model.activation_head.weight.device,
        )
        for attr in (
            "cls_token_id",
            "sep_token_id",
            "pad_token_id",
            "bos_token_id",
            "eos_token_id",
        ):
            tok_id = getattr(model.config, attr, None)
            if tok_id is not None and 0 <= tok_id < model.config.vocab_size:
                valid_token_mask[tok_id] = False
        model.register_buffer("valid_token_mask", valid_token_mask, persistent=False)
        return model


AutoConfig.register("modern-bert-with-sparse-head", ModernBertWithSparseHeadConfig)
AutoModel.register(ModernBertWithSparseHeadConfig, ModernBertWithSparseHeadModel)
AutoModelForMaskedLM.register(
    ModernBertWithSparseHeadConfig, ModernBertWithSparseHeadModel
)


class ModernBertWithSparseAndSpamHeadConfig(ModernBertWithSparseHeadConfig):
    model_type = "modern-bert-with-sparse-and-spam-head"


class ModernBertWithSparseAndSpamHeadModel(ModernBertWithSparseHeadModel):
    config_class = ModernBertWithSparseAndSpamHeadConfig

    def __init__(self, config: ModernBertConfig):
        if not isinstance(config, ModernBertWithSparseAndSpamHeadConfig):
            config = ModernBertWithSparseAndSpamHeadConfig.from_dict(config.to_dict())
        super().__init__(config)
        self.spam_head = nn.Linear(
            config.vocab_size,
            2,
            bias=bool(getattr(config, "spam_bias", True)),
            device=self.activation_head.weight.device,
        )
        self.post_init()

    def setup_for_spam_training(self):
        for p in self.parameters():
            p.requires_grad = False
        for p in self.spam_head.parameters():
            p.requires_grad = True
        return self

    def forward(self, input_ids, attention_mask, **kwargs):
        out = super().forward(
            input_ids=input_ids, attention_mask=attention_mask, **kwargs
        )
        spam_logits = self.spam_head(out["embeddings"])
        spam_probs = torch.softmax(spam_logits, dim=-1)
        return {
            "embeddings": out["embeddings"],
            "spam_logits": spam_logits,
            "spam_probs": spam_probs,
        }


AutoConfig.register(
    "modern-bert-with-sparse-and-spam-head", ModernBertWithSparseAndSpamHeadConfig
)
AutoModel.register(
    ModernBertWithSparseAndSpamHeadConfig, ModernBertWithSparseAndSpamHeadModel
)
AutoModelForMaskedLM.register(
    ModernBertWithSparseAndSpamHeadConfig, ModernBertWithSparseAndSpamHeadModel
)


class BagOfTokensSpamConfig(PretrainedConfig):
    model_type = "bag-of-tokens-spam"

    def __init__(
        self,
        vocab_size: int = 50368,
        sparse_mode: str = "binary",
        invalid_token_ids: list[int] | None = None,
        spam_bias: bool = True,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if sparse_mode not in ("binary", "count", "log1p", "softlog"):
            raise ValueError(
                f"BagOfTokensSpamConfig sparse_mode must be binary/count/log1p/softlog, got {sparse_mode!r}"
            )
        self.vocab_size = int(vocab_size)
        self.sparse_mode = sparse_mode
        self.invalid_token_ids = list(invalid_token_ids or [])
        self.spam_bias = bool(spam_bias)


class BagOfTokensSpamModel(PreTrainedModel):
    config_class = BagOfTokensSpamConfig

    def __init__(self, config: BagOfTokensSpamConfig):
        super().__init__(config)
        self.spam_head = nn.Linear(
            config.vocab_size, 2, bias=bool(getattr(config, "spam_bias", True))
        )
        self.register_buffer(
            "valid_token_mask",
            torch.ones(config.vocab_size, dtype=torch.bool),
            persistent=False,
        )
        self._valid_mask_ready = False
        self.post_init()

    def _build_valid_mask(self, device: torch.device | str) -> torch.Tensor:
        valid_mask = torch.ones(self.config.vocab_size, dtype=torch.bool, device=device)
        for tid in self.config.invalid_token_ids:
            if 0 <= int(tid) < self.config.vocab_size:
                valid_mask[int(tid)] = False
        return valid_mask

    def _init_weights(self, module):
        super()._init_weights(module)
        if module is self and self.valid_token_mask.device.type != "meta":
            self.valid_token_mask.copy_(
                self._build_valid_mask(self.valid_token_mask.device)
            )
            self._valid_mask_ready = True

    def forward(self, input_ids, attention_mask, **kwargs):
        if not self._valid_mask_ready:
            self.valid_token_mask.copy_(
                self._build_valid_mask(self.valid_token_mask.device)
            )
            self._valid_mask_ready = True
        batch_size, _ = input_ids.shape
        embeddings = torch.zeros(
            batch_size,
            self.config.vocab_size,
            dtype=torch.float32,
            device=input_ids.device,
        )
        token_mask = (attention_mask * self.valid_token_mask[input_ids]).to(
            torch.float32
        )
        match self.config.sparse_mode:
            case "binary":
                embeddings.scatter_(dim=1, index=input_ids, src=token_mask)
            case "count":
                embeddings.scatter_add_(dim=1, index=input_ids, src=token_mask)
            case "log1p":
                embeddings.scatter_add_(dim=1, index=input_ids, src=token_mask)
                embeddings = torch.log1p(embeddings)
            case "softlog":
                embeddings.scatter_add_(dim=1, index=input_ids, src=token_mask)
                lg = torch.log1p(embeddings)
                embeddings = lg / (1.0 + lg)
            case _:
                raise ValueError(
                    f"Unsupported sparse_mode: {self.config.sparse_mode!r}"
                )
        spam_logits = self.spam_head(embeddings)
        spam_probs = torch.softmax(spam_logits, dim=-1)
        verdict = spam_logits[:, 1] - spam_logits[:, 0]
        evidence = spam_logits[:, 1] + spam_logits[:, 0]
        return {
            "embeddings": embeddings,
            "spam_logits": spam_logits,
            "spam_probs": spam_probs,
            "verdict": verdict,
            "evidence": evidence,
        }


AutoConfig.register("bag-of-tokens-spam", BagOfTokensSpamConfig)
AutoModel.register(BagOfTokensSpamConfig, BagOfTokensSpamModel)
BACKBONE_SPECIAL_TOKENS = frozenset({"[PAD]"})


def collect_invalid_token_ids(tokenizer, config) -> list[int]:
    vocab = tokenizer.get_vocab()
    sids = {int(vocab[tok]) for tok in BACKBONE_SPECIAL_TOKENS if tok in vocab}
    for attr in (
        "cls_token_id",
        "sep_token_id",
        "pad_token_id",
        "bos_token_id",
        "eos_token_id",
    ):
        tid = getattr(config, attr, None)
        if tid is not None:
            sids.add(int(tid))
    return sorted(sids)
