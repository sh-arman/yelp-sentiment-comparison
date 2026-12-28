"""DistilBERT: subword encoding with head-and-tail truncation, model and optimizer."""
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
    logging,
)

logging.set_verbosity_error()
MAX_LEN = 256  # includes [CLS] and [SEP]
HEAD = 64  # long reviews keep the first 64 and the last 190 subwords
WARMUP = 0.06


class SubwordSequences(Dataset):
    def __init__(self, ids, labels, pad_id):
        self.ids, self.pad_id = ids, pad_id
        self.labels = torch.as_tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return self.ids[i], self.labels[i]

    def collate(self, batch):
        width = max(len(ids) for ids, _ in batch)
        input_ids = torch.full((len(batch), width), self.pad_id)
        mask = torch.zeros_like(input_ids)
        for row, (ids, _) in enumerate(batch):
            input_ids[row, :len(ids)] = torch.from_numpy(ids)
            mask[row, :len(ids)] = 1
        return input_ids, mask, torch.stack([label for _, label in batch])


def encode_subwords(texts, tokenizer, chunk=10_000):
    tail = MAX_LEN - 2 - HEAD
    encoded = np.empty(len(texts), dtype=object)
    for start in range(0, len(texts), chunk):
        batch = tokenizer(list(texts[start:start + chunk]), add_special_tokens=False, truncation=False)["input_ids"]
        for i, ids in enumerate(batch, start):
            if len(ids) > MAX_LEN - 2:
                ids = ids[:HEAD] + ids[-tail:]
            encoded[i] = np.array([tokenizer.cls_token_id, *ids, tokenizer.sep_token_id], dtype=np.int64)
    return encoded


class Classifier(nn.Module):
    """Wraps the Hugging Face model so that it returns logits, like the other networks."""

    def __init__(self, name, n_classes, dropout):
        super().__init__()
        config = AutoConfig.from_pretrained(name, num_labels=n_classes, seq_classif_dropout=dropout)
        self.net = AutoModelForSequenceClassification.from_pretrained(name, config=config)

    def forward(self, input_ids, mask):
        return self.net(input_ids=input_ids, attention_mask=mask).logits


def make_optimizer(model, config, total_steps):
    """AdamW without decay on biases and LayerNorm; linear warmup, then linear decay to zero."""
    skip = ("bias", "LayerNorm.weight", "layer_norm.weight")
    groups = [{"params": [p for n, p in model.named_parameters() if any(s in n for s in skip) == no_decay],
               "weight_decay": 0.0 if no_decay else config["weight_decay"]} for no_decay in (False, True)]
    optimizer = torch.optim.AdamW(groups, lr=config["lr"])
    return optimizer, get_linear_schedule_with_warmup(optimizer, int(WARMUP * total_steps), total_steps)


def load_tokenizer(name):
    return AutoTokenizer.from_pretrained(name)
