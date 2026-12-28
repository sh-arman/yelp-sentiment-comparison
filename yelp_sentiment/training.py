"""Training loop, early stopping and grid search for all four networks."""
import time
from itertools import product

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader, Dataset

from .data import SEED, set_seed

GRAD_CLIP = 1.0
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class SparseRows(Dataset):
    """Rows of a CSR matrix, batched in the format nn.EmbeddingBag expects."""

    def __init__(self, matrix, labels):
        self.matrix = matrix.tocsr().astype(np.float32)
        self.labels = torch.as_tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return i

    def collate(self, batch):
        rows = self.matrix[np.asarray(batch)]
        return (torch.from_numpy(rows.indices.astype(np.int64)), torch.from_numpy(rows.indptr[:-1].astype(np.int64)),
                torch.from_numpy(rows.data), self.labels[batch])


class WordSequences(Dataset):
    def __init__(self, ids, lengths, labels):
        self.ids, self.lengths = torch.as_tensor(ids), torch.as_tensor(lengths)
        self.labels = torch.as_tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return self.ids[i], self.lengths[i], self.labels[i]


def make_loader(dataset, batch_size, shuffle=False, seed=SEED):
    generator = torch.Generator().manual_seed(seed) if shuffle else None
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator,
                      collate_fn=getattr(dataset, "collate", None), pin_memory=device.type == "cuda")


def class_weights(labels, n_classes):
    """Inverse-frequency weights N / (K * N_c)."""
    counts = np.bincount(labels, minlength=n_classes)
    return torch.tensor(counts.sum() / (n_classes * np.maximum(counts, 1)), dtype=torch.float32)


def forward(model, inputs, amp):
    with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
        return model(*(t.to(device, non_blocking=True) for t in inputs)).float()


@torch.no_grad()
def predict(model, dataset, batch_size=512, amp=False):
    """Class probabilities in dataset order, and the unweighted mean cross-entropy."""
    model.eval()
    logits = torch.cat([forward(model, inputs, amp).cpu() for *inputs, _ in make_loader(dataset, batch_size)])
    return logits.softmax(1).numpy(), nn.functional.cross_entropy(logits, dataset.labels).item()


def fit(build, config, train, val, n_classes, batch_size, epochs, patience, eval_batch_size=512, amp=False,
        make_optimizer=None, seed=SEED):
    """Train one configuration and restore the epoch with the best validation macro F1."""
    set_seed(seed)
    model = build(config).to(device)
    weight = class_weights(train.labels.numpy(), n_classes).to(device) if config["class_weights"] else None
    criterion = nn.CrossEntropyLoss(weight=weight)
    loader = make_loader(train, batch_size, shuffle=True, seed=seed)
    if make_optimizer:
        optimizer, scheduler = make_optimizer(model, config, len(loader) * epochs)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
        scheduler = None
    scaler = torch.amp.GradScaler(device.type, enabled=amp)

    history, best_f1, best_state, stale = [], -1.0, None, 0
    for epoch in range(1, epochs + 1):
        started, losses = time.perf_counter(), []
        model.train()
        for *inputs, labels in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(forward(model, inputs, amp), labels.to(device, non_blocking=True))
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            clip_grad_norm_(model.parameters(), GRAD_CLIP)
            scaler.step(optimizer)
            scaler.update()
            if scheduler:
                scheduler.step()
            losses.append(loss.detach())
        prob, val_loss = predict(model, val, eval_batch_size, amp)
        val_f1 = f1_score(val.labels, prob.argmax(1), average="macro", zero_division=0)
        history.append({"epoch": epoch, "train_loss": torch.stack(losses).mean().item(), "val_loss": val_loss,
                        "val_macro_f1": float(val_f1), "seconds": round(time.perf_counter() - started, 1)})
        print("  " + "  ".join(f"{k}={v:.4g}" for k, v in history[-1].items()), flush=True)
        if val_f1 > best_f1 + 1e-4:
            best_f1, stale = val_f1, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(best_state)
    return model, history


def grid_search(build, grid, fixed, train, val, **fit_args):
    """Try every combination in `grid`; rank by validation macro F1, then validation loss."""
    rows, configs = [], [dict(zip(grid, values)) | fixed for values in product(*grid.values())]
    for i, config in enumerate(configs, 1):
        print(f"trial {i}/{len(configs)}  " + "  ".join(f"{k}={config[k]}" for k in grid), flush=True)
        _, history = fit(build, config, train, val, **fit_args)
        best = max(history, key=lambda h: h["val_macro_f1"])
        rows.append({"trial": i, **{k: str(config[k]) for k in grid}, "val_macro_f1": best["val_macro_f1"],
                     "val_loss": best["val_loss"]})
        if device.type == "cuda":
            torch.cuda.empty_cache()
    table = pd.DataFrame(rows).sort_values(["val_macro_f1", "val_loss"], ascending=[False, True], ignore_index=True)
    return configs[table.loc[0, "trial"] - 1], table
