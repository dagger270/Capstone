"""Training loop for the fast-path classifier.

Paper Section III-B hyperparameters: AdamW (lr 1e-3, cosine decay, 5-epoch warmup),
batch size 256, weight decay 1e-4, dropout 0.3, up to 100 epochs, early stopping on
validation macro-F1; cross-entropy with inverse-frequency class weighting and label
smoothing 0.1.

Run:
    python -m rfgpt.classifier.train --hdf5 /path/GOLD_XYZ_OSC.0001_1024.hdf5 \
        --out model_weights/resnet1d.pt
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .dataset import (
    MODULATION_CLASSES_2018,
    RadioMLDataset,
    stratified_split,
)
from .model import build_model
from ..preprocess.normalize import normalize_iq as normalize_frame


def _make_torch_dataset(rml: RadioMLDataset):
    import torch
    from torch.utils.data import Dataset

    class _DS(Dataset):
        def __len__(self):
            return len(rml)

        def __getitem__(self, i):
            iq, label, _snr = rml[i]
            iq = normalize_frame(iq)
            x = np.stack([iq.real, iq.imag], axis=0).astype("float32")
            return torch.from_numpy(x), label

    return _DS()


def train(
    hdf5_path: str,
    out_path: str = "model_weights/resnet1d.pt",
    epochs: int = 100,
    batch_size: int = 256,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    warmup_epochs: int = 5,
    label_smoothing: float = 0.1,
    patience: int = 10,
    seed: int = 0,
):
    import torch
    from torch.utils.data import DataLoader, Subset
    from sklearn.metrics import f1_score

    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    full = RadioMLDataset(hdf5_path)
    split = stratified_split(full.labels, full.snr, seed=seed)
    base = _make_torch_dataset(full)
    dl_train = DataLoader(Subset(base, split.idx_train), batch_size, shuffle=True, num_workers=4)
    dl_val = DataLoader(Subset(base, split.idx_val), batch_size, shuffle=False, num_workers=4)

    num_classes = len(MODULATION_CLASSES_2018)

    # Inverse-frequency class weights for cross-entropy.
    counts = np.bincount(full.labels[split.idx_train], minlength=num_classes)
    weights = torch.tensor((counts.sum() / (counts + 1e-9)), dtype=torch.float32)
    weights = (weights / weights.mean()).to(device)

    model = build_model(num_classes, dropout=0.3).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    def lr_lambda(epoch: int) -> float:
        if epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs
        progress = (epoch - warmup_epochs) / max(1, epochs - warmup_epochs)
        return 0.5 * (1 + np.cos(np.pi * progress))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    criterion = torch.nn.CrossEntropyLoss(weight=weights, label_smoothing=label_smoothing)

    best_f1, best_state, since_improved = -1.0, None, 0
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(epochs):
        model.train()
        for x, y in dl_train:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            opt.step()
        sched.step()

        # Validation macro-F1.
        model.eval()
        preds, gts = [], []
        with torch.no_grad():
            for x, y in dl_val:
                logits = model(x.to(device))
                preds.append(logits.argmax(1).cpu().numpy())
                gts.append(y.numpy())
        f1 = f1_score(np.concatenate(gts), np.concatenate(preds), average="macro")
        print(f"epoch {epoch:3d}  val_macro_f1={f1:.4f}  lr={sched.get_last_lr()[0]:.2e}")

        if f1 > best_f1:
            best_f1, best_state, since_improved = f1, model.state_dict(), 0
            torch.save({"state_dict": best_state,
                        "classes": MODULATION_CLASSES_2018,
                        "val_macro_f1": best_f1}, out_path)
        else:
            since_improved += 1
            if since_improved >= patience:
                print(f"early stopping at epoch {epoch} (best macro-F1={best_f1:.4f})")
                break

    full.close()
    print(f"saved best model to {out_path} (macro-F1={best_f1:.4f})")


def main():
    ap = argparse.ArgumentParser(description="Train the fast-path IQ classifier")
    ap.add_argument("--hdf5", required=True, help="Path to RadioML 2018.01A .hdf5")
    ap.add_argument("--out", default="model_weights/resnet1d.pt")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=256)
    args = ap.parse_args()
    train(args.hdf5, args.out, epochs=args.epochs, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
