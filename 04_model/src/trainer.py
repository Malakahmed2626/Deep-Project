import os
import json
import time
import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from utils import load_json, save_json
from models import get_model, count_params


def confusion_matrix(y_true, y_pred, n):
    cm = np.zeros((n, n), dtype=np.int64)
    np.add.at(cm, (np.asarray(y_true), np.asarray(y_pred)), 1)
    return cm


def metrics_from_cm(cm):
    tp = np.diag(cm).astype(float)
    support = cm.sum(1).astype(float)
    predicted = cm.sum(0).astype(float)
    zeros = np.zeros_like(tp)
    recall = np.divide(tp, support, out=zeros.copy(), where=support > 0)
    precision = np.divide(tp, predicted, out=zeros.copy(), where=predicted > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=zeros.copy(), where=denom > 0)
    return {
        "acc": float(tp.sum() / cm.sum()),
        "macro_f1": float(f1.mean()),
        "recall": recall, "precision": precision, "f1": f1,
    }


def build_criterion(cfg, class_weights, device):
    if cfg["loss"] == "ce_weighted":
        w = torch.tensor(class_weights, dtype=torch.float32, device=device)
        return nn.CrossEntropyLoss(weight=w, label_smoothing=cfg.get("label_smoothing", 0.0))
    if cfg["loss"] == "ce":
        return nn.CrossEntropyLoss(label_smoothing=cfg.get("label_smoothing", 0.0))
    raise ValueError(f"unknown loss {cfg['loss']}")


def train_one_epoch(model, loader, criterion, optimizer, scaler, device, amp):
    model.train()
    log_loss, correct, n = 0.0, 0, 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            out = model(x)
            loss = criterion(out, y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        with torch.no_grad():
            log_loss += F.cross_entropy(out.float(), y, reduction="sum").item()
            correct += (out.argmax(1) == y).sum().item()
            n += y.size(0)
    return log_loss / n, correct / n


@torch.no_grad()
def evaluate(model, loader, device, num_classes, amp=False):
    model.eval()
    log_loss, n = 0.0, 0
    ys, ps = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            out = model(x)
        log_loss += F.cross_entropy(out.float(), y, reduction="sum").item()
        n += y.size(0)
        ys.append(y.cpu().numpy())
        ps.append(out.argmax(1).cpu().numpy())
    cm = confusion_matrix(np.concatenate(ys), np.concatenate(ps), num_classes)
    res = metrics_from_cm(cm)
    res["loss"] = log_loss / n
    res["cm"] = cm
    return res


def overfit_test(build_model, batch, criterion, device, steps=150, lr=1e-3):
    x, y = batch[0].to(device), batch[1].to(device)
    model = build_model().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for step in range(steps):
        opt.zero_grad()
        out = model(x)
        loss = criterion(out, y)
        loss.backward()
        opt.step()
        if step % 25 == 0 or step == steps - 1:
            acc = (out.argmax(1) == y).float().mean().item()
            print(f"  step {step:3d} | loss {loss.item():.4f} | acc {acc:.3f}")
    return acc


def plot_confusion_matrix(cm, class_names, path=None, title="Confusion matrix (row-normalized)"):
    import matplotlib.pyplot as plt
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center",
                    color="white" if cmn[i, j] > 0.5 else "black", fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    return fig


def append_changelog(path, exp_id, note, cfg, result):
    header = ("| date | experiment | what changed | key config | val macro-F1 | val acc | best epoch |\n"
              "|---|---|---|---|---|---|---|\n")
    if not os.path.exists(path):
        with open(path, "w", encoding="utf-8") as f:
            f.write("# Experiments changelog\n\n" + header)
    key = (f"{cfg['model']}, aug={cfg['aug']}, loss={cfg['loss']}, lr={cfg['lr']}, "
           f"wd={cfg['weight_decay']}, bs={cfg['batch_size']}, norm={cfg['norm']}")
    line = (f"| {datetime.date.today()} | {exp_id} | {note} | {key} | "
            f"{result['val_macro_f1']:.4f} | {result['val_acc']:.4f} | {result['best_epoch']} |\n")
    with open(path, "a", encoding="utf-8") as f:
        f.write(line)


def run_experiment(cfg, train_loader, val_loader, class_names, class_weights,
                   exp_root, device, changelog_path=None):
    cfg = json.loads(json.dumps(cfg))
    num_classes = len(class_names)
    exp_dir = os.path.join(exp_root, cfg["exp_id"])
    os.makedirs(exp_dir, exist_ok=True)
    cfg_path = os.path.join(exp_dir, "config.json")
    metrics_path = os.path.join(exp_dir, "metrics.json")
    last_path = os.path.join(exp_dir, "last.pt")
    best_path = os.path.join(exp_dir, "best.pt")

    strip = lambda c: {k: v for k, v in c.items() if k != "note"}
    if os.path.exists(cfg_path):
        old = load_json(cfg_path)
        if strip(old) != strip(cfg):
            diff = {k: (old.get(k), cfg.get(k)) for k in set(old) | set(cfg)
                    if k != "note" and old.get(k) != cfg.get(k)}
            raise ValueError(f"'{cfg['exp_id']}' already exists with a DIFFERENT config: {diff}\n"
                             f"Use a new exp_id (never overwrite an old experiment).")
    else:
        save_json(cfg, cfg_path)

    if os.path.exists(metrics_path):
        print(f"{cfg['exp_id']} already finished -> loading saved metrics (no retraining).")
        return load_json(metrics_path)

    amp = bool(cfg.get("amp", True)) and device.type == "cuda"
    model = get_model(cfg["model"], num_classes, **cfg.get("model_kwargs", {})).to(device)
    criterion = build_criterion(cfg, class_weights, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"])
                 if cfg.get("scheduler") == "cosine" else None)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    history, best_f1, best_epoch, bad, start = [], -1.0, -1, 0, 0
    if os.path.exists(last_path):
        ck = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        if scheduler is not None and ck.get("scheduler"):
            scheduler.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"])
        history, best_f1, best_epoch, bad = ck["history"], ck["best_f1"], ck["best_epoch"], ck["bad"]
        start = ck["epoch"] + 1
        print(f"Resuming {cfg['exp_id']} from epoch {start} (best F1 so far {best_f1:.4f})")

    print(f"{cfg['exp_id']} | params: {count_params(model):,} | device: {device} | amp: {amp}")
    t_start = time.time()
    for epoch in range(start, cfg["epochs"]):
        t0 = time.time()
        lr_now = optimizer.param_groups[0]["lr"]
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device, amp)
        va = evaluate(model, val_loader, device, num_classes, amp)
        if scheduler is not None:
            scheduler.step()

        row = {"epoch": epoch, "lr": lr_now, "train_loss": tr_loss, "train_acc": tr_acc,
               "val_loss": va["loss"], "val_acc": va["acc"], "val_macro_f1": va["macro_f1"]}
        for name, r in zip(class_names, va["recall"]):
            row[f"recall_{name}"] = float(r)
        history.append({k: float(v) if not isinstance(v, int) else v for k, v in row.items()})

        improved = va["macro_f1"] > best_f1
        if improved:
            best_f1, best_epoch, bad = va["macro_f1"], epoch, 0
            torch.save({"model": model.state_dict(), "epoch": epoch, "cfg": cfg}, best_path)
        else:
            bad += 1

        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict() if scheduler else None,
                    "scaler": scaler.state_dict(), "epoch": epoch, "history": history,
                    "best_f1": best_f1, "best_epoch": best_epoch, "bad": bad}, last_path)
        pd.DataFrame(history).to_csv(os.path.join(exp_dir, "history.csv"), index=False)

        print(f"ep {epoch:3d}/{cfg['epochs']-1} | {time.time()-t0:5.1f}s | lr {lr_now:.2e} | "
              f"train loss {tr_loss:.3f} acc {tr_acc:.3f} | val loss {va['loss']:.3f} "
              f"acc {va['acc']:.3f} F1 {va['macro_f1']:.3f}{'  *best*' if improved else ''}")

        if bad >= cfg["patience"]:
            print(f"Early stopping: no val-F1 improvement for {cfg['patience']} epochs.")
            break

    ck = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    va = evaluate(model, val_loader, device, num_classes, amp)
    np.save(os.path.join(exp_dir, "val_confusion_matrix.npy"), va["cm"])
    plot_confusion_matrix(va["cm"], class_names, os.path.join(exp_dir, "val_confusion_matrix.png"),
                          title=f"{cfg['exp_id']} - val (best epoch {ck['epoch']})")

    result = {
        "exp_id": cfg["exp_id"], "best_epoch": int(ck["epoch"]),
        "val_acc": va["acc"], "val_macro_f1": va["macro_f1"], "val_loss": va["loss"],
        "per_class": {n: {"recall": float(va["recall"][i]), "precision": float(va["precision"][i]),
                          "f1": float(va["f1"][i])} for i, n in enumerate(class_names)},
        "params": count_params(model),
        "train_minutes_this_session": round((time.time() - t_start) / 60, 1),
    }
    save_json(result, metrics_path)
    if changelog_path:
        append_changelog(changelog_path, cfg["exp_id"], cfg.get("note", ""), cfg, result)
    print(f"\nDone. best epoch {result['best_epoch']} | val acc {result['val_acc']:.4f} | "
          f"val macro-F1 {result['val_macro_f1']:.4f}")
    return result
