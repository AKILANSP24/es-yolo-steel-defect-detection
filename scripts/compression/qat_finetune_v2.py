"""
Compression Arm 2 (v2): Quantization-Aware Fine-tuning - Improved.
Adds EMA weight smoothing, cosine LR schedule with warmup, and a longer
calibration window.
"""

import copy
import math
from pathlib import Path
import torch
import torch.ao.quantization as tq
import torch.nn as nn
import yaml
from ultralytics import YOLO
from ultralytics.data.build import build_dataloader, build_yolo_dataset
from ultralytics.utils import DEFAULT_CFG

REPO_ROOT = Path(__file__).resolve().parents[2]


class SimpleEMA:
    """Exponential Moving Average of model weights - smooths out SGD noise.
    Tracks both trainable parameters AND BatchNorm running statistics (buffers),
    since both must stay synchronized."""
    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.shadow = {}
        for name, p in model.named_parameters():
            self.shadow[name] = p.detach().clone()
        for name, b in model.named_buffers():
            if "running_mean" in name or "running_var" in name:
                self.shadow[name] = b.detach().clone()

    def update(self, model):
        with torch.no_grad():
            state = dict(model.named_parameters())
            state.update(dict(model.named_buffers()))
            for name in self.shadow:
                if name in state and self.shadow[name].shape == state[name].shape:
                    self.shadow[name].mul_(self.decay).add_(state[name].detach(), alpha=1 - self.decay)

    def state_dict(self):
        return self.shadow


def main():
    WEIGHT_PATH = REPO_ROOT / "weights" / "baseline_yolov8n.pt"
    assert WEIGHT_PATH.exists(), f"Not found: {WEIGHT_PATH}"

    yolo = YOLO(str(WEIGHT_PATH))
    net = yolo.model
    net = net.float()
    for p in net.parameters():
        p.requires_grad = True
    net.train()

    qconfig = tq.get_default_qat_qconfig("fbgemm")
    for name, module in net.named_modules():
        if isinstance(module, nn.Conv2d):
            is_head = "model.22" in name
            is_sppf = "model.9" in name
            is_c2f_internal = ".m." in name
            module.qconfig = None if (is_head or is_sppf or is_c2f_internal) else qconfig
        else:
            module.qconfig = None

    tq.prepare_qat(net, inplace=True)
    print("QAT preparation complete (head/SPPF/C2f-internals excluded).")

    net = net.cuda()
    net.args = copy.copy(DEFAULT_CFG)

    data_yaml = REPO_ROOT / "configs" / "data.yaml"
    cfg = copy.copy(DEFAULT_CFG)
    cfg.data = str(data_yaml)
    cfg.imgsz = 640
    cfg.batch = 16

    with open(data_yaml) as f:
        data_dict = yaml.safe_load(f)
    data_root = Path(data_dict["path"])
    if not data_root.is_absolute():
        data_root = REPO_ROOT / data_root
    train_path = str(data_root / data_dict["train"])

    dataset = build_yolo_dataset(cfg, train_path, batch=16, data=data_dict, mode="train")
    train_loader = build_dataloader(dataset, batch=16, workers=4, shuffle=True)

    EPOCHS = 30
    OBSERVER_FREEZE_EPOCH = 8
    WARMUP_EPOCHS = 3
    BASE_LR = 1e-4

    optimizer = torch.optim.SGD(net.parameters(), lr=BASE_LR, momentum=0.937, weight_decay=0.0005)

    steps_per_epoch = len(train_loader)
    total_steps = EPOCHS * steps_per_epoch
    warmup_steps = WARMUP_EPOCHS * steps_per_epoch

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    ema = SimpleEMA(net, decay=0.999)

    print(f"\nStarting improved QAT fine-tuning: {EPOCHS} epochs, "
          f"observer freeze at epoch {OBSERVER_FREEZE_EPOCH}, "
          f"{WARMUP_EPOCHS}-epoch warmup, cosine LR decay, EMA enabled.")

    for epoch in range(EPOCHS):
        if epoch == OBSERVER_FREEZE_EPOCH:
            net.apply(tq.disable_observer)
            print(f"--- Observers frozen at epoch {epoch+1} ---")

        net.train()
        epoch_loss = 0.0
        n_batches = 0
        for batch in train_loader:
            batch["img"] = batch["img"].cuda().float() / 255.0
            batch["cls"] = batch["cls"].cuda()
            batch["bboxes"] = batch["bboxes"].cuda()
            batch["batch_idx"] = batch["batch_idx"].cuda()

            optimizer.zero_grad()
            loss, _ = net.loss(batch)
            loss = loss.sum()
            loss.backward()
            optimizer.step()
            scheduler.step()
            ema.update(net)

            epoch_loss += loss.item()
            n_batches += 1

        current_lr = optimizer.param_groups[0]["lr"]
        print(f"Epoch {epoch+1}/{EPOCHS} - avg loss: {epoch_loss/n_batches:.4f} - lr: {current_lr:.6f}")

    # --- Build fresh model, load EMA (smoothed) weights instead of raw final weights ---
    net.eval()

    fresh_yolo = YOLO(str(WEIGHT_PATH))
    fresh_net = fresh_yolo.model.float()

    ema_state = ema.state_dict()
    fresh_state = fresh_net.state_dict()

    matched = {k: v for k, v in ema_state.items() if k in fresh_state and fresh_state[k].shape == v.shape}
    missing = set(fresh_state.keys()) - set(matched.keys())
    print(f"\nCopied {len(matched)}/{len(fresh_state)} EMA-smoothed parameters.")
    if missing:
        print(f"Note: {len(missing)} parameters kept at baseline values - expected.")

    fresh_state.update(matched)
    fresh_net.load_state_dict(fresh_state)

    save_dir = REPO_ROOT / "runs" / "compression_bench" / "qat_finetuned_v3"
    print(f"\nAttempting to save to: {save_dir}")
    save_dir.mkdir(parents=True, exist_ok=True)
    save_path = save_dir / "qat_finetuned_v2.pt"

    ckpt = {
        "model": fresh_net,
        "train_args": fresh_yolo.ckpt.get("train_args", {}) if fresh_yolo.ckpt else {},
        "epoch": -1,
    }

    torch.save(ckpt, save_path)
    if save_path.exists():
        size_kb = save_path.stat().st_size / 1024
        print(f"VERIFIED: file exists at {save_path} ({size_kb:.1f} KB)")
    else:
        print(f"FAILED: file does NOT exist at {save_path}")

    print("\nNext: run this checkpoint through scripts/compression/ptq_quantize.py.")


if __name__ == "__main__":
    main()
