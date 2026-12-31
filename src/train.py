import json
import random
import time
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from dataset import (
    FullECGDataset,
    INV_LABEL_MAP,
    LABEL_MAP,
    build_patient_splits,
    get_transforms,
)
from models import build_model

ROOT_DIR = Path(__file__).resolve().parent.parent


def set_seed(seed: int) -> None:
    """Cố định seed cho Python, NumPy và PyTorch để đảm bảo tái lập."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _get_class_distribution(df) -> Dict[str, int]:
    """Đếm số mẫu đủ 4 lớp theo đúng thứ tự chỉ số 0..3 của LABEL_MAP."""
    counts = df["label"].value_counts().to_dict() if not df.empty else {}
    return {
        INV_LABEL_MAP[idx]: int(counts.get(idx, 0))
        for idx in range(len(LABEL_MAP))
    }


def _resolve_class_weights(
    train_df,
    class_weights: Optional[Union[Sequence[float], Dict[str, float]]],
    use_class_weights: bool,
    device: torch.device,
) -> Tuple[Optional[torch.Tensor], Optional[Dict[str, float]], str]:
    """
    Tính hoặc xác thực class_weights theo đúng thứ tự chỉ số 0..3 (NORM, ABH, MI, HMI).
    - use_class_weights=False -> tắt trọng số (CrossEntropyLoss thường).
    - class_weights != None   -> dùng trọng số truyền vào (list/tuple 4 số hoặc dict theo tên lớp).
    - class_weights == None   -> tự tính từ train_df theo công thức w_c = N / (K * N_c).
    """
    num_classes = len(LABEL_MAP)
    if not use_class_weights:
        return None, None, "disabled"

    if class_weights is not None:
        if isinstance(class_weights, dict):
            missing = [
                INV_LABEL_MAP[i]
                for i in range(num_classes)
                if INV_LABEL_MAP[i] not in class_weights
            ]
            if missing:
                raise ValueError(f"class_weights (dict) thiếu các lớp: {missing}")
            weights_list = [float(class_weights[INV_LABEL_MAP[i]]) for i in range(num_classes)]
        else:
            weights_list = [float(w) for w in class_weights]
            if len(weights_list) != num_classes:
                expected_order = [INV_LABEL_MAP[i] for i in range(num_classes)]
                raise ValueError(
                    f"class_weights phải có đúng {num_classes} phần tử theo thứ tự "
                    f"{expected_order}, nhận được {len(weights_list)}."
                )

        if any((not np.isfinite(w)) or w <= 0.0 for w in weights_list):
            raise ValueError(
                f"Mọi phần tử trong class_weights phải là số thực dương hữu hạn: {weights_list}"
            )
        source = "manual"
    else:
        counts = train_df["label"].value_counts().to_dict()
        total = len(train_df)
        weights_list = []
        for idx in range(num_classes):
            c = int(counts.get(idx, 0))
            if c == 0:
                print(
                    f"⚠️ Cảnh báo: Lớp {INV_LABEL_MAP[idx]} có 0 mẫu trong train_df; "
                    "tạm dùng mẫu số = 1 để tránh chia cho 0."
                )
            weights_list.append(float(total) / (num_classes * max(c, 1)))
        source = "auto_inverse_freq"

    weight_tensor = torch.tensor(weights_list, dtype=torch.float32, device=device)
    weight_dict = {INV_LABEL_MAP[i]: round(weights_list[i], 6) for i in range(num_classes)}
    return weight_tensor, weight_dict, source


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> Dict[str, float]:
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for batch in loader:
        images = batch["image"].to(device)
        labels = batch["label"].to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return {
        "loss": total_loss / max(total, 1),
        "acc": correct / max(total, 1),
    }


@torch.no_grad()
def evaluate_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []

    for batch in loader:
        images = batch["image"].to(device)
        labels = batch["label"].to(device)

        logits = model(images)
        loss = criterion(logits, labels)

        total_loss += loss.item() * labels.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    label_ids = list(range(len(LABEL_MAP)))
    macro_f1 = float(
        f1_score(all_labels, all_preds, labels=label_ids, average="macro", zero_division=0)
    )
    per_cls_f1 = f1_score(all_labels, all_preds, labels=label_ids, average=None, zero_division=0)
    mi_f1 = float(per_cls_f1[LABEL_MAP["MI"]])

    return {
        "loss": total_loss / max(total, 1),
        "acc": correct / max(total, 1),
        "macro_f1": macro_f1,
        "mi_f1": mi_f1,
    }


def run_train(
    model_name: str = "resnet50",
    seed: int = 42,
    epochs: int = 10,
    batch_size: int = 16,
    lr: float = 1e-4,
    weight_decay: float = 1e-2,
    img_size: int = 224,
    crop: bool = True,
    top_ratio: float = 0.12,
    bottom_ratio: float = 0.05,
    pretrained: bool = True,
    use_class_weights: bool = True,
    class_weights: Optional[Union[Sequence[float], Dict[str, float]]] = None,
    meta_csv: Optional[str] = None,
    img_root: Optional[str] = None,
) -> Path:
    if epochs <= 0:
        raise ValueError(f"epochs phải > 0, nhận được: {epochs}")

    set_seed(seed)
    mode = "crop" if crop else "raw"
    run_tag = f"{model_name}_{mode}_seed{seed}"

    meta_path = (
        Path(meta_csv)
        if meta_csv
        else ROOT_DIR / "data" / "ptb-xl-ecg-image-gmc2024" / "ptbxl_database.csv"
    )
    img_dir = Path(img_root) if img_root else ROOT_DIR / "data" / "ptb-xl-ecg-image-gmc2024"

    if not meta_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy {meta_path}. Hãy đặt dữ liệu PTB-XL vào data/ptb-xl-ecg-image-gmc2024/ trước khi train."
        )

    train_df, val_df, test_df = build_patient_splits(str(meta_path), str(img_dir))
    if train_df.empty or val_df.empty:
        raise ValueError(
            f"Tập dữ liệu train hoặc val bị rỗng (train={len(train_df)}, val={len(val_df)}). "
            "Hãy kiểm tra lại bộ dữ liệu PTB-XL."
        )

    class_distribution = {
        "train": _get_class_distribution(train_df),
        "val": _get_class_distribution(val_df),
        "test": _get_class_distribution(test_df),
    }

    print(f"[{run_tag}] Phân phối 4 lớp (patient-wise):")
    for split_name in ("train", "val", "test"):
        dist = class_distribution[split_name]
        split_total = sum(dist.values())
        dist_str = ", ".join(f"{k}={v}" for k, v in dist.items())
        print(f"  - {split_name:<5} (n={split_total}): {dist_str}")

    train_ds = FullECGDataset(
        train_df,
        crop=crop,
        top_ratio=top_ratio,
        bottom_ratio=bottom_ratio,
        transform=get_transforms(img_size=img_size, is_train=True),
    )
    val_ds = FullECGDataset(
        val_df,
        crop=crop,
        top_ratio=top_ratio,
        bottom_ratio=bottom_ratio,
        transform=get_transforms(img_size=img_size, is_train=False),
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(model_name, num_classes=4, pretrained=pretrained).to(device)

    weight_tensor, class_weights_dict, class_weights_source = _resolve_class_weights(
        train_df=train_df,
        class_weights=class_weights,
        use_class_weights=use_class_weights,
        device=device,
    )
    if class_weights_dict is not None:
        w_str = ", ".join(f"{k}={v:.4f}" for k, v in class_weights_dict.items())
        print(f"[{run_tag}] Class weights ({class_weights_source}): {w_str}")
    else:
        print(f"[{run_tag}] Class weights: None (unweighted CrossEntropyLoss)")

    criterion = nn.CrossEntropyLoss(weight=weight_tensor)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    ckpt_dir = ROOT_DIR / "outputs" / "checkpoints"
    metrics_dir = ROOT_DIR / "outputs" / "metrics"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    best_val_macro_f1 = -1.0
    best_val_acc = -1.0
    best_ckpt = ckpt_dir / f"{run_tag}_best.pth"
    history = []

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        tr = train_one_epoch(model, train_loader, criterion, optimizer, device)
        va = evaluate_epoch(model, val_loader, criterion, device)
        scheduler.step()

        row = {
            "epoch": epoch,
            "train_loss": round(tr["loss"], 4),
            "train_acc": round(tr["acc"], 4),
            "val_loss": round(va["loss"], 4),
            "val_acc": round(va["acc"], 4),
            "val_macro_f1": round(va["macro_f1"], 4),
            "val_mi_f1": round(va["mi_f1"], 4),
            "lr": optimizer.param_groups[0]["lr"],
            "sec": round(time.time() - t0, 2),
        }
        history.append(row)
        print(
            f"[{run_tag} | Epoch {epoch:02d}/{epochs:02d}] "
            f"train_loss={row['train_loss']:.4f} acc={row['train_acc']:.4f} | "
            f"val_loss={row['val_loss']:.4f} acc={row['val_acc']:.4f} "
            f"macro_f1={row['val_macro_f1']:.4f} mi_f1={row['val_mi_f1']:.4f}"
        )

        is_better = (va["macro_f1"] > best_val_macro_f1) or (
            va["macro_f1"] == best_val_macro_f1 and va["acc"] > best_val_acc
        )
        if is_better:
            best_val_macro_f1 = va["macro_f1"]
            best_val_acc = va["acc"]
            torch.save(
                {
                    "model_name": model_name,
                    "mode": mode,
                    "crop": crop,
                    "top_ratio": top_ratio,
                    "bottom_ratio": bottom_ratio,
                    "seed": seed,
                    "img_size": img_size,
                    "epoch": epoch,
                    "selection_metric": "val_macro_f1",
                    "val_macro_f1": best_val_macro_f1,
                    "val_acc": best_val_acc,
                    "use_class_weights": use_class_weights,
                    "class_weights_source": class_weights_source,
                    "class_weights": class_weights_dict,
                    "class_distribution": class_distribution,
                    "model_state": model.state_dict(),
                },
                best_ckpt,
            )

    log_path = metrics_dir / f"train_{run_tag}.json"
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "model": model_name,
                "mode": mode,
                "crop": crop,
                "top_ratio": top_ratio,
                "bottom_ratio": bottom_ratio,
                "seed": seed,
                "img_size": img_size,
                "selection_metric": "val_macro_f1",
                "use_class_weights": use_class_weights,
                "class_weights_source": class_weights_source,
                "class_weights": class_weights_dict,
                "class_distribution": class_distribution,
                "best_val_macro_f1": best_val_macro_f1,
                "best_val_acc": best_val_acc,
                "history": history,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    print(
        f"✅ Lưu best checkpoint: {best_ckpt} "
        f"(val_macro_f1={best_val_macro_f1:.4f}, val_acc={best_val_acc:.4f})"
    )
    return best_ckpt


if __name__ == "__main__":
    run_train(model_name="resnet50", seed=42, epochs=2, batch_size=8, pretrained=False)