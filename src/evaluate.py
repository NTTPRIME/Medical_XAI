import json
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader

from dataset import (
    FullECGDataset,
    INV_LABEL_MAP,
    SampleECGDataset,
    build_patient_splits,
    get_transforms,
)
from models import build_model

ROOT_DIR = Path(__file__).resolve().parent.parent
LABELS = [0, 1, 2, 3]
TARGET_NAMES = [INV_LABEL_MAP[i] for i in LABELS]


def _load_checkpoint_safely(ckpt_file: Path, device: torch.device) -> Dict:
    """Nạp checkpoint an toàn và kiểm tra key model_state."""
    try:
        checkpoint = torch.load(ckpt_file, map_location=device, weights_only=True)
    except TypeError:
        checkpoint = torch.load(ckpt_file, map_location=device)

    if not isinstance(checkpoint, dict):
        raise ValueError(f"Checkpoint không hợp lệ (không phải dict): {ckpt_file}")

    if "model_state" in checkpoint:
        return checkpoint["model_state"]

    # Fallback nếu file chỉ lưu trực tiếp state_dict
    if all(isinstance(v, torch.Tensor) for v in checkpoint.values()):
        return checkpoint

    raise KeyError(f"Checkpoint thiếu key 'model_state': {ckpt_file}")


def _normalize_probabilities(y_probs: np.ndarray) -> np.ndarray:
    """Chuẩn hóa mảng xác suất sang float64 có tổng mỗi hàng đúng bằng 1.0 cho sklearn."""
    probs = np.asarray(y_probs, dtype=np.float64)
    if probs.ndim != 2 or probs.shape[1] != len(LABELS):
        raise ValueError(
            f"y_probs phải có shape (N, {len(LABELS)}), nhận được: {probs.shape}"
        )
    probs = np.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0)
    probs = np.clip(probs, 0.0, None)
    row_sums = probs.sum(axis=1, keepdims=True)
    return np.divide(
        probs,
        row_sums,
        out=np.full_like(probs, 1.0 / len(LABELS)),
        where=row_sums > 0.0,
    )


def _compute_metrics(
    y_true: List[int],
    y_pred: List[int],
    y_probs: Optional[np.ndarray] = None,
) -> Dict:
    if not y_true or not y_pred:
        raise ValueError("Tập đánh giá rỗng, không thể tính các chỉ số metric.")
    if len(y_true) != len(y_pred):
        raise ValueError(f"Độ dài y_true ({len(y_true)}) != y_pred ({len(y_pred)}).")

    y_true_arr = np.asarray(y_true, dtype=np.int64)
    prec_cls = precision_score(y_true, y_pred, labels=LABELS, average=None, zero_division=0)
    rec_cls = recall_score(y_true, y_pred, labels=LABELS, average=None, zero_division=0)
    f1_cls = f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)
    f1_per_cls = f1_score(y_true, y_pred, labels=LABELS, average=None, zero_division=0)

    roc_auc_macro_ovr: Optional[float] = None
    per_class_auc: Dict[int, Optional[float]] = {lbl: None for lbl in LABELS}
    present_classes = set(y_true_arr.tolist())
    missing_classes = [INV_LABEL_MAP[lbl] for lbl in LABELS if lbl not in present_classes]

    if y_probs is not None:
        if len(y_probs) != len(y_true):
            raise ValueError(
                f"Độ dài y_probs ({len(y_probs)}) != y_true ({len(y_true)})."
            )
        probs_norm = _normalize_probabilities(y_probs)

        # Tính ROC-AUC OvR cho từng lớp nếu lớp đó có cả mẫu dương và mẫu âm
        for lbl in LABELS:
            y_bin = (y_true_arr == lbl).astype(np.int64)
            if 0 < int(y_bin.sum()) < len(y_bin):
                per_class_auc[lbl] = float(roc_auc_score(y_bin, probs_norm[:, lbl]))

        # Chỉ tính Macro ROC-AUC (OvR) khi đủ toàn bộ 4 lớp trong y_true
        if not missing_classes:
            roc_auc_macro_ovr = float(
                roc_auc_score(
                    y_true_arr,
                    probs_norm,
                    labels=LABELS,
                    multi_class="ovr",
                    average="macro",
                )
            )

    per_class = {
        TARGET_NAMES[i]: {
            "precision": float(prec_cls[i]),
            "recall": float(rec_cls[i]),
            "f1": float(f1_per_cls[i]),
            "roc_auc_ovr": per_class_auc[LABELS[i]],
        }
        for i in range(len(LABELS))
    }

    cm = confusion_matrix(y_true, y_pred, labels=LABELS)

    return {
        "num_samples": len(y_true),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_cls),
        "precision_macro": float(
            precision_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)
        ),
        "roc_auc_macro_ovr": roc_auc_macro_ovr,
        "roc_auc_missing_classes": missing_classes,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def _save_confusion_matrix(cm: np.ndarray, out_png: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(TARGET_NAMES)))
    ax.set_yticks(range(len(TARGET_NAMES)))
    ax.set_xticklabels(TARGET_NAMES)
    ax.set_yticklabels(TARGET_NAMES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)

    thresh = cm.max() / 2.0 if cm.size else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm[i, j] > thresh else "black"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color)

    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def run_eval(
    model_name: str = "resnet50",
    seed: int = 42,
    batch_size: int = 16,
    img_size: int = 224,
    crop: bool = True,
    top_ratio: float = 0.12,
    bottom_ratio: float = 0.05,
    ckpt_path: Optional[str] = None,
    meta_csv: Optional[str] = None,
    img_root: Optional[str] = None,
) -> Dict:
    mode = "crop" if crop else "raw"
    run_tag = f"{model_name}_{mode}_seed{seed}"

    ckpt_file = (
        Path(ckpt_path)
        if ckpt_path
        else ROOT_DIR / "outputs" / "checkpoints" / f"{run_tag}_best.pth"
    )
    if not ckpt_file.exists():
        raise FileNotFoundError(f"Không tìm thấy checkpoint: {ckpt_file}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state_dict = _load_checkpoint_safely(ckpt_file, device)
    model = build_model(model_name, num_classes=4, pretrained=False).to(device)
    model.load_state_dict(state_dict)
    model.eval()

    metrics_dir = ROOT_DIR / "outputs" / "metrics"
    figures_dir = ROOT_DIR / "outputs" / "figures"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Đánh giá trên 16 ảnh sample_set/
    sample_ds = SampleECGDataset(
        manifest_csv=str(ROOT_DIR / "sample_set" / "sample_manifest.csv"),
        sample_root=str(ROOT_DIR / "sample_set"),
        crop=crop,
        top_ratio=top_ratio,
        bottom_ratio=bottom_ratio,
        transform=get_transforms(img_size=img_size, is_train=False),
    )
    if len(sample_ds) == 0:
        raise ValueError("sample_set rỗng, không thể đánh giá.")

    sample_loader = DataLoader(sample_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    s_true, s_pred, s_ids = [], [], []
    s_prob_batches: List[np.ndarray] = []
    for batch in sample_loader:
        logits = model(batch["image"].to(device))
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        preds = probs.argmax(axis=1).tolist()
        s_prob_batches.append(probs)
        s_pred.extend(preds)
        s_true.extend(batch["label"].numpy().tolist())
        s_ids.extend(list(batch["sample_id"]))

    s_probs = np.concatenate(s_prob_batches, axis=0)
    sample_report = _compute_metrics(s_true, s_pred, y_probs=s_probs)
    sample_report["predictions"] = [
        {
            "sample_id": sid,
            "true": INV_LABEL_MAP[t],
            "pred": INV_LABEL_MAP[p],
            "confidence": round(float(prob_row[p]), 6),
            "probs": {
                INV_LABEL_MAP[c]: round(float(prob_row[c]), 6)
                for c in LABELS
            },
        }
        for sid, t, p, prob_row in zip(s_ids, s_true, s_pred, s_probs)
    ]

    cm_sample = np.asarray(sample_report["confusion_matrix"], dtype=np.int64)
    sample_cm_png = figures_dir / f"confusion_matrix_{run_tag}_sample_set.png"
    _save_confusion_matrix(
        cm_sample,
        sample_cm_png,
        f"Confusion Matrix (sample_set) - {run_tag}",
    )

    sample_probs_npz = metrics_dir / f"probs_{run_tag}_sample_set.npz"
    np.savez_compressed(
        sample_probs_npz,
        sample_id=np.asarray(s_ids),
        y_true=np.asarray(s_true, dtype=np.int64),
        y_pred=np.asarray(s_pred, dtype=np.int64),
        y_probs=s_probs.astype(np.float32),
        labels=np.asarray(TARGET_NAMES),
    )

    # 2. Đánh giá trên tập test (nếu đã có đủ metadata & ảnh PTB-XL)
    meta_path = (
        Path(meta_csv)
        if meta_csv
        else ROOT_DIR / "data" / "ptb-xl-ecg-image-gmc2024" / "ptbxl_database.csv"
    )
    img_dir = (
        Path(img_root)
        if img_root
        else ROOT_DIR / "data" / "ptb-xl-ecg-image-gmc2024"
    )

    test_report: Optional[Dict] = None
    test_cm_png: Optional[Path] = None
    test_probs_npz: Optional[Path] = None
    test_skip_reason: Optional[str] = None

    if not meta_path.exists():
        test_skip_reason = f"Không tìm thấy metadata PTB-XL: {meta_path}"
    else:
        test_df = None
        try:
            _, _, test_df = build_patient_splits(str(meta_path), str(img_dir))
        except (ValueError, FileNotFoundError) as exc:
            test_skip_reason = f"Không thể nạp tập test PTB-XL: {exc}"
            print(
                f"⚠️ Cảnh báo: {test_skip_reason}; "
                "bỏ qua tập test và vẫn lưu kết quả sample_set."
            )

        if test_df is not None:
            if test_df.empty:
                test_skip_reason = "Tập test PTB-XL (strat_fold=10) rỗng."
                print(f"⚠️ Cảnh báo: {test_skip_reason} Bỏ qua bước đánh giá tập test.")
            else:
                test_ds = FullECGDataset(
                    test_df,
                    crop=crop,
                    top_ratio=top_ratio,
                    bottom_ratio=bottom_ratio,
                    transform=get_transforms(img_size=img_size, is_train=False),
                )
                test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)
                t_true, t_pred, t_ecg_ids = [], [], []
                t_prob_batches: List[np.ndarray] = []
                for batch in test_loader:
                    logits = model(batch["image"].to(device))
                    probs = torch.softmax(logits, dim=1).cpu().numpy()
                    t_prob_batches.append(probs)
                    t_pred.extend(probs.argmax(axis=1).tolist())
                    t_true.extend(batch["label"].numpy().tolist())
                    t_ecg_ids.extend(batch["ecg_id"].numpy().tolist())

                t_probs = np.concatenate(t_prob_batches, axis=0)
                test_report = _compute_metrics(t_true, t_pred, y_probs=t_probs)

                cm_test = np.asarray(test_report["confusion_matrix"], dtype=np.int64)
                test_cm_png = figures_dir / f"confusion_matrix_{run_tag}_test.png"
                _save_confusion_matrix(
                    cm_test,
                    test_cm_png,
                    f"Confusion Matrix (test) - {run_tag}",
                )

                test_probs_npz = metrics_dir / f"probs_{run_tag}_test.npz"
                np.savez_compressed(
                    test_probs_npz,
                    ecg_id=np.asarray(t_ecg_ids, dtype=np.int64),
                    y_true=np.asarray(t_true, dtype=np.int64),
                    y_pred=np.asarray(t_pred, dtype=np.int64),
                    y_probs=t_probs.astype(np.float32),
                    labels=np.asarray(TARGET_NAMES),
                )

    payload = {
        "model": model_name,
        "mode": mode,
        "run_tag": run_tag,
        "seed": seed,
        "checkpoint": str(ckpt_file),
        "crop": crop,
        "top_ratio": top_ratio,
        "bottom_ratio": bottom_ratio,
        "test_skip_reason": test_skip_reason,
        "artifacts": {
            "confusion_matrix_sample_set": str(sample_cm_png),
            "confusion_matrix_test": str(test_cm_png) if test_cm_png else None,
            "probs_sample_set": str(sample_probs_npz),
            "probs_test": str(test_probs_npz) if test_probs_npz else None,
        },
        "sample_set": sample_report,
        "test": test_report,
    }

    out_json = metrics_dir / f"eval_{run_tag}.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    saved_figs = [str(sample_cm_png)] + ([str(test_cm_png)] if test_cm_png else [])
    print(f"✅ Lưu {out_json} và {', '.join(saved_figs)} (300 DPI)")
    return payload


if __name__ == "__main__":
    ckpt = ROOT_DIR / "outputs" / "checkpoints" / "resnet50_crop_seed42_best.pth"
    if ckpt.exists():
        run_eval(model_name="resnet50", seed=42, crop=True)
    else:
        print(f"Chưa có checkpoint {ckpt}. Hãy chạy train trước rồi gọi run_eval().")