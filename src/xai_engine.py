import csv
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from dataset import INV_LABEL_MAP, SampleECGDataset, get_transforms
from models import build_model

ROOT_DIR = Path(__file__).resolve().parent.parent
ECG15_AUDIT_NOTE = "source_record_id=18644; header_ref=12-Lead 1 (giu nguyen ID goc)"
TRANSFORMER_KEYWORDS = ("swin", "vit")
DEFAULT_IG_STEPS = 16
DEFAULT_AUC_STEPS = 8
BASELINE_MODE = "zeros"
OVERLAY_CLASS_ORDER = ("NORM", "ABH", "MI", "HMI")


def _trapz(y: List[float], dx: float) -> float:
    """Tương thích cả NumPy >= 2.0 (np.trapezoid) và NumPy cũ (np.trapz)."""
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y, dx=dx))
    return float(np.trapz(y, dx=dx))


def _is_transformer(model_name: str) -> bool:
    key = model_name.lower()
    return any(k in key for k in TRANSFORMER_KEYWORDS)


def _load_checkpoint_safely(ckpt_file: Path, device: torch.device) -> Dict:
    try:
        ckpt = torch.load(ckpt_file, map_location=device, weights_only=True)
    except TypeError:
        ckpt = torch.load(ckpt_file, map_location=device)

    if isinstance(ckpt, dict) and "model_state" in ckpt:
        return ckpt["model_state"]
    if isinstance(ckpt, dict) and all(isinstance(v, torch.Tensor) for v in ckpt.values()):
        return ckpt
    raise KeyError(f"Checkpoint không hợp lệ hoặc thiếu 'model_state': {ckpt_file}")


def _find_cnn_target_layer(model: nn.Module, model_name: str) -> Optional[nn.Module]:
    """Tìm tầng Conv2d cuối cùng cho nhóm CNN (không áp dụng cho Transformer)."""
    if _is_transformer(model_name):
        return None

    key = model_name.lower()
    if "resnet" in key and hasattr(model, "layer4"):
        return model.layer4[-1]
    if "densenet" in key and hasattr(model, "features"):
        return model.features[-1]
    if "efficientnet" in key and hasattr(model, "conv_head"):
        return model.conv_head

    conv_layers = [m for m in model.modules() if isinstance(m, nn.Conv2d)]
    return conv_layers[-1] if conv_layers else None


def _normalize_map(arr: np.ndarray) -> np.ndarray:
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    mn, mx = float(arr.min()), float(arr.max())
    if mx > mn:
        return ((arr - mn) / (mx - mn)).astype(np.float32)
    return np.zeros_like(arr, dtype=np.float32)


def _denormalize_img(tensor_img: torch.Tensor) -> np.ndarray:
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
    img = np.clip(tensor_img.cpu().numpy() * std + mean, 0.0, 1.0)
    return np.transpose(img, (1, 2, 0))


def compute_input_gradient_saliency(
    model: nn.Module,
    image: torch.Tensor,
    target_class: int,
) -> np.ndarray:
    """Nhánh Input*Gradient Saliency cho Transformer (Swin / ViT)."""
    model.zero_grad(set_to_none=True)
    x = image.unsqueeze(0).clone().detach().requires_grad_(True)
    logits = model(x)
    logits[0, target_class].backward()
    sal = (x.grad.detach() * x.detach()).abs().max(dim=1)[0].squeeze(0).cpu().numpy()
    return _normalize_map(sal)


def compute_gradcam_plusplus(
    model: nn.Module,
    image: torch.Tensor,
    target_class: int,
    target_layer: Optional[nn.Module],
) -> np.ndarray:
    """Tính Grad-CAM++ ổn định số học (không dùng score.exp() * grad)."""
    if target_layer is None:
        return compute_input_gradient_saliency(model, image, target_class)

    model.zero_grad(set_to_none=True)
    x = image.unsqueeze(0).clone().detach().requires_grad_(True)

    activations: List[torch.Tensor] = []
    gradients: List[torch.Tensor] = []

    h1 = target_layer.register_forward_hook(lambda _, __, out: activations.append(out))
    h2 = target_layer.register_full_backward_hook(lambda _, __, g_out: gradients.append(g_out[0]))

    try:
        logits = model(x)
        score = logits[0, target_class]
        score.backward()

        act = activations[-1]       # (1, C, H', W')
        grad = gradients[-1]        # (1, C, H', W')
        grad_2 = grad.pow(2)
        grad_3 = grad.pow(3)

        sum_act = act.sum(dim=(2, 3), keepdim=True)
        denom = 2.0 * grad_2 + sum_act * grad_3
        alpha = torch.where(denom != 0, grad_2 / (denom + 1e-8), torch.zeros_like(denom))

        weights = (alpha * F.relu(grad)).sum(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * act).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=image.shape[1:], mode="bilinear", align_corners=False)
        return _normalize_map(cam.squeeze().detach().cpu().numpy())
    finally:
        h1.remove()
        h2.remove()


def compute_layercam(
    model: nn.Module,
    image: torch.Tensor,
    target_class: int,
    target_layer: Optional[nn.Module],
) -> np.ndarray:
    """Tính LayerCAM cho CNN (không dùng trực tiếp cho Transformer)."""
    if target_layer is None:
        return compute_input_gradient_saliency(model, image, target_class)

    model.zero_grad(set_to_none=True)
    x = image.unsqueeze(0).clone().detach().requires_grad_(True)

    activations: List[torch.Tensor] = []
    gradients: List[torch.Tensor] = []

    h1 = target_layer.register_forward_hook(lambda _, __, out: activations.append(out))
    h2 = target_layer.register_full_backward_hook(lambda _, __, g_out: gradients.append(g_out[0]))

    try:
        logits = model(x)
        logits[0, target_class].backward()

        act = activations[-1]
        grad = gradients[-1]
        cam = F.relu(F.relu(grad) * act).sum(dim=1, keepdim=True)
        cam = F.interpolate(cam, size=image.shape[1:], mode="bilinear", align_corners=False)
        return _normalize_map(cam.squeeze().detach().cpu().numpy())
    finally:
        h1.remove()
        h2.remove()


def compute_integrated_gradients(
    model: nn.Module,
    image: torch.Tensor,
    target_class: int,
    steps: int = DEFAULT_IG_STEPS,
) -> np.ndarray:
    """Integrated Gradients thật (áp dụng thống nhất cho cả CNN và Transformer)."""
    if steps <= 0:
        raise ValueError(f"steps của Integrated Gradients phải > 0, nhận được: {steps}")

    baseline = torch.zeros_like(image)
    alphas = torch.linspace(0.0, 1.0, steps, device=image.device)
    total_grad = torch.zeros_like(image)

    for alpha in alphas:
        scaled = (baseline + alpha * (image - baseline)).unsqueeze(0).detach().requires_grad_(True)
        model.zero_grad(set_to_none=True)
        logits = model(scaled)
        logits[0, target_class].backward()
        total_grad += scaled.grad.detach().squeeze(0)

    avg_grad = total_grad / steps
    ig = ((image - baseline) * avg_grad).abs().max(dim=0)[0].cpu().numpy()
    return _normalize_map(ig)


def compute_insertion_deletion_auc(
    model: nn.Module,
    image: torch.Tensor,
    heatmap: np.ndarray,
    target_class: int,
    steps: int = DEFAULT_AUC_STEPS,
    return_curves: bool = False,
) -> Union[Tuple[float, float], Tuple[float, float, List[float], List[float]]]:
    """
    Tính Insertion / Deletion AUC trên miền [0, 1] gồm (steps + 1) điểm (k=0..steps):
    - k=0: ins_img = baseline (zeros), del_img = image gốc.
    - k=1..steps: lần lượt chèn/xóa từng chunk pixel quan trọng nhất theo heatmap.
    Trả về thêm (ins_probs, del_probs) khi return_curves=True để kiểm toán đường cong.
    """
    if steps <= 0:
        raise ValueError(f"steps của Insertion/Deletion AUC phải > 0, nhận được: {steps}")

    model.eval()
    h, w = heatmap.shape
    order = np.argsort(-heatmap.reshape(-1))
    chunks = np.array_split(order, steps)

    baseline = torch.zeros_like(image)
    ins_img = baseline.clone()
    del_img = image.clone()

    ins_probs: List[float] = []
    del_probs: List[float] = []
    with torch.no_grad():
        # Điểm gốc t = 0.0 (trước khi chèn/xóa pixel nào) để tích phân đủ [0, 1]
        ins_probs.append(float(torch.softmax(model(ins_img.unsqueeze(0)), dim=1)[0, target_class]))
        del_probs.append(float(torch.softmax(model(del_img.unsqueeze(0)), dim=1)[0, target_class]))

        for k in range(steps):
            idx = chunks[k]
            ys, xs = idx // w, idx % w
            ins_img[:, ys, xs] = image[:, ys, xs]
            del_img[:, ys, xs] = baseline[:, ys, xs]

            ins_probs.append(float(torch.softmax(model(ins_img.unsqueeze(0)), dim=1)[0, target_class]))
            del_probs.append(float(torch.softmax(model(del_img.unsqueeze(0)), dim=1)[0, target_class]))

    dx = 1.0 / steps
    ins_auc = _trapz(ins_probs, dx=dx)
    del_auc = _trapz(del_probs, dx=dx)
    if return_curves:
        return ins_auc, del_auc, ins_probs, del_probs
    return ins_auc, del_auc


def _round_curve(probs: List[float], digits: int = 4) -> List[float]:
    return [round(float(p), digits) for p in probs]


def _save_ab_comparison(rows: List[Dict], out_png: Path, title_tag: str) -> None:
    if not rows:
        return
    labels = [f"{r['sample_id']}\n({r['ab_focus']})" for r in rows]
    raw_conf = [r["prob_raw"] for r in rows]
    crop_conf = [r["prob_crop"] for r in rows]

    x = np.arange(len(labels))
    width = 0.36

    fig, ax = plt.subplots(figsize=(max(7, len(labels) * 1.4), 4.8))
    ax.bar(x - width / 2, raw_conf, width, label="Raw (chưa cắt)")
    ax.bar(x + width / 2, crop_conf, width, label="Cropped (cắt header/footer)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Xác suất lớp dự đoán")
    ax.set_title(f"Kiểm thử A/B trước & sau cắt header/footer - {title_tag}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _save_xai_overlay(
    panels: List[Tuple[str, np.ndarray, List[np.ndarray]]],
    out_png: Path,
    title_tag: str,
    col_names: List[str],
) -> None:
    if not panels:
        return
    n = len(panels)
    num_cols = len(col_names)
    fig, axes = plt.subplots(n, num_cols, figsize=(3.3 * num_cols, 3.2 * n))
    if n == 1:
        axes = np.expand_dims(axes, axis=0)

    for r_idx, (title, base_img, heatmaps) in enumerate(panels):
        imgs = [base_img] + heatmaps
        for c_idx, data in enumerate(imgs):
            ax = axes[r_idx, c_idx]
            if c_idx == 0:
                ax.imshow(data)
            else:
                ax.imshow(base_img)
                ax.imshow(data, cmap="jet", alpha=0.45)
            if r_idx == 0:
                ax.set_title(col_names[c_idx])
            if c_idx == 0:
                ax.set_ylabel(title, fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle(f"XAI Overlay - {title_tag}", y=1.01)
    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_xai(
    model_name: str = "resnet50",
    seed: int = 42,
    img_size: int = 224,
    crop: bool = True,
    top_ratio: float = 0.12,
    bottom_ratio: float = 0.05,
    ckpt_path: Optional[str] = None,
    sample_ids: Optional[List[str]] = None,
    ig_steps: int = DEFAULT_IG_STEPS,
    auc_steps: int = DEFAULT_AUC_STEPS,
    auc_input_mode: Optional[str] = None,
) -> Dict:
    if ig_steps <= 0:
        raise ValueError(f"ig_steps phải > 0 (khuyến nghị 16–32), nhận được: {ig_steps}")
    if auc_steps <= 0:
        raise ValueError(f"auc_steps phải > 0, nhận được: {auc_steps}")

    mode = "crop" if crop else "raw"
    resolved_auc_mode = (auc_input_mode if auc_input_mode is not None else mode).strip().lower()
    if resolved_auc_mode not in ("raw", "crop"):
        raise ValueError(
            f"auc_input_mode chỉ nhận 'raw' hoặc 'crop', nhận được: {auc_input_mode!r}"
        )

    run_tag = f"{model_name}_{mode}_seed{seed}"
    file_tag = run_tag if resolved_auc_mode == mode else f"{run_tag}_auc{resolved_auc_mode}"
    manifest_csv = ROOT_DIR / "sample_set" / "sample_manifest.csv"
    sample_root = ROOT_DIR / "sample_set"

    ds_raw = SampleECGDataset(
        manifest_csv=str(manifest_csv),
        sample_root=str(sample_root),
        crop=False,
        top_ratio=top_ratio,
        bottom_ratio=bottom_ratio,
        transform=get_transforms(img_size=img_size, is_train=False),
    )
    ds_crop = SampleECGDataset(
        manifest_csv=str(manifest_csv),
        sample_root=str(sample_root),
        crop=True,
        top_ratio=top_ratio,
        bottom_ratio=bottom_ratio,
        transform=get_transforms(img_size=img_size, is_train=False),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(model_name, num_classes=4, pretrained=False).to(device)

    ckpt_file = (
        Path(ckpt_path)
        if ckpt_path
        else ROOT_DIR / "outputs" / "checkpoints" / f"{run_tag}_best.pth"
    )

    if ckpt_file.exists():
        state_dict = _load_checkpoint_safely(ckpt_file, device)
        model.load_state_dict(state_dict)
        ckpt_used = str(ckpt_file)
        weight_source = "checkpoint"
    else:
        ckpt_used = "untrained_init"
        weight_source = "untrained_init"
        print(
            f"⚠️ CẢNH BÁO: Không tìm thấy checkpoint '{ckpt_file}'. "
            f"Đang chạy smoke test với trọng số khởi tạo ngẫu nhiên (untrained_init) "
            f"và lưu tách riêng theo tag '{file_tag}' vào outputs/*/smoke_untrained/{model_name}/."
        )

    model.eval()
    is_vit = _is_transformer(model_name)
    target_layer = _find_cnn_target_layer(model, model_name)

    if is_vit:
        xai_family = "transformer_gradient_ig"
        primary_method_name = "Input*Grad"
        col_names = ["Ảnh đầu vào", "Input*Grad Saliency", "Integrated Gradients"]
    else:
        xai_family = "cnn_conv_cam_ig"
        primary_method_name = "Grad-CAM++"
        col_names = ["Ảnh đầu vào", "Grad-CAM++", "LayerCAM", "Integrated Gradients"]

    print(
        f"[XAI] Config: run_tag={run_tag} | file_tag={file_tag} | "
        f"auc_input_mode={resolved_auc_mode} | overlay_input_mode={resolved_auc_mode} | "
        f"ig_steps={ig_steps} | auc_steps={auc_steps} | baseline={BASELINE_MODE}",
        flush=True,
    )

    focus_ids = set(sample_ids or ["ECG_08", "ECG_15"])
    ab_rows: List[Dict] = []
    auc_rows: List[Dict] = []
    auc_curves_rows: List[Dict] = []
    overlay_by_class: Dict[str, Tuple[str, np.ndarray, List[np.ndarray]]] = {}

    for i in range(len(ds_raw)):
        raw_item = ds_raw[i]
        sid = str(raw_item["sample_id"])
        ab_focus = str(raw_item["ab_focus"])
        quality_group = str(raw_item["quality_group"])

        if sid not in focus_ids and "baseline_drift" not in ab_focus and quality_group != "noisy_or_ambiguous":
            continue

        crop_item = ds_crop[i]
        img_raw = raw_item["image"].to(device)
        img_crop = crop_item["image"].to(device)
        true_label_name = INV_LABEL_MAP[int(raw_item["label"].item())]

        with torch.no_grad():
            probs_raw = torch.softmax(model(img_raw.unsqueeze(0)), dim=1)[0]
            probs_crop = torch.softmax(model(img_crop.unsqueeze(0)), dim=1)[0]
            pred_raw = int(probs_raw.argmax().item())
            pred_crop = int(probs_crop.argmax().item())

        # Chọn đúng nguồn ảnh & nhãn dự đoán theo auc_input_mode (đồng bộ cả AUC lẫn Overlay)
        if resolved_auc_mode == "crop":
            eval_img = img_crop
            eval_pred = pred_crop
        else:
            eval_img = img_raw
            eval_pred = pred_raw
        eval_pred_name = INV_LABEL_MAP[eval_pred]

        if is_vit:
            map1 = compute_input_gradient_saliency(model, eval_img, eval_pred)
            ig_map = compute_integrated_gradients(model, eval_img, eval_pred, steps=ig_steps)
            ins_m1, del_m1, ins_m1_curve, del_m1_curve = compute_insertion_deletion_auc(
                model, eval_img, map1, eval_pred, steps=auc_steps, return_curves=True
            )
            ins_m2_val, del_m2_val = "", ""
            ins_m2_curve, del_m2_curve = None, None
            ins_ig, del_ig, ins_ig_curve, del_ig_curve = compute_insertion_deletion_auc(
                model, eval_img, ig_map, eval_pred, steps=auc_steps, return_curves=True
            )
            eval_maps = [map1, ig_map]
        else:
            map1 = compute_gradcam_plusplus(model, eval_img, eval_pred, target_layer)
            map2 = compute_layercam(model, eval_img, eval_pred, target_layer)
            ig_map = compute_integrated_gradients(model, eval_img, eval_pred, steps=ig_steps)
            ins_m1, del_m1, ins_m1_curve, del_m1_curve = compute_insertion_deletion_auc(
                model, eval_img, map1, eval_pred, steps=auc_steps, return_curves=True
            )
            ins_m2, del_m2, ins_m2_curve, del_m2_curve = compute_insertion_deletion_auc(
                model, eval_img, map2, eval_pred, steps=auc_steps, return_curves=True
            )
            ins_m2_val, del_m2_val = round(ins_m2, 4), round(del_m2, 4)
            ins_ig, del_ig, ins_ig_curve, del_ig_curve = compute_insertion_deletion_auc(
                model, eval_img, ig_map, eval_pred, steps=auc_steps, return_curves=True
            )
            eval_maps = [map1, map2, ig_map]

        baseline_target_prob = round(float(ins_m1_curve[0]), 4)
        full_target_prob = round(float(del_m1_curve[0]), 4)
        print(
            f"[XAI] {sid} [{true_label_name}] ({ab_focus}) | mode={resolved_auc_mode} pred={eval_pred_name} | "
            f"P(base)={baseline_target_prob:.4f} P(full)={full_target_prob:.4f} | "
            f"{primary_method_name} Ins={ins_m1:.4f} Del={del_m1:.4f} | "
            f"IG Ins={ins_ig:.4f} Del={del_ig:.4f}",
            flush=True,
        )

        ab_rows.append({
            "sample_id": sid,
            "quality_group": quality_group,
            "ab_focus": ab_focus,
            "true_label": true_label_name,
            "pred_raw": INV_LABEL_MAP[pred_raw],
            "pred_crop": INV_LABEL_MAP[pred_crop],
            "prob_raw": round(float(probs_raw[pred_raw].item()), 4),
            "prob_crop": round(float(probs_crop[pred_crop].item()), 4),
            "flipped": int(pred_raw != pred_crop),
        })

        auc_rows.append({
            "model": model_name,
            "mode": mode,
            "seed": seed,
            "weight_source": weight_source,
            "xai_method_family": xai_family,
            "primary_method": primary_method_name,
            "auc_input_mode": resolved_auc_mode,
            "ig_steps": ig_steps,
            "auc_steps": auc_steps,
            "baseline_mode": BASELINE_MODE,
            "sample_id": sid,
            "ab_focus": ab_focus,
            "target_class": eval_pred_name,
            "baseline_target_prob": baseline_target_prob,
            "full_target_prob": full_target_prob,
            "primary_insertion_auc": round(ins_m1, 4),
            "primary_deletion_auc": round(del_m1, 4),
            "layercam_insertion_auc": ins_m2_val,
            "layercam_deletion_auc": del_m2_val,
            "ig_insertion_auc": round(ins_ig, 4),
            "ig_deletion_auc": round(del_ig, 4),
        })

        curve_entry: Dict = {
            "sample_id": sid,
            "ab_focus": ab_focus,
            "true_label": true_label_name,
            "target_class": eval_pred_name,
            "auc_input_mode": resolved_auc_mode,
            "baseline_target_prob": baseline_target_prob,
            "full_target_prob": full_target_prob,
            "step_fractions": [round(k / auc_steps, 4) for k in range(auc_steps + 1)],
            "primary": {
                "method": primary_method_name,
                "insertion_auc": round(ins_m1, 4),
                "deletion_auc": round(del_m1, 4),
                "ins_probs": _round_curve(ins_m1_curve),
                "del_probs": _round_curve(del_m1_curve),
            },
            "ig": {
                "method": "Integrated Gradients",
                "ig_steps": ig_steps,
                "insertion_auc": round(ins_ig, 4),
                "deletion_auc": round(del_ig, 4),
                "ins_probs": _round_curve(ins_ig_curve),
                "del_probs": _round_curve(del_ig_curve),
            },
        }
        if ins_m2_curve is not None and del_m2_curve is not None:
            curve_entry["layercam"] = {
                "method": "LayerCAM",
                "insertion_auc": ins_m2_val,
                "deletion_auc": del_m2_val,
                "ins_probs": _round_curve(ins_m2_curve),
                "del_probs": _round_curve(del_m2_curve),
            }
        auc_curves_rows.append(curve_entry)

        # Chọn đúng 1 đại diện cho mỗi lớp (NORM, ABH, MI, HMI), ưu tiên các mẫu trong focus_ids
        if (true_label_name not in overlay_by_class) or (sid in focus_ids):
            overlay_by_class[true_label_name] = (
                f"{sid} [{true_label_name}]\n({ab_focus}, {resolved_auc_mode})",
                _denormalize_img(eval_img),
                eval_maps,
            )

    overlay_panels = [
        overlay_by_class[lbl]
        for lbl in OVERLAY_CLASS_ORDER
        if lbl in overlay_by_class
    ]

    if weight_source == "untrained_init":
        figures_dir = ROOT_DIR / "outputs" / "figures" / "smoke_untrained" / model_name
        metrics_dir = ROOT_DIR / "outputs" / "metrics" / "smoke_untrained" / model_name
    else:
        figures_dir = ROOT_DIR / "outputs" / "figures"
        metrics_dir = ROOT_DIR / "outputs" / "metrics"

    figures_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    ab_png = figures_dir / f"ab_comparison_{file_tag}.png"
    overlay_png = figures_dir / f"xai_overlay_{file_tag}.png"
    auc_csv = metrics_dir / f"xai_auc_{file_tag}.csv"
    ab_json = metrics_dir / f"xai_ab_{file_tag}.json"
    curves_json = metrics_dir / f"xai_auc_curves_{file_tag}.json"

    _save_ab_comparison(ab_rows, ab_png, f"{file_tag} ({weight_source})")
    _save_xai_overlay(
        overlay_panels,
        overlay_png,
        f"{file_tag} ({weight_source}, input={resolved_auc_mode})",
        col_names,
    )

    with open(auc_csv, "w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "model", "mode", "seed", "weight_source", "xai_method_family", "primary_method",
            "auc_input_mode", "ig_steps", "auc_steps", "baseline_mode",
            "sample_id", "ab_focus", "target_class",
            "baseline_target_prob", "full_target_prob",
            "primary_insertion_auc", "primary_deletion_auc",
            "layercam_insertion_auc", "layercam_deletion_auc",
            "ig_insertion_auc", "ig_deletion_auc",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(auc_rows)

    with open(curves_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "model": model_name,
                "mode": mode,
                "run_tag": run_tag,
                "file_tag": file_tag,
                "seed": seed,
                "weight_source": weight_source,
                "xai_method_family": xai_family,
                "primary_method": primary_method_name,
                "auc_input_mode": resolved_auc_mode,
                "overlay_input_mode": resolved_auc_mode,
                "ig_steps": ig_steps,
                "auc_steps": auc_steps,
                "baseline_mode": BASELINE_MODE,
                "checkpoint": ckpt_used,
                "curves": auc_curves_rows,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    with open(ab_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "model": model_name,
                "mode": mode,
                "run_tag": run_tag,
                "file_tag": file_tag,
                "seed": seed,
                "weight_source": weight_source,
                "xai_method_family": xai_family,
                "primary_method": primary_method_name,
                "auc_input_mode": resolved_auc_mode,
                "overlay_input_mode": resolved_auc_mode,
                "ig_steps": ig_steps,
                "auc_steps": auc_steps,
                "baseline_mode": BASELINE_MODE,
                "auc_curves_file": str(curves_json),
                "checkpoint": ckpt_used,
                "ecg15_audit": ECG15_AUDIT_NOTE,
                "ab": ab_rows,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    print(f"✅ XAI xong ({weight_source}): {ab_png}, {overlay_png}, {auc_csv}, {curves_json}")
    return {
        "ab_png": str(ab_png),
        "overlay_png": str(overlay_png),
        "auc_csv": str(auc_csv),
        "ab_json": str(ab_json),
        "curves_json": str(curves_json),
    }


if __name__ == "__main__":
    run_xai(model_name="resnet50", seed=42, crop=True)