import argparse
import os
import random
import sys
from pathlib import Path
from typing import Dict

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import torch

# Đảm bảo import được các module cùng thư mục src/ dù chạy từ project root
SRC_DIR = Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dataset import SampleECGDataset, get_transforms  # noqa: E402
from models import SUPPORTED_MODELS, build_model  # noqa: E402


def set_seed(seed: int = 42) -> None:
    """Cố định seed để tái lập thí nghiệm."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def ensure_output_dirs() -> None:
    """Tạo sẵn các thư mục đầu ra bắt buộc theo hướng dẫn."""
    for sub in ["checkpoints", "metrics", "figures"]:
        (ROOT_DIR / "outputs" / sub).mkdir(parents=True, exist_ok=True)


def build_run_tag(model_name: str, crop: bool, seed: int) -> str:
    mode = "crop" if crop else "raw"
    return f"{model_name}_{mode}_seed{seed}"


def get_checkpoint_path(run_tag: str) -> Path:
    return ROOT_DIR / "outputs" / "checkpoints" / f"{run_tag}_best.pth"


def check_ptbxl_ready() -> Path:
    """Kiểm tra file metadata PTB-XL trước khi chạy train hoặc --stage all."""
    meta_path = ROOT_DIR / "data" / "ptb-xl-ecg-image-gmc2024" / "ptbxl_database.csv"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy dữ liệu PTB-XL tại '{meta_path}'. "
            "Hãy tải và đặt bộ dữ liệu vào 'data/ptb-xl-ecg-image-gmc2024/' trước khi chạy train/all."
        )
    return meta_path


def resolve_xai_storage_lock(
    model_name: str,
    run_tag: str,
    allow_smoke_untrained: bool,
) -> Dict[str, object]:
    """
    Khóa tag lưu & kiểm tra checkpoint cho giai đoạn XAI:
    - Có checkpoint <run_tag>_best.pth -> lưu chính thức (trained::<run_tag>).
    - Thiếu checkpoint -> cảnh báo và CHẶN nếu chưa xác nhận --allow-smoke-untrained;
      nếu đã xác nhận -> khóa rõ tag smoke_untrained::<run_tag> vào outputs/*/smoke_untrained/<model>/.
    """
    ckpt_file = get_checkpoint_path(run_tag)
    if ckpt_file.exists():
        info = {
            "is_smoke": False,
            "weight_source": "checkpoint",
            "run_tag": run_tag,
            "save_tag": f"trained::{run_tag}",
            "target_dir": "outputs/{metrics,figures}/",
            "checkpoint": str(ckpt_file),
        }
        print(
            f"[LOCK] XAI chính thức | SAVE_TAG={info['save_tag']} | "
            f"TARGET_DIR={info['target_dir']} | CKPT={ckpt_file.name}",
            flush=True,
        )
        return info

    print(
        f"⚠️ CẢNH BÁO: Không tìm thấy checkpoint '{ckpt_file.name}' tại '{ckpt_file}'.",
        flush=True,
    )
    if not allow_smoke_untrained:
        raise FileNotFoundError(
            f"Đã chặn chạy XAI vì thiếu checkpoint '{ckpt_file.name}' (tránh nhầm kết quả "
            f"smoke_untrained/ với kết quả đã huấn luyện). "
            f"Hãy chạy '--stage train' trước, hoặc thêm cờ '--allow-smoke-untrained' nếu bạn "
            f"cố ý chạy đối chứng âm tính vào outputs/*/smoke_untrained/{model_name}/."
        )

    info = {
        "is_smoke": True,
        "weight_source": "untrained_init",
        "run_tag": run_tag,
        "save_tag": f"smoke_untrained::{run_tag}",
        "target_dir": f"outputs/{{metrics,figures}}/smoke_untrained/{model_name}/",
        "checkpoint": "untrained_init",
    }
    print(
        f"[LOCK] Đã xác nhận đối chứng âm tính (--allow-smoke-untrained) | "
        f"SAVE_TAG={info['save_tag']} | TARGET_DIR={info['target_dir']} "
        f"(KHÔNG gộp vào bảng xếp hạng mô hình)",
        flush=True,
    )
    return info


def _verify_xai_output_isolation(result_paths: Dict[str, str], is_smoke: bool) -> None:
    """Kiểm tra hậu điều kiện để bảo đảm không trộn lẫn đường dẫn smoke_untrained/ và trained."""
    for key, raw_path in result_paths.items():
        parts = Path(raw_path).parts
        in_smoke = "smoke_untrained" in parts
        if is_smoke and not in_smoke:
            raise RuntimeError(
                f"Vi phạm khóa cô lập: đầu ra smoke_untrained ({key}) bị ghi ngoài smoke_untrained/: {raw_path}"
            )
        if (not is_smoke) and in_smoke:
            raise RuntimeError(
                f"Vi phạm khóa cô lập: đầu ra đã huấn luyện ({key}) bị ghi nhầm vào smoke_untrained/: {raw_path}"
            )


def run_data_stage(model_name: str, seed: int, img_size: int = 224, crop: bool = True) -> None:
    """Nghiệm thu Mốc 1: kiểm tra 16/16 ảnh mẫu và forward pass mô hình."""
    set_seed(seed)
    ensure_output_dirs()

    manifest_csv = ROOT_DIR / "sample_set" / "sample_manifest.csv"
    sample_root = ROOT_DIR / "sample_set"
    eval_tf = get_transforms(img_size=img_size, is_train=False)

    ds_raw = SampleECGDataset(
        manifest_csv=str(manifest_csv),
        sample_root=str(sample_root),
        crop=False,
        transform=eval_tf,
    )
    ds_crop = SampleECGDataset(
        manifest_csv=str(manifest_csv),
        sample_root=str(sample_root),
        crop=True,
        transform=eval_tf,
    )

    mode_str = "crop" if crop else "raw"
    active_ds = ds_crop if crop else ds_raw
    print(f"[DATA] Đủ {len(ds_raw)}/16 ảnh mẫu (raw & cropped) | img_size={img_size} | mode={mode_str}.")

    batch = torch.stack([active_ds[i]["image"] for i in range(min(4, len(active_ds)))], dim=0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(model_name, num_classes=4, pretrained=False).to(device)
    model.eval()

    with torch.no_grad():
        logits = model(batch.to(device))

    assert logits.shape == (batch.shape[0], 4), f"Sai shape logits: {tuple(logits.shape)}"
    print(
        f"[MODEL] {model_name} forward OK | "
        f"batch={tuple(batch.shape)} -> logits={tuple(logits.shape)} | device={device}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CLI điều phối pipeline Medical_XAI_ECG")
    parser.add_argument(
        "--stage",
        type=str,
        default="data",
        choices=["data", "train", "eval", "xai", "all"],
        help="Giai đoạn thực thi",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="resnet50",
        choices=SUPPORTED_MODELS,
        help="Tên kiến trúc CNN hoặc Transformer",
    )
    parser.add_argument("--seed", type=int, default=42, help="Seed cố định tái lập (> 0)")
    parser.add_argument("--img-size", type=int, default=224, help="Kích thước ảnh đầu vào (mặc định 224)")
    parser.add_argument(
        "--crop",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Cắt header/footer (--crop) hoặc giữ nguyên ảnh gốc (--no-crop)",
    )
    parser.add_argument(
        "--class-weights",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Bật/tắt class_weights tự động từ train_df trong CrossEntropyLoss (mặc định bật)",
    )
    parser.add_argument(
        "--ig-steps",
        type=int,
        default=16,
        help="Số bước Integrated Gradients (khuyến nghị 16–32, mặc định 16)",
    )
    parser.add_argument(
        "--auc-input-mode",
        type=str,
        default="auto",
        choices=["auto", "raw", "crop"],
        help="Nguồn ảnh tính Insertion/Deletion AUC và vẽ XAI Overlay (auto = khớp --crop/--no-crop)",
    )
    parser.add_argument(
        "--allow-smoke-untrained",
        action="store_true",
        help="Xác nhận chạy XAI với trọng số ngẫu nhiên (untrained_init) và lưu cô lập vào smoke_untrained/",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.seed <= 0:
        raise ValueError(f"Seed phải là số nguyên dương (> 0), nhận được: {args.seed}")

    set_seed(args.seed)
    ensure_output_dirs()

    run_tag = build_run_tag(args.model, args.crop, args.seed)
    ckpt_file = get_checkpoint_path(run_tag)
    auc_input_mode = None if args.auc_input_mode == "auto" else args.auc_input_mode

    if args.stage == "data":
        run_data_stage(args.model, args.seed, img_size=args.img_size, crop=args.crop)
    elif args.stage == "train":
        check_ptbxl_ready()
        from train import run_train  # noqa: E402
        print(f"[LOCK] TRAIN | SAVE_TAG=trained::{run_tag} | CKPT={ckpt_file.name}", flush=True)
        run_train(
            model_name=args.model,
            seed=args.seed,
            img_size=args.img_size,
            crop=args.crop,
            use_class_weights=args.class_weights,
        )
    elif args.stage == "eval":
        if not ckpt_file.exists():
            print(f"⚠️ CẢNH BÁO: Không tìm thấy checkpoint '{ckpt_file.name}' tại '{ckpt_file}'.", flush=True)
            raise FileNotFoundError(
                f"Không thể chạy eval vì thiếu checkpoint '{ckpt_file.name}'. Hãy chạy '--stage train' trước."
            )
        from evaluate import run_eval  # noqa: E402
        print(f"[LOCK] EVAL | SAVE_TAG=trained::{run_tag} | CKPT={ckpt_file.name}", flush=True)
        run_eval(model_name=args.model, seed=args.seed, img_size=args.img_size, crop=args.crop)
    elif args.stage == "xai":
        lock_info = resolve_xai_storage_lock(
            model_name=args.model,
            run_tag=run_tag,
            allow_smoke_untrained=args.allow_smoke_untrained,
        )
        from xai_engine import run_xai  # noqa: E402
        result_paths = run_xai(
            model_name=args.model,
            seed=args.seed,
            img_size=args.img_size,
            crop=args.crop,
            ig_steps=args.ig_steps,
            auc_input_mode=auc_input_mode,
        )
        _verify_xai_output_isolation(result_paths, is_smoke=bool(lock_info["is_smoke"]))
    elif args.stage == "all":
        check_ptbxl_ready()
        run_data_stage(args.model, args.seed, img_size=args.img_size, crop=args.crop)
        from train import run_train  # noqa: E402
        from evaluate import run_eval  # noqa: E402
        from xai_engine import run_xai  # noqa: E402

        print(f"[LOCK] ALL | SAVE_TAG=trained::{run_tag} | CKPT={ckpt_file.name}", flush=True)
        run_train(
            model_name=args.model,
            seed=args.seed,
            img_size=args.img_size,
            crop=args.crop,
            use_class_weights=args.class_weights,
        )
        run_eval(model_name=args.model, seed=args.seed, img_size=args.img_size, crop=args.crop)
        lock_info = resolve_xai_storage_lock(
            model_name=args.model,
            run_tag=run_tag,
            allow_smoke_untrained=False,
        )
        result_paths = run_xai(
            model_name=args.model,
            seed=args.seed,
            img_size=args.img_size,
            crop=args.crop,
            ig_steps=args.ig_steps,
            auc_input_mode=auc_input_mode,
        )
        _verify_xai_output_isolation(result_paths, is_smoke=bool(lock_info["is_smoke"]))


if __name__ == "__main__":
    main()