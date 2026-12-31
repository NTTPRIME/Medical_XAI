import ast
import re
from pathlib import Path
from typing import Dict, Optional, Tuple

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

# Ánh xạ nhãn cố định
LABEL_MAP: Dict[str, int] = {"NORM": 0, "ABH": 1, "MI": 2, "HMI": 3}
INV_LABEL_MAP: Dict[int, str] = {v: k for k, v in LABEL_MAP.items()}
LABEL_PRIORITY = ("HMI", "MI", "ABH", "NORM")

MI_CODES = {"AMI", "ASMI", "ALMI", "IMI", "ILMI", "IPLMI", "IPMI", "LMI", "PMI"}
ABH_CODES = {"AFIB", "AFLT", "PVC", "PAC", "STACH", "SBRAD", "SARRH", "SVTAC", "PSVT"}


def crop_header_footer(
    img: Image.Image,
    top_ratio: float = 0.12,
    bottom_ratio: float = 0.05,
) -> Image.Image:
    """Cắt vùng header (chữ chẩn đoán góc trên) và footer để chống shortcut learning."""
    if top_ratio < 0.0 or bottom_ratio < 0.0 or (top_ratio + bottom_ratio) >= 1.0:
        raise ValueError(
            f"Tỷ lệ cắt không hợp lệ: top_ratio={top_ratio}, bottom_ratio={bottom_ratio} "
            "(yêu cầu >= 0 và top_ratio + bottom_ratio < 1.0)."
        )
    w, h = img.size
    top = int(h * top_ratio)
    bottom = int(h * (1.0 - bottom_ratio))
    return img.crop((0, top, w, bottom))


def get_transforms(img_size: int = 224, is_train: bool = False) -> T.Compose:
    """Chuẩn hóa ảnh về kích thước (3, img_size, img_size) theo chuẩn ImageNet."""
    ops = [T.Resize((img_size, img_size))]
    if is_train:
        # Không lật ngang/dọc ảnh ECG để tránh làm sai lệch giải phẫu sóng tim
        ops.append(T.ColorJitter(brightness=0.1, contrast=0.1))
    ops.extend([
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return T.Compose(ops)


class SampleECGDataset(Dataset):
    """Dataset cho bộ 16 ảnh mẫu đối chứng trong sample_set/."""

    def __init__(
        self,
        manifest_csv: str = "sample_set/sample_manifest.csv",
        sample_root: str = "sample_set",
        crop: bool = False,
        top_ratio: float = 0.12,
        bottom_ratio: float = 0.05,
        transform: Optional[T.Compose] = None,
    ):
        self.sample_root = Path(sample_root)
        self.crop = crop
        self.top_ratio = top_ratio
        self.bottom_ratio = bottom_ratio
        self.transform = transform or get_transforms(img_size=224, is_train=False)

        self.df = pd.read_csv(
            manifest_csv,
            encoding="utf-8",
            dtype={"source_record_id": str},
        )

        # Kiểm tra đủ 16/16 ảnh tồn tại
        missing = []
        for fname in self.df["file_name"]:
            full_path = self.sample_root / fname
            if not full_path.exists():
                missing.append(str(full_path))
        if missing:
            raise FileNotFoundError(f"Thiếu {len(missing)} ảnh trong sample_set: {missing}")

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict:
        row = self.df.iloc[idx]
        img_path = self.sample_root / row["file_name"]
        with Image.open(img_path) as raw_img:
            img = raw_img.convert("RGB")

        if self.crop:
            img = crop_header_footer(img, self.top_ratio, self.bottom_ratio)

        tensor_img = self.transform(img)
        label = LABEL_MAP[row["true_label"]]

        return {
            "sample_id": row["sample_id"],
            "image": tensor_img,
            "label": torch.tensor(label, dtype=torch.long),
            "quality_group": row["quality_group"],
            "ab_focus": row["ab_focus"],
        }


def _classify_mi_stadium(stadium_val) -> Optional[str]:
    """
    Phân tách HMI vs MI theo infarction_stadium1 bằng regex biên từ:
    - Chứa Stadium III -> HMI
    - Chứa Stadium I (không lẫn Stadium II/III) -> MI
    - Thiếu / unknown / Stadium II -> None (loại mẫu)
    """
    if pd.isna(stadium_val):
        return None
    text = str(stadium_val).strip().upper()
    if not text or text == "UNKNOWN":
        return None
    if re.search(r"\bIII\b", text):
        return "HMI"
    if re.search(r"\bI\b", text):
        return "MI"
    return None


def build_patient_splits(
    meta_csv: str,
    img_root: str = "data/ptb-xl-ecg-image-gmc2024",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Chia tập train/val/test theo bệnh nhân (patient-wise) dựa trên strat_fold của PTB-XL:
    - Train: fold 1..8
    - Val:   fold 9
    - Test:  fold 10
    Thứ tự ưu tiên đa nhãn: HMI > MI > ABH > NORM.
    """
    img_root_path = Path(img_root)
    df = pd.read_csv(meta_csv)

    records = []
    skipped_missing_img = 0
    skipped_parse_err = 0
    skipped_mi_stadium = 0
    skipped_unmatched = 0

    for _, row in df.iterrows():
        ecg_id = int(row["ecg_id"])
        folder_num = (ecg_id // 1000) * 1000
        img_path = img_root_path / f"{folder_num:05d}" / f"{ecg_id:05d}_lr-0.png"
        if not img_path.exists():
            skipped_missing_img += 1
            continue

        try:
            raw_scp = ast.literal_eval(str(row["scp_codes"]))
            if not isinstance(raw_scp, dict):
                raise ValueError("scp_codes không phải dict")
        except (ValueError, SyntaxError, TypeError):
            skipped_parse_err += 1
            continue

        codes = {k for k, v in raw_scp.items() if float(v) >= 50.0}
        matched = set()

        if "NORM" in codes and len(codes & (MI_CODES | ABH_CODES)) == 0:
            matched.add("NORM")
        if len(codes & ABH_CODES) > 0:
            matched.add("ABH")
        if len(codes & MI_CODES) > 0:
            mi_group = _classify_mi_stadium(row.get("infarction_stadium1"))
            if mi_group is not None:
                matched.add(mi_group)
            else:
                skipped_mi_stadium += 1

        if not matched:
            skipped_unmatched += 1
            continue

        chosen_label = next(lbl for lbl in LABEL_PRIORITY if lbl in matched)
        records.append({
            "ecg_id": ecg_id,
            "patient_id": int(row["patient_id"]),
            "strat_fold": int(row["strat_fold"]),
            "img_path": str(img_path),
            "true_label": chosen_label,
            "label": LABEL_MAP[chosen_label],
        })

    print(
        f"[dataset] Tổng dòng={len(df)} | Giữ lại={len(records)} | "
        f"Loại: thiếu ảnh={skipped_missing_img}, lỗi scp_codes={skipped_parse_err}, "
        f"MI thiếu/không rõ stadium={skipped_mi_stadium}, không khớp nhãn={skipped_unmatched}"
    )

    if not records:
        raise ValueError("Không lọc được mẫu hợp lệ nào từ PTB-XL metadata và thư mục ảnh.")

    full_df = pd.DataFrame(records)
    train_df = full_df[full_df["strat_fold"].isin(range(1, 9))].reset_index(drop=True)
    val_df = full_df[full_df["strat_fold"] == 9].reset_index(drop=True)
    test_df = full_df[full_df["strat_fold"] == 10].reset_index(drop=True)

    # Kiểm tra chắc chắn không trùng patient_id giữa 3 tập
    p_train = set(train_df["patient_id"])
    p_val = set(val_df["patient_id"])
    p_test = set(test_df["patient_id"])
    assert p_train.isdisjoint(p_val) and p_train.isdisjoint(p_test) and p_val.isdisjoint(p_test), \
        "Phát hiện rò rỉ dữ liệu: có patient_id xuất hiện ở nhiều hơn 1 tập!"

    return train_df, val_df, test_df


class FullECGDataset(Dataset):
    """Dataset dùng cho tập train/val/test sau khi chia từ build_patient_splits()."""

    def __init__(
        self,
        df: pd.DataFrame,
        crop: bool = False,
        top_ratio: float = 0.12,
        bottom_ratio: float = 0.05,
        transform: Optional[T.Compose] = None,
    ):
        if top_ratio < 0.0 or bottom_ratio < 0.0 or (top_ratio + bottom_ratio) >= 1.0:
            raise ValueError(
                f"Tỷ lệ cắt không hợp lệ: top_ratio={top_ratio}, bottom_ratio={bottom_ratio} "
                "(yêu cầu >= 0 và top_ratio + bottom_ratio < 1.0)."
            )
        self.df = df.reset_index(drop=True)
        self.crop = crop
        self.top_ratio = top_ratio
        self.bottom_ratio = bottom_ratio
        self.transform = transform or get_transforms(img_size=224, is_train=False)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict:
        row = self.df.iloc[idx]
        with Image.open(row["img_path"]) as raw_img:
            img = raw_img.convert("RGB")
        if self.crop:
            img = crop_header_footer(img, self.top_ratio, self.bottom_ratio)
        return {
            "ecg_id": int(row["ecg_id"]),
            "image": self.transform(img),
            "label": torch.tensor(int(row["label"]), dtype=torch.long),
        }


if __name__ == "__main__":
    # Test nhanh load 16 ảnh mẫu
    ds = SampleECGDataset(crop=False)
    sample = ds[0]
    print(f"✅ Load thành công {len(ds)}/16 ảnh mẫu!")
    print("Keys:", list(sample.keys()))
    print("Sample 0:", sample["sample_id"], "| shape:", tuple(sample["image"].shape),
          "| label:", sample["label"].item(), "| ab_focus:", sample["ab_focus"])