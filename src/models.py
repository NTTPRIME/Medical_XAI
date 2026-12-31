from typing import List
import timm
import torch
import torch.nn as nn

SUPPORTED_MODELS: List[str] = [
    "resnet50",
    "densenet121",
    "efficientnet_b0",
    "swin_tiny_patch4_window7_224",
    "vit_base_patch16_224",
]


def build_model(
    name: str,
    num_classes: int = 4,
    pretrained: bool = True,
) -> nn.Module:
    """Khởi tạo mô hình CNN hoặc Transformer chuẩn hóa đầu ra về num_classes."""
    if isinstance(num_classes, bool) or not isinstance(num_classes, int) or num_classes <= 0:
        raise ValueError(f"num_classes phải là số nguyên dương (> 0), nhận được: {num_classes}")

    if name not in SUPPORTED_MODELS:
        raise ValueError(
            f"Model '{name}' không được hỗ trợ. Danh sách hợp lệ: {SUPPORTED_MODELS}"
        )

    try:
        model = timm.create_model(
            name,
            pretrained=pretrained,
            num_classes=num_classes,
        )
    except Exception as e:
        if pretrained:
            raise RuntimeError(
                f"Không thể tải trọng số pretrained cho '{name}' "
                f"(máy đang offline hoặc chưa có cache cục bộ). "
                f"Hãy kết nối mạng để tải lần đầu hoặc chạy với pretrained=False. "
                f"Chi tiết lỗi: {e}"
            ) from e
        raise

    return model


if __name__ == "__main__":
    x = torch.randn(4, 3, 224, 224)
    model = build_model("resnet50", num_classes=4, pretrained=False)
    model.eval()
    with torch.no_grad():
        logits = model(x)
    print(f"✅ Forward pass OK | input={tuple(x.shape)} -> logits={tuple(logits.shape)}")