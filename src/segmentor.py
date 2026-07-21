"""
DeepLabV3 语义分割模块。
使用 torchvision.models.segmentation 预训练模型（Cityscapes 权重）。
"""

import torch
import numpy as np
from pathlib import Path
from PIL import Image
from torchvision.models.segmentation import deeplabv3_resnet101, deeplabv3_mobilenet_v3_large
from torchvision import transforms


MODEL_REGISTRY = {
    "deeplabv3_resnet101": deeplabv3_resnet101,
    "deeplabv3_mobilenet_v3_large": deeplabv3_mobilenet_v3_large,
}

CITYSCAPES_CLASSES = [
    "road",
    "sidewalk",
    "building",
    "wall",
    "fence",
    "pole",
    "traffic_light",
    "traffic_sign",
    "vegetation",
    "terrain",
    "sky",
    "person",
    "rider",
    "car",
    "truck",
    "bus",
    "train",
    "motorcycle",
    "bicycle",
]


class DeepLabSegmentor:
    def __init__(self, model_name: str, device: str = "cuda"):
        self.device = torch.device(device)
        model_fn = MODEL_REGISTRY[model_name]
        self.model = model_fn(weights="DEFAULT")
        self.model.to(self.device)
        self.model.eval()

        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
            ),
        ])

    @torch.no_grad()
    def segment_batch(self, image_paths: list[Path]) -> list[np.ndarray]:
        """对一批图像做语义分割，返回 (H, W) 的类别索引数组列表。"""
        images = []
        original_sizes = []
        for p in image_paths:
            img = Image.open(p).convert("RGB")
            original_sizes.append(img.size[::-1])  # (H, W)
            images.append(self.transform(img))

        batch = torch.stack(images).to(self.device)
        outputs = self.model(batch)["out"]  # (N, 21, H, W)

        results = []
        for i, (oh, ow) in enumerate(original_sizes):
            pred = outputs[i : i + 1]
            pred = torch.nn.functional.interpolate(
                pred, size=(oh, ow), mode="bilinear", align_corners=False
            )
            label_map = pred.argmax(dim=1).squeeze(0).cpu().numpy().astype(np.int32)
            results.append(label_map)

        return results
