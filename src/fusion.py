"""
将 DeepLab 的 2D 语义分割标签映射到 COLMAP 3D 点云。

核心思路：每个 3D 点的 COLMAP track 记录了它出现在哪些图像的哪个像素位置，
直接从对应位置的 segmentation map 取类别标签，再投票决定最终语义类别。
"""

import numpy as np
from pathlib import Path
from collections import Counter

# Cityscapes 标准色盘（19 类 + 255 void）
CITYSCAPES_COLORS = [
    (128, 64, 128),   # road
    (244, 35, 232),   # sidewalk
    (70, 70, 70),     # building
    (102, 102, 156),  # wall
    (190, 153, 153),  # fence
    (153, 153, 153),  # pole
    (250, 170, 30),   # traffic_light
    (220, 220, 0),    # traffic_sign
    (107, 142, 35),   # vegetation
    (152, 251, 152),  # terrain
    (70, 130, 180),   # sky
    (220, 20, 60),    # person
    (255, 0, 0),      # rider
    (0, 0, 142),      # car
    (0, 0, 70),       # truck
    (0, 60, 100),     # bus
    (0, 80, 100),     # train
    (0, 0, 230),      # motorcycle
    (119, 11, 32),    # bicycle
    (0, 0, 0),        # void
]


def _load_segmentation(seg_dir: Path, image_name: str) -> np.ndarray:
    seg_path = seg_dir / Path(image_name).with_suffix(".npy").name
    return np.load(seg_path)


def fuse_points3d(
    points3d: dict,
    images: dict,
    seg_dir: Path,
    min_track_length: int = 2,
) -> tuple:
    """融合语义到 3D 点云。

    返回:
        xyz:    (N, 3) 坐标
        colors: (N, 3) 语义颜色（Cityscapes 色盘）
        labels: (N,)   类别 ID
    """
    xyz_list, color_list, label_list = [], [], []

    seg_cache = {}

    for pid, pt in points3d.items():
        track = pt["track"]
        if len(track) < min_track_length:
            continue

        votes = []
        for image_id, point2d_idx in track:
            img = images[image_id]
            px, py, _ = img["points2D"][point2d_idx]
            x, y = int(round(px)), int(round(py))

            seg_map = seg_cache.get(img["name"])
            if seg_map is None:
                seg_map = _load_segmentation(seg_dir, img["name"])
                seg_cache[img["name"]] = seg_map

            label = int(seg_map[y, x])
            if 0 <= label <= 18:
                votes.append(label)

        if not votes:
            continue

        # 多数投票决定最终类别
        final_label = Counter(votes).most_common(1)[0][0]
        color = CITYSCAPES_COLORS[final_label]

        xyz_list.append(pt["xyz"])
        color_list.append(color)
        label_list.append(final_label)

    xyz = np.array(xyz_list)
    colors = np.array(color_list, dtype=np.uint8)
    labels = np.array(label_list, dtype=np.int32)
    return xyz, colors, labels
