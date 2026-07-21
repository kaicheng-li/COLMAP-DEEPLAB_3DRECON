"""
将带语义标签的 3D 点云输出为 PLY 文件。
"""

import numpy as np
from pathlib import Path


def write_ply(
    path: Path,
    xyz: np.ndarray,
    colors: np.ndarray,
    labels: np.ndarray,
    class_names: list[str],
):
    """写出带语义颜色的 PLY 点云（ASCII 格式）。"""
    n = len(xyz)
    header = "\n".join(
        [
            "ply",
            "format ascii 1.0",
            f"element vertex {n}",
            "property float x",
            "property float y",
            "property float z",
            "property uchar red",
            "property uchar green",
            "property uchar blue",
            "property int semantic_label",
            "end_header",
        ]
    )

    with open(path, "w") as f:
        f.write(header + "\n")
        for i in range(n):
            r, g, b = colors[i]
            f.write(
                f"{xyz[i,0]:.4f} {xyz[i,1]:.4f} {xyz[i,2]:.4f} "
                f"{int(r)} {int(g)} {int(b)} "
                f"{int(labels[i])}\n"
            )

    print(f"PLY saved: {path} ({n} points)")


def print_class_stats(labels: np.ndarray, class_names: list[str]):
    """打印点云中各类别的点数统计。"""
    unique, counts = np.unique(labels, return_counts=True)
    total = counts.sum()
    print(f"\n{'类别':<20} {'点数':>8} {'占比':>8}")
    print("-" * 40)
    for cls_id, count in zip(unique, counts):
        name = class_names[cls_id] if cls_id < len(class_names) else "unknown"
        print(f"{name:<20} {count:>8} {count / total * 100:>7.1f}%")
    print(f"{'TOTAL':<20} {total:>8} {100:>7.1f}%")
