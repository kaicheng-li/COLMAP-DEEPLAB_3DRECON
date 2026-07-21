"""
读取 COLMAP 文本格式（.txt）的输出模型。

假定文件格式合法、内容完整，不做容错处理。
"""

import numpy as np
from pathlib import Path


def read_images_text(path: Path) -> dict:
    """返回 {image_id: {name, camera_id, qvec, tvec, points2D}}。

    points2D: [(x, y, point3D_id), ...]; point3D_id=-1 表示未关联。
    """
    lines = Path(path).read_text().strip().splitlines()
    # 跳过注释行和空行
    lines = [ln for ln in lines if ln and not ln.startswith("#")]

    n_images = int(lines[0])
    images = {}
    idx = 1
    for _ in range(n_images):
        parts = lines[idx].split()
        image_id = int(parts[0])
        qvec = np.array([float(p) for p in parts[1:5]])
        tvec = np.array([float(p) for p in parts[5:8]])
        camera_id = int(parts[8])
        name = parts[9]
        idx += 1

        # 第二行：2D 点列表
        point_parts = lines[idx].split()
        points2D = []
        for i in range(0, len(point_parts), 3):
            x, y, pid = (
                float(point_parts[i]),
                float(point_parts[i + 1]),
                int(point_parts[i + 2]),
            )
            points2D.append((x, y, pid))
        idx += 1

        images[image_id] = {
            "name": name,
            "camera_id": camera_id,
            "qvec": qvec,
            "tvec": tvec,
            "points2D": points2D,
        }
    return images


def read_points3d_text(path: Path) -> dict:
    """返回 {point3D_id: {xyz, rgb, error, track}}。

    track: [(image_id, point2D_idx), ...]
    """
    lines = Path(path).read_text().strip().splitlines()
    lines = [ln for ln in lines if ln and not ln.startswith("#")]

    n_points = int(lines[0])
    points3d = {}
    for i in range(n_points):
        parts = lines[i + 1].split()
        pid = int(parts[0])
        xyz = np.array([float(p) for p in parts[1:4]])
        rgb = np.array([int(p) for p in parts[4:7]], dtype=np.uint8)
        error = float(parts[7])
        track_flat = parts[8:]
        track = []
        for j in range(0, len(track_flat), 2):
            track.append((int(track_flat[j]), int(track_flat[j + 1])))
        points3d[pid] = {"xyz": xyz, "rgb": rgb, "error": error, "track": track}
    return points3d


def read_cameras_text(path: Path) -> dict:
    """返回 {camera_id: {model, width, height, params}}。"""
    lines = Path(path).read_text().strip().splitlines()
    lines = [ln for ln in lines if ln and not ln.startswith("#")]

    n_cameras = int(lines[0])
    cameras = {}
    for i in range(n_cameras):
        parts = lines[i + 1].split()
        cam_id = int(parts[0])
        cameras[cam_id] = {
            "model": parts[1],
            "width": int(parts[2]),
            "height": int(parts[3]),
            "params": np.array([float(p) for p in parts[4:]]),
        }
    return cameras
