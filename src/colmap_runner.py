"""
COLMAP CLI 调用封装。

所有函数均假定 COLMAP 已正确安装且 binary 路径可执行，
不包含重试 / fallback / 参数校验等防御性逻辑。
"""

import subprocess
from pathlib import Path


def run_feature_extractor(
    binary: str, db_path: Path, image_dir: Path, camera_model: str
):
    subprocess.run(
        [
            binary,
            "feature_extractor",
            f"--database_path={db_path}",
            f"--image_path={image_dir}",
            f"--ImageReader.camera_model={camera_model}",
        ],
        check=True,
    )


def run_sequential_matcher(binary: str, db_path: Path, overlap: int):
    subprocess.run(
        [
            binary,
            "sequential_matcher",
            f"--database_path={db_path}",
            f"--SequentialMatching.overlap={overlap}",
        ],
        check=True,
    )


def run_mapper(binary: str, db_path: Path, image_dir: Path, output_path: Path):
    subprocess.run(
        [
            binary,
            "mapper",
            f"--database_path={db_path}",
            f"--image_path={image_dir}",
            f"--output_path={output_path}",
        ],
        check=True,
    )


def run_model_converter(binary: str, input_path: Path, output_path: Path):
    """将 COLMAP 二进制模型转为可读的文本格式。"""
    subprocess.run(
        [
            binary,
            "model_converter",
            f"--input_path={input_path}",
            f"--output_path={output_path}",
            "--output_type=TXT",
        ],
        check=True,
    )


def run_dense_reconstruction(
    binary: str,
    image_dir: Path,
    sparse_path: Path,
    dense_path: Path,
):
    """稠密重建（可选，较慢）。"""
    subprocess.run(
        [
            binary,
            "image_undistorter",
            f"--image_path={image_dir}",
            f"--input_path={sparse_path}",
            f"--output_path={dense_path}",
            "--output_type=COLMAP",
        ],
        check=True,
    )
    subprocess.run(
        [
            binary,
            "patch_match_stereo",
            f"--workspace_path={dense_path}",
            "--workspace_format=COLMAP",
            "--PatchMatchStereo.geometry_engine=photometric",
        ],
        check=True,
    )
    subprocess.run(
        [
            binary,
            "stereo_fusion",
            f"--workspace_path={dense_path}",
            "--workspace_format=COLMAP",
            "--input_type=photometric",
            f"--output_path={dense_path / 'fused.ply'}",
        ],
        check=True,
    )
