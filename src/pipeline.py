"""
Pipeline orchestrator.

Coordinates COLMAP reconstruction, DeepLab segmentation,
semantic fusion, and PLY output in sequence.
"""

import numpy as np
from pathlib import Path

from . import colmap_runner
from . import colmap_reader
from .segmentor import DeepLabSegmentor, CITYSCAPES_CLASSES
from .fusion import fuse_points3d
from .visualizer import write_ply, print_class_stats


class Pipeline:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self._prepare_dirs()

    def _prepare_dirs(self):
        p = self.cfg["project"]
        c = self.cfg["colmap"]
        Path(p["output_dir"]).mkdir(parents=True, exist_ok=True)
        Path(c["workspace"]).mkdir(parents=True, exist_ok=True)

    def run(self):
        c = self.cfg["colmap"]
        d = self.cfg["data"]
        deeplab_cfg = self.cfg["deeplab"]
        fusion_cfg = self.cfg["fusion"]

        image_dir = Path(d["image_dir"])
        workspace = Path(c["workspace"])
        db_path = workspace / "database.db"
        sparse_dir = workspace / "sparse"
        text_dir = workspace / "sparse_text"
        seg_dir = workspace / "semantic"
        dense_dir = workspace / "dense"

        # ----- 1-3: COLMAP reconstruction -----
        print("=" * 60)
        print("Step 1: Feature extraction")
        colmap_runner.run_feature_extractor(
            c["binary"], db_path, image_dir, c["camera_model"]
        )

        print("Step 2: Feature matching")
        colmap_runner.run_sequential_matcher(c["binary"], db_path, c["overlap"])

        print("Step 3: SfM reconstruction")
        colmap_runner.run_mapper(c["binary"], db_path, image_dir, sparse_dir)

        recon_dirs = sorted(sparse_dir.iterdir())
        if not recon_dirs:
            raise RuntimeError("COLMAP mapper produced no output")
        recon_dir = recon_dirs[0]

        if c.get("run_dense", False):
            print("Step 3b: Dense reconstruction")
            colmap_runner.run_dense_reconstruction(
                c["binary"], image_dir, recon_dir, dense_dir
            )

        # ----- 4: Convert to text -----
        print("Step 4: Convert model to text format")
        colmap_runner.run_model_converter(c["binary"], recon_dir, text_dir)

        # ----- 5: Load COLMAP results -----
        print("Step 5: Load COLMAP reconstruction")
        images = colmap_reader.read_images_text(text_dir / "images.txt")
        points3d = colmap_reader.read_points3d_text(text_dir / "points3D.txt")
        colmap_reader.read_cameras_text(text_dir / "cameras.txt")
        print(f"  Images: {len(images)}, 3D points: {len(points3d)}")

        # ----- 6: DeepLab segmentation -----
        print("Step 6: DeepLab semantic segmentation")
        seg_dir.mkdir(exist_ok=True)

        sorted_names = sorted(images.keys(), key=lambda k: images[k]["name"])
        image_paths = [image_dir / images[k]["name"] for k in sorted_names]

        segmentor = DeepLabSegmentor(deeplab_cfg["model"], deeplab_cfg["device"])

        batch_size = deeplab_cfg["batch_size"]
        for i in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[i : i + batch_size]
            batch_ids = sorted_names[i : i + batch_size]
            seg_maps = segmentor.segment_batch(batch_paths)
            for kid, seg_map in zip(batch_ids, seg_maps):
                name = images[kid]["name"]
                save_path = seg_dir / Path(name).with_suffix(".npy").name
                np.save(save_path, seg_map)
            print(f"  Segmented {i + len(batch_paths)}/{len(image_paths)}")

        # ----- 7: Semantic fusion -----
        print("Step 7: Fuse 2D semantics into 3D points")
        xyz, colors, labels = fuse_points3d(
            points3d,
            images,
            seg_dir,
            min_track_length=fusion_cfg["min_track_length"],
        )
        print(f"  Fused {len(xyz)} points with semantic labels")

        # ----- 8: Output PLY -----
        print("Step 8: Save PLY")
        out_path = Path(fusion_cfg["output_ply"])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        write_ply(out_path, xyz, colors, labels, CITYSCAPES_CLASSES)

        print_class_stats(labels, CITYSCAPES_CLASSES)
        print("\nDone!")
