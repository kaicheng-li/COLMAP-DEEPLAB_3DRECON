"""
Download a short KITTI raw data drive and extract left color images.

Usage:
    python scripts/download_kitti_raw.py
    python scripts/download_kitti_raw.py --drive 0018 --frames 30
"""

import argparse
import zipfile
import shutil
import os
from pathlib import Path
import requests


S3_BASE = "https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data"

# Short drives with ~20-40 frames each (city residential scenes)
KNOWN_DRIVES = {
    "0018": {"date": "2011_09_26", "frames": 30, "desc": "city residential"},
    "0019": {"date": "2011_09_26", "frames": 20, "desc": "city residential"},
    "0020": {"date": "2011_09_26", "frames": 20, "desc": "city residential"},
    "0022": {"date": "2011_09_26", "frames": 40, "desc": "city"},
}


def download_with_progress(url: str, dest: Path):
    print(f"Downloading {dest.name} ...")
    resp = requests.get(url, stream=True, timeout=30)
    resp.raise_for_status()
    total = int(resp.headers.get("content-length", 0))
    downloaded = 0
    with open(dest, "wb") as f:
        for chunk in resp.iter_content(chunk_size=8192 * 1024):
            if chunk:
                f.write(chunk)
                downloaded += len(chunk)
                if total:
                    pct = downloaded / total * 100
                    mb = downloaded / 1024 / 1024
                    total_mb = total / 1024 / 1024
                    print(f"\r  {mb:.0f}/{total_mb:.0f} MB ({pct:.0f}%)", end="")
    print()


def extract_left_color(zip_path: Path, output_dir: Path, max_frames: int):
    """Extract image_00 (left color) PNGs from the sync zip."""
    output_dir.mkdir(parents=True, exist_ok=True)
    extracted = 0

    with zipfile.ZipFile(zip_path) as zf:
        all_files = zf.namelist()
        # Find image_00 data files
        cam_files = sorted(
            n for n in all_files
            if "image_00" in n and n.endswith(".png")
        )
        print(f"Found {len(cam_files)} left color images in zip")

        for name in cam_files[:max_frames]:
            out_name = Path(name).name
            with zf.open(name) as src, open(output_dir / out_name, "wb") as dst:
                shutil.copyfileobj(src, dst)
            extracted += 1

    print(f"Extracted {extracted} images to {output_dir}/")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--drive", default="0018", choices=list(KNOWN_DRIVES.keys()))
    parser.add_argument("--frames", type=int, default=30)
    parser.add_argument("--output", default="data/raw/images")
    args = parser.parse_args()

    info = KNOWN_DRIVES[args.drive]
    drive_id = f"{info['date']}_drive_{args.drive}"
    url = f"{S3_BASE}/{drive_id}/{drive_id}_sync.zip"
    output_dir = Path(args.output)

    print(f"Downloading KITTI raw drive {args.drive} ({info['desc']})")
    print(f"URL: {url}")

    zip_path = Path(f"{drive_id}_sync.zip")
    if zip_path.exists():
        print(f"Using existing {zip_path}")
    else:
        download_with_progress(url, zip_path)

    extract_left_color(zip_path, output_dir, args.frames)

    # Cleanup
    os.remove(zip_path)
    print(f"Removed {zip_path}")
    print(f"\nReady! Run: python src/main.py")


if __name__ == "__main__":
    main()
