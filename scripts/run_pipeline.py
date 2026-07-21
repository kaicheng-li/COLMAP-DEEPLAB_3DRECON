"""
便捷启动脚本。

用法:
    python scripts/run_pipeline.py
    python scripts/run_pipeline.py --config my_config.yaml
    python scripts/run_pipeline.py --image_dir ./my_data/images
"""

import argparse
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--image_dir", default=None)
    args = parser.parse_args()

    cmd = [sys.executable, "-m", "src.main", f"--config={args.config}"]

    if args.image_dir:
        # 通过环境变量传入图像目录，pipeline 从配置读取
        import yaml

        with open(args.config) as f:
            cfg = yaml.safe_load(f)
        cfg["data"]["image_dir"] = str(Path(args.image_dir).resolve())
        import tempfile

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".yaml", delete=False
        ) as f:
            yaml.dump(cfg, f)
            tmp_path = f.name
        cmd = [sys.executable, "-m", "src.main", f"--config={tmp_path}"]

    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
