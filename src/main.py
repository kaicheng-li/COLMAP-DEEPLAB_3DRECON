"""
入口：python src/main.py --config config.yaml
"""

import argparse
import yaml
from .pipeline import Pipeline


def main():
    parser = argparse.ArgumentParser(description="COLMAP + DeepLab 智驾三维重建")
    parser.add_argument("--config", default="config.yaml", help="配置文件路径")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    pipeline = Pipeline(cfg)
    pipeline.run()


if __name__ == "__main__":
    main()
