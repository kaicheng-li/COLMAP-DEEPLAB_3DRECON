# COLMAP + DeepLab 三维重建 — 智驾高精地图

将 COLMAP（运动恢复结构）与 DeepLabV3（语义分割）结合，对车载相机采集的街道图像序列进行三维重建，并输出**带语义标签的高精地图点云**。

## Pipeline

```text
┌─────────────┐     ┌──────────────┐     ┌────────────────┐
│  COLMAP SfM  │ ──→ │  DeepLabV3   │ ──→ │  2D→3D 语义融合  │
│  (稀疏/稠密)  │     │  Cityscapes  │     │  + PLY 输出    │
└─────────────┘     └──────────────┘     └────────────────┘
```

1. **COLMAP**: SIFT 特征提取 → 序列匹配 → SfM 稀疏重建（可选手动稠密 MVS）
2. **DeepLabV3**: 基于 torchvision Cityscapes 预训练模型，逐图像语义分割（19 类）
3. **语义融合**: 利用 COLMAP 的 track 信息（2D-3D 对应关系），对每个 3D 点在所有观测图像中投票决定语义类别
4. **输出**: 带语义颜色的 PLY 点云文件 + 类分布统计

## 环境要求

| 依赖 | 说明 |
|------|------|
| COLMAP | [官方安装指南](https://colmap.github.io/install.html)，需加入 PATH |
| Python 3.9+ | |
| PyTorch / torchvision | 用于 DeepLabV3 推理 |
| (可选) CUDA | GPU 加速语义分割 |

## 快速开始

### 1. 安装 Python 依赖

```bash
pip install -r requirements.txt
```

### 2. 下载测试数据

```bash
# 从 KITTI Odometry 下载序列 00 前 50 帧左目图像
python scripts/download_kitti_sample.py

# 或指定本地已下载的 zip
python scripts/download_kitti_sample.py --local_zip D:/data/data_odometry_color.zip --frames 100
```

也可将自定义行车图像放入 `data/raw/images/`，支持 `.jpg` / `.png`。

### 3. 修改配置

编辑 `config.yaml`，主要关注：

- `colmap.device`: 如无 GPU 设为 `cpu`
- `colmap.matching_method`: 行车序列固定为 `sequential`，无序图像用 `exhaustive`
- `colmap.run_dense`: 是否运行稠密重建（较慢）

### 4. 运行

```bash
python src/main.py
# 或
python scripts/run_pipeline.py
# 或指定数据目录
python scripts/run_pipeline.py --image_dir ./my_data/images
```

### 5. 查看结果

输出 PLY 文件在 `results/semantic_map.ply`，可用 MeshLab / CloudCompare / Open3D 等工具查看。

## 项目结构

```text
├── config.yaml                   # 全局配置
├── requirements.txt
├── README.md
├── src/
│   ├── main.py                   # 入口
│   ├── pipeline.py               # Pipeline 编排
│   ├── colmap_runner.py          # COLMAP CLI 调用
│   ├── colmap_reader.py          # COLMAP 文本模型读取
│   ├── segmentor.py              # DeepLabV3 分割
│   ├── fusion.py                 # 2D→3D 语义融合
│   └── visualizer.py             # PLY 输出 + 统计
├── scripts/
│   ├── run_pipeline.py           # 便捷启动
│   └── download_kitti_sample.py  # 数据下载
├── data/
│   ├── raw/images/               # 输入图像
│   └── colmap/                   # COLMAP 工作空间
└── results/                      # 输出
```

## 语义类别（Cityscapes 19 类）

适用于自动驾驶城市场景：

road, sidewalk, building, wall, fence, pole, traffic_light, traffic_sign,
vegetation, terrain, sky, person, rider, car, truck, bus, train, motorcycle, bicycle

## 输出示例

PLY 文件每个点包含：`x y z r g b semantic_label`

- `x y z`: 三维坐标
- `r g b`: 语义颜色（Cityscapes 标准色盘）
- `semantic_label`: 整数类别 ID（0-18）

终端会打印各类别的点数占比统计。
