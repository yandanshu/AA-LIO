# AA-LIO: Axis-Aware LiDAR-Inertial Odometry for Dynamic and Geometrically Degenerate Road Tunnels

[![arXiv](https://img.shields.io/badge/arXiv-2612.26110-b31b1b.svg)](https://arxiv.org/abs/2612.26110)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-FFD21E.svg)](https://huggingface.co/yandanshu/AA-LIO)
[![License](https://img.shields.io/badge/License-BSD_3--Clause-blue.svg)](LICENSE)

Official implementation of **AA-LIO**, a real-time, pure-CPU LiDAR-Inertial Odometry system tailored for high-speed, geometrically degenerate, and traffic-dense road tunnels.



https://github.com/user-attachments/assets/049b97d5-8754-488f-b67a-d9be6759f972



<!-- <p align="center">
  <img src="docs/Fig_qualitative.png" width="52%" alt="Qualitative illustration of AA-LIO"/>
</p> -->

## System Overview

Built upon the bump-image-enhanced voxel map and intensity extension of [BIEVR-LIO](https://github.com/ethz-asl/BIEVR-LIO) / COIN-BIEVR, AA-LIO automatically activates an axis-aware tunnel branch upon entering a tunnel:

1. **Online Tunnel Determination**: Lightweight 4-layer CNN on dual-channel $32 \times 256$ spherical range images with a hysteresis state machine.
2. **Local Circular-Arc Tunnel Axis Estimation**: Estimates a 2-DoF circular-arc axis $(\hat{\phi}, \hat{\kappa})$ in a trajectory-derived local slope plane using Huber-robust nonlinear least squares.
3. **Curved Cross-Section Dynamic Point Filtering**: Projects each scan along the estimated circular-arc axis onto a $128 \times 256$ ($0.1\text{ m}$) cross-section grid and removes dynamic traffic in a single scan via lightweight YOLO26 segmentation (`models/cross_section_seg.onnx`).
4. **Axial-Aware Grouped Weight Normalization**: Separates static geometric residuals into axial and non-axial groups relative to the local tunnel axis and normalizes both groups to equal total weight.
5. **4-DoF Gravity-Preserving Tightly-Coupled State Estimation**: Projects linearized LiDAR Gauss-Newton factors onto the 4-DoF yaw + 3D translation subspace orthogonal to local roll/pitch inside an iSAM2 factor graph, suppressing long-range altitude drift.

<p align="center">
  <img src="docs/Fig1_pipeline.png" width="70%" alt="AA-LIO system pipeline"/>
</p>
<p align="center">
  <img src="docs/Fig_axis_geometry.png" width="72%" alt="Swept-tunnel geometry and local axis estimation"/>
</p>

## Benchmark Highlights

Evaluated against **9 state-of-the-art LIO/SLAM baselines** across **17 real-world road tunnel sequences** (3 GEODE Urban Tunnel + 14 HK-MEMS Tunnel), AA-LIO achieves the highest accuracy on every sequence with zero divergence while running strictly on CPU:

| Dataset | Metric | AA-LIO (Ours) | Pure-CPU Runtime |
| :--- | :--- | :---: | :---: |
| **GEODE** (3 seqs, VLP-16) | 3D APE / Altitude RMSE | **20.27–70.70 m** / **1.38–1.80 m** | **9.25 ms / frame** |
| **HK-MEMS** (14 seqs, M1 MEMS) | Mean 2D APE / Altitude RMSE | **24.28 m** (4.41–73.44 m) / **4.35–21.98 m** | **17.62 ms / frame** |
| **Cross-Tunnel** (8 unseen tunnels) | Det. Acc. / Dynamic Seg. mIoU | **94.92%** / **94.71%** | — |

<p align="center">
  <img src="docs/Fig_baseline_comparison.png" width="90%" alt="2D trajectory and altitude comparison against baselines"/>
</p>

## Repository Structure

```text
AA-LIO/
├── BIEVR/                  # Core C++20 library & unit tests (bievr_core_tests)
├── interfaces/
│   ├── ros_common/         # Shared ROS conversion utilities
│   └── ros1/               # ROS1 package (aa_lio_ros): nodes, launch files & RViz configs
├── config/
│   ├── params.yaml         # Core algorithm & tunnel module parameters
│   └── sensor_configs/     # Sensor configs (alpha.yaml for GEODE, hk_mems.yaml for HK-MEMS, etc.)
├── models/
│   ├── tunnel_classifier.onnx   # Pretrained 4-layer tunnel determination CNN (185 KB)
│   └── cross_section_seg.onnx   # Pretrained YOLO26 cross-section segmentation model (6.0 MB)
├── scripts/                # Training & ONNX export scripts for both lightweight models
└── docs/                   # Paper figures
```

## Dependencies

- **OS & ROS**: Ubuntu 20.04 with ROS Noetic (`roscpp`, `rosbag`, `sensor_msgs`, `nav_msgs`, `visualization_msgs`, `tf`, `tf_conversions`, `image_transport`)
- **Compiler**: C++20-capable GCC (GCC 9+)
- **Core C++ Libraries**:
  - Eigen3, OpenCV, PCL, Intel TBB, yaml-cpp, libpng, libtiff
  - [GTSAM](https://gtsam.org/) (for iSAM2 tightly-coupled backend)
  - [ONNX Runtime (C++ CPU)](https://github.com/microsoft/onnxruntime/releases) — AA-LIO runs purely on CPU (no GPU required)
  - Ceres Solver (optional, only if switching `backend.type` to `ceres`)

## Build

Download the [ONNX Runtime C++ CPU release](https://github.com/microsoft/onnxruntime/releases) (e.g., `v1.19.2`), clone this repository into a Catkin workspace, and build with `catkin build`:

```bash
# 1. Download ONNX Runtime C++ CPU release
mkdir -p ~/aa_lio_ws/.deps && cd ~/aa_lio_ws/.deps
wget https://github.com/microsoft/onnxruntime/releases/download/v1.19.2/onnxruntime-linux-x64-1.19.2.tgz
tar -xzf onnxruntime-linux-x64-1.19.2.tgz

# 2. Clone and build AA-LIO
mkdir -p ~/aa_lio_ws/src && cd ~/aa_lio_ws/src
git clone https://github.com/yandanshu/AA-LIO.git
cd ~/aa_lio_ws
catkin build --cmake-args -DCMAKE_BUILD_TYPE=Release \
  -DONNXRUNTIME_ROOT=~/aa_lio_ws/.deps/onnxruntime-linux-x64-1.19.2
source devel/setup.bash
```

To run the C++ unit tests:

```bash
catkin run_tests bievr_lio --no-deps
```

## Quick Start

Pretrained ONNX weights are included in `models/` and referenced via relative paths in `config/params.yaml`, so no manual path edits are required.

### 1. GEODE (Urban Tunnel) Dataset
Download the [GEODE](https://github.com/PengYu-Team/GEODE_dataset) Urban Tunnel sequences (`01`–`03`) and run:

```bash
roslaunch aa_lio_ros run_geode.launch \
  sequence:=01 \
  data_root:=/path/to/GEODE/Urban_tunnel \
  rviz:=true
```

### 2. HK-MEMS (Tunnel) Dataset
Download the [HK-MEMS](https://github.com/RuanJY/HK_MEMS_Dataset) tunnel sequences (`at1`, `ct1`–`ct3`, `et1`–`et4`, `ht1`–`ht3`, `wt1`–`wt3`) and run:

```bash
roslaunch aa_lio_ros run_hk_mems.launch \
  sequence:=ht3 \
  data_root:=/path/to/HK_MEMS/bag/raw \
  rviz:=true
```

### 3. Custom Rosbag or Live Topics
```bash
# Offline rosbag
roslaunch aa_lio_ros run_bag.launch \
  sensor_config:=hk_mems \
  rosbag:=/path/to/your.bag \
  rviz:=true

# Online ROS topics
roslaunch aa_lio_ros run_topics.launch \
  sensor_config:=hk_mems \
  rviz:=true
```

## Training & Exporting the Lightweight Models

Training and ONNX export scripts for both neural modules are provided under `scripts/`:
- **Tunnel Determination CNN**: `scripts/train_tunnel_classifier.py`, `scripts/export_tunnel_classifier.sh`
- **Cross-Section Dynamic Segmentation (YOLO26)**: `scripts/prepare_tunnel_segmentation.py`, `scripts/train_tunnel_segmentation.py`, `scripts/export_tunnel_segmentation.sh`

## Citation

If you find AA-LIO useful in your research, please cite:

```bibtex
@article{yan2026aalio,
  title={{AA-LIO}: Axis-Aware LiDAR-Inertial Odometry for Dynamic and Geometrically Degenerate Road Tunnels},
  author={Yan, Danshu and Zhao, Zhiguo},
  journal={arXiv preprint arXiv:2612.26110},
  year={2026}
}
```

## Acknowledgements

AA-LIO builds upon the bump-image-enhanced voxel map and open-source codebase of [BIEVR-LIO](https://github.com/ethz-asl/BIEVR-LIO) (ETH Zurich ASL), incorporates photometric intensity concepts from [COIN-LIO](https://github.com/ethz-asl/COIN-LIO) (with implementation reference from [COIN-BIEVR-unofficial](https://github.com/qiyu-lu/COIN-BIEVR-unofficial)), and uses [GTSAM](https://gtsam.org/), [ONNX Runtime](https://onnxruntime.ai/), and [Ultralytics YOLO26](https://github.com/ultralytics/ultralytics). We also sincerely thank the authors of the [HK-MEMS](https://github.com/RuanJY/HK_MEMS_Dataset) and [GEODE](https://github.com/PengYu-Team/GEODE_dataset) datasets for making their real-world road tunnel benchmarks publicly available.

## License

This project is released under the [BSD 3-Clause License](LICENSE).
