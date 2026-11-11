<div align="center">

# ICM Visual SLAM

### Fusing Direct and Indirect Visual Odometry for SLAM: An ICM-Based Framework

[![Paper](https://img.shields.io/badge/Paper-WEVJ%202025-blue)](https://doi.org/10.3390/wevj16090510)
[![DOI](https://img.shields.io/badge/DOI-10.3390%2Fwevj16090510-informational)](https://doi.org/10.3390/wevj16090510)
[![Code license: MIT](https://img.shields.io/badge/code-MIT-green)](LICENSE)
[![Docs license: CC BY 4.0](https://img.shields.io/badge/docs%20%26%20figures-CC%20BY%204.0-lightgrey)](LICENSE-DOCS)
![Python 3.10](https://img.shields.io/badge/python-3.10-blue)

Official code of the paper published in *World Electric Vehicle Journal* 2025, 16(9), 510.

**Jeremias Gaia, Javier Gimenez, Eugenio Orosco, Francisco Rossomando, Carlos Soria, Fernando Ulloa-Vásquez**
Instituto de Automática (INAUT), UNSJ–CONICET, Argentina · Universidad Tecnológica Metropolitana, Chile

<img src="docs/images/fig1_system_overview.png" width="85%" alt="System overview: RGB-D frames feed a feature-based VO and a direct VO; an ICM module fuses both with a local map."/>

</div>

---

> **If you use this code or build on this work, please cite our paper** (see [Citation](#citation)).

## Table of contents

1. [What is this?](#what-is-this)
2. [How it works](#how-it-works)
3. [Results](#results)
4. [Repository structure](#repository-structure)
5. [Installation](#installation)
6. [Reproducing the experiments](#reproducing-the-experiments)
7. [Configuration reference](#configuration-reference)
8. [Known limitations and notes](#known-limitations-and-notes)
9. [Citation](#citation) (this work and MiDaS)
10. [License](#license)
11. [Acknowledgments and third-party code](#acknowledgments-and-third-party-code)

## What is this?

Losing localization in GNSS-denied environments can compromise a robot's mission. Visual odometry (VO) is a cheap way to
localize, but the two classic families fail in opposite situations:

| Paradigm | Works well when | Fails when |
|---|---|---|
| **Direct VO** (minimizes photometric error) | Low-texture scenes with some image gradient | Brightness changes between frames |
| **Indirect / feature-based VO** (ORB features + motion-only bundle adjustment) | Textured scenes, lighting changes | Few or no reliable features (wrong data association, tracking loss) |

This repository implements a **modular fusion framework** that runs both VO systems in parallel on RGB-D input and fuses
their outputs with **Iterated Conditional Modes (ICM)**, an efficient algorithm that maximizes the posterior probability
of a Markov random field. The fusion is *uncertainty-aware*: each odometry source gets a gain that decreases when its own
estimated uncertainty grows, so the system keeps tracking even when one of the two sources fails completely.

**Contributions**

- A modular approach for the unified fusion of direct and feature-based odometry that reduces tracking failure in difficult conditions.
- Novel potential functions that enable **6-DoF pose estimation with ICM** (odometry, continuity and map-observation potentials).
- **Adaptive gains** derived from the Hessian-based uncertainty of each VO module.
- An **adaptive pixel-selection strategy** for the direct module, based on texture descriptors (GLCM homogeneity, GLRLM short/long run emphasis) and a maximum-gradients image, to survive high-contrast outdoor scenes.

The pipeline was validated on six sequences of the TUM RGB-D benchmark and in field tests with an Intel RealSense D435i, indoors
and outdoors on an electric vehicle (Sero Electric Sedán) at an average speed of 2.7 m/s.

## How it works

Each RGB-D frame goes through two independent VO modules. The direct module additionally produces 2000 observations that are
turned into a point cloud; a map handler maintains a *local map* (used for computations) and a *global map* (used for visualization).

<div align="center">
<img src="docs/images/fig2_icm_two_phase.png" width="80%" alt="Two-phase ICM process: initialization (iteration 0) and N refinement iterations."/>
</div>

**1. Pose and potentials.** The camera pose is `x_t = [x, y, z, φ, θ, ψ]`. The objective is a weighted sum of potentials:

| Potential | Role | Equation in the paper |
|---|---|---|
| Odometry (one per VO source) | Keeps the relative motion `x_t − x_{t−1}` close to the one measured by the VO | Eq. (7) |
| Continuity | Penalizes abrupt changes between consecutive motions, robust to outliers | Eq. (9) |
| Observations | Aligns the current point cloud with the local map | Eq. (10) |

**2. ICM iteration 0 (online initialization).** While exploring, only past and present data exist, so each pose `x_t` is
obtained by minimizing the sum of the direct-odometry, feature-odometry, continuity and observation terms (Eq. 13).

**3. ICM iterations N (refinement).** Once exploration ends, a sweep over all states re-optimizes each pose using past, present
**and future** potentials (Eq. 14-15, Algorithm 2).

**4. Adaptive gains.** From the inverse Hessian of each VO module's last iteration, an uncertainty measure
`σ_ξ = (∏ √v_i)^(1/n)` is computed (Eq. 16) and mapped to a gain `K_odo = exp(α · σ_ξ^β)` (Eq. 17) with `α = −2`, `β = 0.3`.
High uncertainty means a low gain, so the other odometry takes over. In the code:

```python
syst_k_direct_odo   = np.exp(SYST_ALFA * np.power(dir_unc_measure, SYST_BETA))
syst_k_indirect_odo = np.exp(SYST_ALFA * np.power(ind_unc_measure, SYST_BETA))
```

## Results

### TUM RGB-D benchmark

Absolute trajectory error (ATE) after Horn alignment, computed with the dataset's evaluation tool (Table 1 of the paper).
All values are in meters.

| Sequence | RMSE [m] | Mean [m] | Median [m] | Std [m] | Min [m] | Max [m] |
|---|---:|---:|---:|---:|---:|---:|
| `fr1/plant` | 0.5567 | 0.4989 | 0.4895 | 0.2470 | 0.0185 | 1.0784 |
| `fr2/desk` | 0.4344 | 0.3900 | 0.3743 | 0.1914 | 0.0321 | 0.7947 |
| `fr3/structure_texture` | 0.0296 | 0.0275 | 0.0266 | 0.0108 | 0.0035 | 0.0619 |
| `fr3/structure_notexture` | 0.1933 | 0.1795 | 0.1821 | 0.0715 | 0.0692 | 0.4366 |
| `fr3/nostructure_texture` | 0.0574 | 0.0529 | 0.0486 | 0.0222 | 0.0041 | 0.1155 |
| `fr3/nostructure_notexture` | 0.3361 | 0.3121 | 0.2990 | 0.1246 | 0.1115 | 0.5243 |

The ICM refinement consistently reduces the point-wise mean cost (Eq. 20, Table 2 of the paper; dimensionless), e.g. for
`fr3/structure_texture` from 1.5861×10⁻⁴ at iteration 0 to 3.8727×10⁻⁶ after N iterations.

### Robustness when feature-based VO fails

In texture-less sequences the feature-based module (green) produces wrong or no estimates. Its uncertainty rises, its gain
drops, and the ICM output (blue) follows the direct odometry (red) instead of losing track.

<div align="center">
<img src="docs/images/fig6a_tum_structure_notexture.png" width="48%" alt="fr3/structure_notexture: direct, feature-based and ICM trajectories"/>
<img src="docs/images/fig6b_tum_nostructure_notexture.png" width="48%" alt="fr3/nostructure_notexture: direct, feature-based and ICM trajectories"/>
</div>

<p align="center"><em>Left: fr3/structure_notexture. Right: fr3/nostructure_notexture (the feature-based module fails completely). Red: direct VO, green: feature-based VO, blue: ICM.</em></p>

### Field tests (Intel RealSense D435i)

**Indoor** (closed loop inside INAUT): ICM suppresses the noise of the feature-based odometry and the trajectory is consistent with the floor plan.

<div align="center">
<img src="docs/images/fig7b_indoor_trajectory.png" height="340" alt="Indoor trajectories"/>
<img src="docs/images/fig8_indoor_maps.png" height="340" alt="Reconstructed indoor global and local maps"/>
</div>

**Outdoor** (electric vehicle, FI-UNSJ campus, average speed 2.7 m/s): the method stays localized under strong lighting changes.

<div align="center">
<img src="docs/images/fig10a_outdoor_route.png" height="340" alt="Outdoor route"/>
<img src="docs/images/fig10b_outdoor_trajectory.png" height="340" alt="Outdoor trajectories"/>
</div>

For the full discussion and the remaining figures, see the [paper](https://doi.org/10.3390/wevj16090510).

## Repository structure

```
ICM-visual-slam/
├── TUM_DATASET_IA_KalmanF_test.py   # Main script: TUM RGB-D experiments (paper, Section 3.1)
├── DATASET_IA_KalmanF_test.py       # Field tests on recorded RealSense data (.npy); optional MiDaS depth completion (patch-wise Kalman fusion)
├── DATASET_IA_test.py               # Field tests, earlier variant (MiDaS depth fused with fixed 0.6 / 0.4 weights)
├── DATASET_test.py                  # Field tests, base variant (sensor depth only)
├── poseEstLib_Direct_Indirect.py    # Direct VO (photometric), pixel selection, feature matching, adaptive thresholds
├── poseEstLib_Direct_Indirect_V_Videos.py  # Same library adapted to video input
├── BundleAdjustmentLib.py           # Motion-only bundle adjustment for the feature-based VO (returns the Hessian)
├── ICMTools_3D_corregido.py         # 6-DoF ICM: potentials, Jacobians and getICMpose3D / getICMpose3D_w_obs
├── ICMTools_nth_iter_tools.py       # Tools for the N-iteration refinement phase
├── ICM_indirect_pose_est.py         # ICM smoothing (odometry + continuity) of the feature-based VO output
├── mapTools_V3.py / mapTools_KF.py  # Local/global point-cloud map handler (spatial hashing)
├── Busqueda_HASH.py                 # Spatial-hash nearest-neighbour search used by the observation potential
├── framesClasses.py                 # Frame class with image pyramids and ORB keypoints
├── matchesLib.py                    # ORB matching with ratio and symmetry tests
├── tumDatasetTools.py               # TUM RGB-D helpers (file lists, timestamp association)
├── MyRealsenseLibOpt.py             # RealSense capture, gradient-based pixel utilities
├── rellenoSIN_kf.py / rellenoCON_kf_ACELERADO.py  # Depth hole filling with MiDaS (without / with Kalman fusion)
├── plotTools.py, PlotTrajectoriesWithGT.py  # Trajectory plots and comparison against ground truth
├── utils.py, hubconf.py, midas/, tf/, mobile/  # MiDaS monocular depth network and helpers (third party, see below)
├── weights/                         # MiDaS weights from isl-org/MiDaS releases (NOT versioned, see Installation)
├── docs/images/                     # Figures used in this README (from the paper)
├── requirements.txt
├── THIRD_PARTY_NOTICES.md   # MiDaS attribution and license
├── CITATION.cff
├── LICENSE            (code, MIT)
└── LICENSE-DOCS       (paper figures and documentation, CC BY 4.0)
```

## Installation

### Tested environment

All the code in this repository was developed and run inside an **Anaconda virtual environment** (Python 3.10) on a single machine:

| Component | Specification |
|---|---|
| CPU | Intel Core i9-10900 @ 2.80 GHz (10 cores / 20 threads) |
| RAM | 31 GiB |
| GPU | None used: integrated Intel UHD Graphics 630, no CUDA (everything ran on CPU) |
| OS | Ubuntu 22.04.5 LTS (Linux kernel 6.8) |
| Python | 3.10 (Anaconda environment) |
| Main libraries | NumPy 2.2.6, SciPy 1.15.3, Numba 0.65.1, OpenCV (contrib) 4.13.0, Open3D 0.19.0, scikit-learn 1.7.2, scikit-image 0.25.2, Matplotlib 3.10.8, pytransform3d 3.14.2, imutils 0.5.4, PyTorch 1.13.0, timm 0.6.12, pyrealsense2 2.58.1 |

A GPU is optional: the TUM experiments run with `with_AI = False`.

### Setup

```bash
git clone https://github.com/JeremiasGaia/ICM-visual-slam.git
cd ICM-visual-slam

conda create -n icm-slam python=3.10 -y
conda activate icm-slam
pip install --upgrade pip
pip install -r requirements.txt
```

### MiDaS weights

The monocular depth network (and its pretrained weights) comes from **[isl-org/MiDaS](https://github.com/isl-org/MiDaS)**
(see [Citing MiDaS](#citing-midas)). The weights are **not** stored in this repository: they are published in the
[MiDaS releases](https://github.com/isl-org/MiDaS/releases) and must be downloaded into `weights/`.

`TUM_DATASET_IA_KalmanF_test.py` loads the OpenVINO MiDaS model at start-up (even though depth completion is disabled for
TUM), so the two files must exist in `weights/`:

```bash
mkdir -p weights && cd weights
BASE=https://github.com/isl-org/MiDaS/releases/download/v3_1
wget $BASE/openvino_midas_v21_small_256.xml
wget $BASE/openvino_midas_v21_small_256.bin
cd ..
```

Other MiDaS checkpoints (`dpt_*.pt`, `midas_v21_*.pt`) are only needed if you change `model_type`; the expected file names are
listed in `midas/model_loader.py` and each one is available from the same [MiDaS releases](https://github.com/isl-org/MiDaS/releases)
(see the MiDaS README for the link of every model).

### Datasets

Download the six TUM RGB-D sequences used in the paper from <https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download>
and extract them in a folder of your choice:

```bash
mkdir -p ~/Datasets && cd ~/Datasets
for s in freiburg1/rgbd_dataset_freiburg1_plant \
         freiburg2/rgbd_dataset_freiburg2_desk \
         freiburg3/rgbd_dataset_freiburg3_structure_texture_far \
         freiburg3/rgbd_dataset_freiburg3_structure_notexture_far \
         freiburg3/rgbd_dataset_freiburg3_nostructure_texture_far \
         freiburg3/rgbd_dataset_freiburg3_nostructure_notexture_far; do
  wget https://cvg.cit.tum.de/rgbd/dataset/$s.tgz && tar xzf $(basename $s).tgz
done
```

The RealSense recordings used for the field tests (INAUT indoor, UNSJ campus outdoor) are not public. They can be requested
from the corresponding author (see the paper's *Data Availability Statement*).

## Reproducing the experiments

### 1. TUM RGB-D (Table 1 of the paper)

The scripts are configured by editing variables inside the `if __name__ == "__main__":` block (there is no command-line interface yet).
In `TUM_DATASET_IA_KalmanF_test.py`:

1. Set `img_dataset_path` (and the matching `savefiles_prefix`) to the sequence folder. Several sequences are provided as commented-out pairs, uncomment the one you want. The path must end with `/`. The camera intrinsics (fr1 / fr2 / fr3) are chosen automatically from the folder name.
2. Set `savefiles = True` to store the results, and make sure the output folder exists:
   ```bash
   mkdir -p EstimationResults
   ```
3. Run:
   ```bash
   python TUM_DATASET_IA_KalmanF_test.py
   ```

The run opens an OpenCV window with the current frame, and when it finishes it plots the direct (red), feature-based (green)
and ICM (blue) trajectories. With `savefiles = True` it writes to `EstimationResults/`:

| File | Content |
|---|---|
| `trayectoria_<prefix>_NO_AI.txt` | ICM trajectory in TUM format (`timestamp tx ty tz qx qy qz qw`) |
| `poses_{direct,indirect,icm}_<prefix>_NO_AI.npy` | 4×4 poses of each estimator |
| `poses_*_itN_<prefix>_NO_AI.npy` | State vectors used by the N-iteration phase |
| `poses_{direct,indirect}_unc_<prefix>_NO_AI.npy` | Uncertainty measures (σ_ξ) of each VO module |
| `MapPoints_<prefix>_NO_AI.npy` | Global map point cloud |
| `profiling_<prefix>_NO_AI.prof` | `cProfile` timing |

### 2. Absolute trajectory error

Evaluate the generated trajectory file with the official TUM tool
([`evaluate_ate.py`](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/tools), also available in the `rgbd_benchmark_tools` repository):

```bash
python evaluate_ate.py ~/Datasets/rgbd_dataset_freiburg3_structure_texture_far/groundtruth.txt \
       EstimationResults/trayectoria_rgbd_dataset_freiburg3_structure_texture_far_PAPER_NO_AI.txt \
       --verbose --plot ate.png
```

This gives RMSE, mean, median, std, min and max in meters, as reported in Table 1.

### 3. Field tests with RealSense recordings

`DATASET_IA_KalmanF_test.py`, `DATASET_IA_test.py` and `DATASET_test.py` read recorded RGB-D frames stored as `.npy` files
(glob pattern in `img_dataset_path`). Edit the path and `savefiles_prefix` in the same way as above and run the script.
`MyRealsenseLibOpt.py` contains the RealSense capture helpers (requires `pyrealsense2` and the camera for live use).

### 4. Plots against ground truth

`PlotTrajectoriesWithGT.py` loads saved `poses_icm_<prefix>_AI_Depth.npy` poses and the dataset's `groundtruth.txt`
to plot both trajectories. It has no `__main__` block: set `img_dataset_path`, `savefiles_prefix` and `save_dir` at the top of the file
(and the `_AI_Depth` / `_NO_AI` suffix in the `np.load` line) to match your results.

## Configuration reference

All main hyper-parameters are constants near the top of `TUM_DATASET_IA_KalmanF_test.py`:

| Parameter | Value | Meaning |
|---|---:|---|
| `SYST_ALFA` (α) | −2 | Sensitivity of the gain to the uncertainty (Eq. 17) |
| `SYST_BETA` (β) | 0.3 | Shape of the gain-uncertainty dependency (Eq. 17) |
| `SYST_K_CONT` | 10 | Gain of the continuity potential |
| `SYST_K_OBS` | 1 | Gain of the observation potential (`0` disables the map term) |
| `SYST_K_HEIGTH` | 0 | Gain of the height potential (unused in the paper) |
| `FEAT_K_ODO`, `FEAT_K_CONT` | 1, 10 | Gains of the ICM smoothing of the feature-based VO |
| `MIN_POINTS` | 2000 | Minimum number of pixels selected by the direct VO |
| `SECTION_HEIGHT` / `SUBSECTION_HEIGHT` | 16 / 8 px | Patch sizes of the pixel selector (adapted online) |
| `GLOBAL_THRESHOLD` / `MAX_GLOBAL_THRESHOLD` | 50 / 100 | Gradient threshold range for pixel selection (adapted online) |
| `LOCAL_MAP_FIFO_SZ` | 1 | Number of observation sets kept in the local map |
| `opt_iterations` | 10 | Maximum iterations of the direct pose optimization |
| `with_AI` | `False` | Enables MiDaS depth completion fused with the sensor depth (available in the scripts; `False` by default) |

## Known limitations and notes

- ICM converges to the local optimum closest to the initial state, so the final quality depends on the initialization (iteration 0).
- Loop closure is not implemented yet. It is listed as future work in the paper, together with fusion with LiDAR and wheel odometry.
- The scripts contain absolute paths of the authors' machine in commented-out lines and in the default `img_dataset_path`. Edit them before running.
- The pipeline is written in Python (Numba, multiprocessing) instead of C++ to keep it portable and under full control.
- Comments and some identifiers are in Spanish (`relleno` = hole filling, `trayectoria` = trajectory).

## Citation

If you use this code, the method or the figures, please cite:

```bibtex
@article{gaia2025fusing,
  title   = {Fusing Direct and Indirect Visual Odometry for SLAM: An ICM-Based Framework},
  author  = {Gaia, Jeremias and Gimenez, Javier and Orosco, Eugenio and Rossomando, Francisco and Soria, Carlos and Ulloa-V{\'a}squez, Fernando},
  journal = {World Electric Vehicle Journal},
  volume  = {16},
  number  = {9},
  pages   = {510},
  year    = {2025},
  publisher = {MDPI},
  doi     = {10.3390/wevj16090510},
  url     = {https://doi.org/10.3390/wevj16090510}
}
```

GitHub also offers a ready-made citation through the **"Cite this repository"** button (see [`CITATION.cff`](CITATION.cff)).

### Citing MiDaS

This work builds on **MiDaS** (<https://github.com/isl-org/MiDaS>, Intel ISL, MIT License). The network code in `midas/`, `tf/`,
`mobile/`, `hubconf.py` and `utils.py` is taken from that repository, and all the pretrained weights used here are downloaded from
its releases. If you use the depth-completion part of this project, please also cite the MiDaS authors, as they request:

```bibtex
@article{Ranftl2022,
  author  = {Ren\'{e} Ranftl and Katrin Lasinger and David Hafner and Konrad Schindler and Vladlen Koltun},
  title   = {Towards Robust Monocular Depth Estimation: Mixing Datasets for Zero-Shot Cross-Dataset Transfer},
  journal = {IEEE Transactions on Pattern Analysis and Machine Intelligence},
  year    = {2022},
  volume  = {44},
  number  = {3}
}

@article{birkl2023midas,
  title   = {MiDaS v3.1 -- A Model Zoo for Robust Monocular Relative Depth Estimation},
  author  = {Reiner Birkl and Diana Wofk and Matthias M{\"u}ller},
  journal = {arXiv preprint arXiv:2307.14460},
  year    = {2023}
}
```

If you use a DPT-based model, MiDaS also asks to cite *Ranftl, Bochkovskiy and Koltun, "Vision Transformers for Dense Prediction", ICCV 2021*.

This work extends the ICM localization and mapping framework of Gimenez et al., references [29] and [30] of the paper.

## License

- **Source code**: [MIT License](LICENSE). You may use, modify and redistribute it freely, keeping the copyright notice.
- **Paper figures and documentation** (`docs/`, this README): [Creative Commons Attribution 4.0 (CC BY 4.0)](LICENSE-DOCS), the same license as the original article. Reuse is allowed **provided you give appropriate credit by citing the paper**.
- Third-party components keep their own licenses (see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)).

In both cases we kindly ask that any publication, thesis or derived software that uses this work **cites the paper** above.

## Acknowledgments and third-party code

- [MiDaS](https://github.com/isl-org/MiDaS) (Intel ISL, MIT License): monocular depth estimation code (`midas/`, `tf/`, `mobile/`, `hubconf.py`, `utils.py`) and pretrained weights, used to complete missing depth values. See [Citing MiDaS](#citing-midas) and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
- [TUM RGB-D benchmark](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) (Sturm et al., IROS 2012): evaluation dataset and tools; `tumDatasetTools.py` is adapted from the benchmark's scripts.
- [Intel RealSense SDK](https://github.com/IntelRealSense/librealsense): D435i camera used for the field tests.
- The Instituto de Automática (INAUT, UNSJ–CONICET) and the Facultad de Ingeniería (UNSJ) provided the facilities and the electric vehicle for the field experiments.

For questions, contact the corresponding author: Jeremias Gaia (`jgaia@inaut.unsj.edu.ar`).
