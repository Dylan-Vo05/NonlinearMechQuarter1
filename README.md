# Optimization and Simplification of Denoising Diffusion Models used in Inverse Design of Nonlinear Metamaterial

**DSC 180A Capstone, Quarter 1 Project** 

**Team:** Dylan Vo, Rohan Raval

**Mentors:** Prof. Igor Sfiligoi, Prof. Nicholas Boechler



## Overview

Mechanical metamaterials are structures designed so that their geometry determines how they behave under some stress. One of the challenges in working with these materials is finding a geometry that produces a specific nonlinear stress-strain curve. There can be multiple geometries that give similar results, and testing each one through simulations takes a lot of time and computational resources.

In a 2023 paper, Bastek and Kochmann approach this problem using a video denoising diffusion model. The model takes a stress-strain curve as input and generates a 2D unit-cell geometry along with a sequence of frames showing how the structure deforms under compression, like a video or a GIF.

**Quarter 1 goal:** Our main goal this quarter is to reproduce the framework presented in the paper, and additionally train a slimmer model which produces similar quality output. We plan to set up the required environment, prepare the data, run the pretrained model provided by the authors, and make sure the training pipeline can run from start to finish.


## Based On

This repository was forked from **[jhbastek/VideoMetamaterials](https://github.com/jhbastek/VideoMetamaterials)**, the official code for:

> J.-H. Bastek and D. M. Kochmann, "Inverse design of nonlinear mechanical metamaterials via video denoising diffusion models," *Nature Machine Intelligence*, 2023. [doi:10.1038/s42256-023-00762-x](https://www.nature.com/articles/s42256-023-00762-x)

Their implementation builds on Phil Wang's [video diffusion code](https://github.com/lucidrains/imagen-pytorch). The model, training loop and evaluation code (`src/`, `denoising_diffusion_pytorch/`, `abaqus/`) are the original authors' work, used under their MIT license. The GIFs in this repository (`pred_light.gif`, `pred_dark.gif`) are also the authors' results, not ours.

## Our Changes

- **`main.py`:** the authors' training script, set up for our cluster (`gloo` backend, short 1,000-step test runs). Change `run_name` for each run.
- **`main_modern.py`:** our main training script on the Cosmos AMD GPUs (`nccl` backend, 30,000 training steps, sampling every 10,000 steps, 256 predictions per target). We used it for the full-size 30k run and the two 1-ResNet-block runs (`num_resnet_blocks = 1`).
- **`slim_model/`:** trains and compares slimmer versions of the model (fewer channels and/or fewer levels). It imports this repo's model code and changes nothing outside its folder. See `slim_model/README.md`.
- **`make_summary_figure.py`:** turns an evaluation run's output gifs into the report's summary figure (coloured stress field at 0% and 20% strain, plus the estimated stress-strain curve against the target) and prints the NRMSE per target.
- **`smoke_test.py`, `*.slurm`:** quick environment check and the SLURM job scripts we used on Cosmos.
- **`docker/`:** a ROCm Dockerfile for running the code in a container (`run_docker.slurm` runs it through Singularity).
- **`requirements.txt`:** the Python packages the code needs.
- **`runs/`:** model settings for each of our runs, the slim runs' training metrics and `runs/slim/ablation_results.csv`. Checkpoints are too large for GitHub and stay on Cosmos, except the authors' pretrained checkpoint (200k steps, via Git LFS).
- **`logs/cluster/`:** SLURM output from our baseline runs.

## Repository Structure

```
.
├── main.py                       # Authors' entry point: train and/or sample
├── main_modern.py                # Our training/sampling script for Cosmos
├── make_summary_figure.py        # Report summary figure + NRMSE per target
├── slim_model/                   # Slim model training and comparison
├── docker/                       # ROCm container
├── model.yaml                    # Model and training hyperparameters
├── requirements.txt              # Python dependencies
├── src/                          # Data loading, normalization, utilities
├── denoising_diffusion_pytorch/  # 3D U-Net and Gaussian diffusion model
├── eval_abaqus.py, abaqus/       # FEM check of generated designs
├── gif_visualization.py          # Turns raw output GIFs into paper style figures
├── logs/cluster/                 # SLURM logs from our baseline runs
├── data/
│   ├── target_responses.csv      # Target stress–strain curves (one per row, 11 strain points)
│   └── lagrangian/               # Training/validation data (download separately, see below)
└── runs/
    └── pretrained/               # Authors' pretrained checkpoint (Git LFS), our own runs are stored on Cosmos
```

## Setup

1. **Clone** (requires Git LFS for the pretrained checkpoint):
   ```bash
   git lfs install
   git clone https://github.com/Dylan-Vo05/NonlinearMechQuarter1.git
   cd NonlinearMechQuarter1
   ```
   > **Note:** ZIP downloads (including our Gradescope submission) do not include the pretrained checkpoint. `runs/pretrained/pretrained/model/step_200000/checkpoint.pt` is only a small Git LFS pointer file. To get the full ~620 MB model, clone with Git LFS as shown above, or download `pretrained.zip` from the [ETHZ Research Collection](https://doi.org/10.3929/ethz-b-000629716).

2. **Install dependencies** (Python 3.11, NVIDIA GPU with CUDA):
   ```bash
   pip install -r requirements.txt
   ```

3. **Get the data:** download `lagrangian.zip` from the [ETHZ Research Collection](https://doi.org/10.3929/ethz-b-000629716) and unzip it into your data folder, along with `data/target_responses.csv`.

4. **Set your path:** in `main.py` and `main_modern.py`, change `vast_dir = '/cosmos/vast/scratch/dyvo/'` to your own folder. Outputs go to `<vast_dir>/nonlinearmech_runs/<run_name>/`.

## Running

```bash
accelerate config        # needed the first time, to set up GPUs
```

**Full-size model (our 30k-step runs):** set `run_name` in `main_modern.py` (and `load_model_step = None` to train from scratch), then

```bash
accelerate launch main_modern.py     # on Cosmos: sbatch run_modern.slurm
```

- **Pretrained model:** set `run_name = 'pretrained'` to generate designs from the authors' checkpoint.
- **1-ResNet-block variant:** keep `num_resnet_blocks = 1` in `main_modern.py`; remove that line for the original model.
- Use a new `run_name` for each run, or the script exits without training.

**Slim models:** from the repo root on Cosmos,

```bash
sbatch slim_model/slurm/smoke.sbatch        # quick check on fake data
bash slim_model/slurm/submit_ablation.sh     # trains and evaluates the slim variants
python slim_model/compare_results.py --plot val_loss.png
```

Full details and path settings are in `slim_model/README.md`.

**Report figures:** point it at the folder of prediction gifs a run made and its frame_range_data.csv,

```bash
python make_summary_figure.py <gif dir> <frame_range_data.csv> [out dir]
```

This writes the summary figure, one coloured deformation gif per target, and the NRMSE per target.

## AI Contribution Statement

We used Claude (Anthropic) on this project. It wrote the code in `slim_model/` and `make_summary_figure.py`, which we reviewed, ran on the cluster and checked against our results. We also used AI to help us understand how the code uses the GPU and to set it up on the Cosmos cluster. The model, training and evaluation code are the original authors' work.
