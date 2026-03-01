# X-MARS: Cross-Trajectory Reinforcement Learning for Metal-Aware Accelerated MRI Acquisition and Reconstruction

This repository contains the code for X-MARS, a framework for **cross-trajectory reinforcement learning** for **metal-aware accelerated MRI acquisition and reconstruction**. It trains RL agents to adaptively select k-space measurements, jointly optimized with unrolled reconstruction networks, supporting both Cartesian and radial trajectories.

## Installation

```bash
pip install -r requirements.txt
```

## Training

X-MARS uses a **decoupled 3-stage training pipeline**. The same pipeline applies to both Cartesian and radial trajectories (swap `--data_type cartesian` for `--data_type radial`).

### Stage 1: Pretrain VarNet Backbone (Metal Mode)

Train the VarNet cascades to reconstruct from undersampled metal-corrupted k-space, with metal images as the target (no domain gap).

```bash
python train_ma_varnet.py \
  --csv_path dataset_split.csv \
  --mode metal \
  --data_type cartesian \
  --num_cascades 6 \
  --epochs 50 \
  --output_dir ./output
```

### Stage 2: Train DCR Modules (MAR Mode)

Freeze the VarNet backbone from Stage 1 and train per-cascade DCR (DC Rectifier) modules to correct metal artifacts in the magnitude domain, with clean images as the target.

```bash
python train_ma_varnet.py \
  --csv_path dataset_split.csv \
  --mode mar \
  --data_type cartesian \
  --num_cascades 6 \
  --post_unet \
  --pretrained_varnet ./output/stage1/best_model.pt \
  --epochs 50 \
  --output_dir ./output
```

### Stage 3: Train PPO with DCR Co-Training

Train the PPO acquisition agent while co-training the DCR modules (VarNet backbone remains frozen). The agent learns which k-space lines/spokes to acquire, while DCR adapts to the agent's sampling patterns.

```bash
python train_ppo.py \
  --csv_path dataset_split.csv \
  --mode mar \
  --budget 42 \
  --initial_lines 8 \
  --ma_varnet_path ./output/stage2/best_model.pt \
  --trainable_ma_varnet \
  --ma_varnet_lr 1e-5 \
  --total_timesteps 500000 \
  --output_dir ./output
```

## Evaluation

The provided checkpoints are trained with 8 initial ACS lines and a budget of 42 acquisition steps (50 total lines/spokes).

### Evaluate X-MARS (Ours)

```bash
# Cartesian
python XMARS_evaluate_cartesian.py \
  --csv_path data/dataset_split_cartesian.csv \
  --mode mar \
  --policies ppo \
  --ppo_path checkpoints/ppo_cartesian.pt \
  --ma_varnet_path checkpoints/ma_varnet_cartesian.pt \
  --output_dir ./eval_results

# Radial
python XMARS_evaluate_radial.py \
  --csv_path data/dataset_split_radial.csv \
  --mode mar \
  --policies ppo \
  --ppo_path checkpoints/ppo_radial.pt \
  --ma_varnet_path checkpoints/ma_varnet_radial.pt \
  --output_dir ./eval_results
```

### Evaluate Baselines

```bash
# Baselines with E2E-VarNet (Cartesian)
python XMARS_evaluate_cartesian.py \
  --csv_path data/dataset_split_cartesian.csv \
  --mode mar \
  --policies random_low_bias equispaced \
  --e2e_varnet_path checkpoints/baselines/e2e_varnet_cartesian.pt \
  --output_dir ./eval_results

# Baselines with FI-VarNet (Radial)
python XMARS_evaluate_radial.py \
  --csv_path data/dataset_split_radial.csv \
  --mode mar \
  --policies random equispaced golden_angle \
  --fi_varnet_path checkpoints/baselines/fi_varnet_radial.pt \
  --output_dir ./eval_results
```

### Evaluation Details

| Method | Policy | Trajectory | Reconstructor | Checkpoint args |
|--------|--------|-----------|---------------|-----------------|
| X-MARS (ours) | `ppo` | Both | MA-VarNet | `--ppo_path` + `--ma_varnet_path` |
| Baselines | `random_low_bias` | Cartesian | E2E-VarNet / FI-VarNet | `--e2e_varnet_path` or `--fi_varnet_path` |
| | `equispaced` | Both | E2E-VarNet / FI-VarNet | `--e2e_varnet_path` or `--fi_varnet_path` |
| | `random` | Radial | E2E-VarNet / FI-VarNet | `--e2e_varnet_path` or `--fi_varnet_path` |
| | `golden_angle` | Radial | E2E-VarNet / FI-VarNet | `--e2e_varnet_path` or `--fi_varnet_path` |
