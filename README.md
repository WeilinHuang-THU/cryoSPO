# cryoSPO

`cryoSPO` is a deep learning pipeline for cryo-ET missing-wedge correction. It provides a rotation-equivariant self-supervised training framework with three rotation sampling policies:

- `uniform`: random sampled Euler angles
- `spo`: sample from a rotation candidate set and update its subset
- `spoc`: learn a rotation policy network

## Quick Start

1. Create and activate a Python 3.7 environment.

2. Install dependencies from `requirements.txt`:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

3. Prepare data files:
- Input tomogram: `filtered_tomogram.mrc`
- (Optional validation target): `filtered_specimen.mrc`

4. Run training with the provided config:

```bash
python train.py --config ./config/config_train.yaml
```

5. Run testing with the provided config:

```bash
python test.py --config ./config/config_test.yaml
```

6. Check outputs:
- Training artifacts in `common.save_dir` (checkpoints, logs, `config.yml`)
- Test reconstruction saved to `test_data.output_path` (or auto-generated under `model_param.restore_model_path`)

## Project Structure

```text
cryoSPO-main/
  config/
    defaults.py
    config_train.yaml
    config_test.yaml
  data/
    build.py
    prepare_data.py
    datasets/
  model/
    modeling.py
    unet.py
  utils/
  train.py
  test.py
```

## Requirements

The project dependencies are pinned in `requirements.txt` (generated from `env.txt`).

Install with:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Notes:
- `requirements.txt` uses `torch==1.7.1+cu110` from the official PyTorch wheel index.
- The current code path uses CUDA directly (`torch.device("cuda", ...)`), so a GPU build of PyTorch is expected.
- Input tomograms must be `.mrc` or `.rec`.

## Data Format

- Training input: one tomogram file, e.g. `filtered_tomogram.mrc`
- Optional validation target: ground-truth tomogram, e.g. `filtered_specimen.mrc`
- Testing input: tomogram file to reconstruct

## Datasets and Models

Dataset download:

- `https://drive.google.com/file/d/1zz1zM8LR08fjlmGQ_7QOFb5mkGbw4_Jm`
- Real Proteasome：`https://drive.google.com/file/d/1n-DaMt_G40Fvl25BaQWEAi5P3DElk2fV`

Model download:

- `https://drive.google.com/file/d/1MrzhHqkc8vy9X0UBnfnF1DmSJUNpXQiA`
- Real Proteasome：`https://drive.google.com/file/d/1gNaj0t6jc0e4yExNFjeisWDLjrke6-dj`

Dataset folder structure:

```text
datasets/
  cellular/
    filtered_specimen.mrc
    filtered_tomogram_ang10.mrc
    filtered_tomogram_ang20.mrc
    filtered_tomogram_ang30.mrc
    filtered_tomogram_ang40.mrc
    filtered_tomogram_ang50.mrc
    filtered_tomogram_ang60.mrc
    raw_specimen.mrc
    raw_tomogram_ideal.mrc
  vitro/
    filtered_specimen.mrc
    filtered_tomogram_ang10.mrc
    filtered_tomogram_ang20.mrc
    filtered_tomogram_ang30.mrc
    filtered_tomogram_ang40.mrc
    filtered_tomogram_ang50.mrc
    filtered_tomogram_ang60.mrc
    raw_specimen.mrc
    raw_tomogram_ideal.mrc
  vitro_dense/
    filtered_specimen.mrc
    filtered_tomogram_ang10.mrc
    raw_specimen.mrc
    raw_tomogram_ideal.mrc
```

Filename suffix tips:

- `filtered_specimen.mrc`: Use as the specimen/target volume (for validation or reference, e.g. `test_data.tgt_path`).
- `filtered_tomogram_ideal.mrc`: Use as an ideal tomogram reference (no angle suffix; useful for comparison).
- `filtered_tomogram_ang??.mrc`: Use as model input volume under a specific angle setting `??` (degree).


```text
trained_models/
  dense_vitro_spo/
    exp?/
      log.txt
      model_0400.pkl
  dense_vitro_spoc/
  dense_vitro_uniform/
```

Model folder tips:

- `dense_vitro_spo/`, `dense_vitro_spoc/`, and `dense_vitro_uniform/` are three pretrained model groups under the dense in-vitro setting.
- `exp?` are separate experiment runs with `rseed=?` for the same model group.
- `model_0400.pkl` is the checkpoint saved at epoch/step `400`, which matches `chkpoint_num=400` in the example configs.
- `log.txt` stores the corresponding training log for that run.
- For testing, set `model_param.restore_model_path` to a specific experiment folder, for example `./trained_models/dense_vitro_spo/exp1/`.


## Running Samples

### 1) Training

```bash
python train.py --config ./config/config_train.yaml
```

### 2) Testing

```bash
python test.py --config ./config/config_test.yaml
```

### 3) Example configs

Use your own paths and a valid checkpoint folder.

`config/my_train.yaml`:

```yaml
common:
  save_dir: ./runs/demo_spo/
  gpu_ids: [0,1,2,3]
  rseed: 1
  norm: minMax
  ang: [-10, 10]

train_data:
  data_path: ./dataset/filtered_tomogram.mrc
  data_size: 64
  cropsize: 64

test_data:
  valid: True
  tgt_path: ./dataset/filtered_specimen.mrc
  cropsize: 128

model_param:
  batchnorm: in
  channels: 64
  dropout: 0.3
  k: 1
  restore_weights: False
  restore_model_path: ''
  chkpoint_num: 0

train_param:
  epochs: 200
  batch_size: 8
  lr: 0.0004
  lr_rp: 0.0004
  update_interval: 40
  policy_interval: 10
  use_decay: False
  decay_rate: 0.995
  sigma: 0.05
  g_rot: 256

policy_param:
  scheme: spo
  spo_aplha: 0.2
  spo_beta: 0.05
  spoc_z_dim: 32
  spoc_q_sigma: 10.0
  spoc_div_D: 45.0
  spoc_div_lam: 1.0
  spoc_cov_C: 0.2
  spoc_cov_mu: 3.0
```

Train with:

```bash
python train.py --config ./config/my_train.yaml
```

Test with a saved checkpoint:

`config/my_test.yaml`:

```yaml
common:
  gpu_ids: [0,1,2,3]
  rseed: 1
  norm: minMax
  ang: [-10, 10]

test_data:
  data_path: ./dataset/filtered_tomogram.mrc
  valid: False
  tgt_path: ./dataset/filtered_specimen.mrc
  cropsize: 128

model_param:
  batchnorm: in
  channels: 64
  dropout: 0.3
  k: 1
  restore_weights: True
  restore_model_path: ./runs/demo_spo/
  chkpoint_num: 200

train_param:
  batch_size: 8

policy_param:
  scheme: spo
```

```bash
python test.py --config ./config/my_test.yaml
```

## Parameter Reference (with illustrations)

All config keys are defined in `config/defaults.py`.

### `common`

| Parameter | Meaning | Illustration |
|---|---|---|
| `save_dir` | Folder to save logs, configs, checkpoints, intermediate outputs | `./runs/exp1/` creates `model_XXXX.pkl`, `log.txt`, `tmp/` there |
| `tmp_path` | Temporary working folder (auto-set by `train.py`) | During training, patch `.npy` and rotation distribution files are written here |
| `gpu_ids` | CUDA device list | `[0]` uses one GPU; `[0,1,2,3]` enables `DataParallel` |
| `rseed` | Random seed for Torch/Numpy/Python | `1` makes sampling reproducible |
| `norm` | Input normalization mode (`minMax` or `meanStd`) | `minMax` scales intensities by center percentiles |
| `ang` | Missing-wedge tilt angle range `[min,max]` in degrees | `[-10,10]` means projections from -10 to +10 degrees |

### `train_data`

| Parameter | Meaning | Illustration |
|---|---|---|
| `data_path` | Training tomogram path (`.mrc`/`.rec`) | `./dataset/filtered_tomogram.mrc` |
| `data_size` | Number of random training patches sampled per subset update | `64` means dataset length is 64 patches |
| `cropsize` | Target patch cube size for model input | `64` means network trains on `64x64x64` patches |

### `test_data`

| Parameter | Meaning | Illustration |
|---|---|---|
| `data_path` | Test tomogram input path | `./dataset/filtered_tomogram.mrc` |
| `output_path` | Output reconstruction path (used in `test.py`; auto-set there by default) | Saved as `restore_model_path/<basename(data_path)>` |
| `valid` | Enable validation MSE using target tomogram | `True` prints reconstruction MSE in logs |
| `tgt_path` | Ground-truth tomogram path for validation | `./dataset/filtered_specimen.mrc` |
| `cropsize` | Inference patch size for sliding-window reconstruction | `128` uses larger test patches than training |

### `model_param`

| Parameter | Meaning | Illustration |
|---|---|---|
| `batchnorm` | Norm layer type in UNet (`bn` or `in`) | `in` = InstanceNorm3d |
| `channels` | Base UNet channels | `64` gives feature widths 64/128/256/... |
| `dropout` | UNet dropout rate | `0.3` applies Dropout3d in conv blocks |
| `k` | Number of MoDL unrolled iterations | `1` runs one denoise + data-consistency step |
| `restore_weights` | Load checkpoint before training/testing | `True` resumes from `model_XXXX.pkl` |
| `restore_model_path` | Checkpoint directory | `./runs/demo_spo/` |
| `chkpoint_num` | Checkpoint index number | `200` loads `model_0200.pkl` |

### `train_param`

| Parameter | Meaning | Illustration |
|---|---|---|
| `epochs` | Training epochs used to compute total iterations | `400` total iters = `epochs * (len(dataset)/batch_size)` |
| `batch_size` | Batch size for train/update/test loaders | `8` |
| `lr` | Optimizer LR for main model | `4e-4` |
| `lr_rp` | Optimizer LR for rotation policy network (`spoc`) | `4e-4` |
| `update_interval` | Epoch interval for patch update/inference/checkpoint save | `40` triggers update every 40 epochs |
| `policy_interval` | Epoch interval for SPO distribution update | `10` updates rotation sampling every 10 epochs |
| `use_decay` | Enable exponential LR decay | `True` activates `gamma=decay_rate` |
| `decay_rate` | ExponentialLR gamma | `0.995` |
| `sigma` | Noise level added to observed training patches | `0.05` injects simulated noise |
| `g_rot` | Number of candidate rotations for sampling | `256` creates a pool of 256 Euler-angle triplets (`-1` means random uniform each step) |

### `policy_param`

| Parameter | Meaning | Illustration |
|---|---|---|
| `scheme` | Rotation policy (`uniform`, `spo`, `spoc`) | `spo` enables learned policy + auxiliary losses |
| `spo_aplha` | SPO top-K ratio (note key name typo is used by code) | `0.2` keeps top 20% rotations by current score |
| `spo_beta` | SPO random exploration ratio | `0.05` adds 5% random rotations |
| `spoc_z_dim` | Input noise dimension for rotation policy MLP | `32` means `z ~ N(0, I_32)` |
| `spoc_q_sigma` | Std-dev (degrees) for quaternion perturbation | `10.0` adds random orientation perturbations |
| `spoc_div_D` | Diversity margin (degrees) in repulsion loss | `45.0` penalizes pairwise angles below 45 degrees |
| `spoc_div_lam` | Weight for diversity loss | `1.0` |
| `spoc_cov_C` | Coverage threshold for overlap loss | `0.2` target minimum wedge-overlap ratio |
| `spoc_cov_mu` | Weight for coverage loss | `3.0` |

## Outputs

Training (`common.save_dir`):
- `config.yml`: frozen runtime config
- `log.txt`: logs
- `model_init.pkl`: model after policy pretrain phase (`spoc`)
- `model_XXXX.pkl`: periodic checkpoints
- `rotation_distribution_*.png`: policy sampling visualization (if plotting succeeds)
- `tmp/`: intermediate `.npy` files and rotation distribution arrays

Testing:
- Reconstructed `.mrc` volume written to `test_data.output_path` (or auto path in `test.py`)

## Tips

- Keep `train_data.cropsize` divisible by 8 (UNet down/up-sampling is 3 levels).
- `test_data.cropsize` is often set larger than training crops for smoother reconstruction.
- For quick debugging, reduce `epochs`, `data_size`, and `batch_size`.
