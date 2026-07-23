# Large-Scale Molecular Dynamics Simulation: Direct Interatomic Modeling with Dilated Message Passing

This repository provides the official implementation of **Dilated K-Star Message Passing (DKMP\*)** for large-scale molecular dynamics simulation. DKMP\* models interatomic interactions through dilated and sparse message-passing graphs, enabling efficient full-atom simulation for large molecular systems such as protein-ligand complexes.

## Environment

Install the required Python packages with:

```bash
pip install -r requirements.txt
```

### Optional: RDKit Installation

RDKit is optional for most parts of the codebase. If you need RDKit-related functionality, we recommend installing it with Conda:

```bash
conda create -c conda-forge -n rdkit-env rdkit
conda activate rdkit-env
pip install -r requirements.txt
```

The main training and inference scripts should still run without RDKit installed.

## Dataset

We use the MISATO dataset for large-scale protein-ligand molecular dynamics simulation.

Please download the dataset from Zenodo:

```text
https://zenodo.org/records/7711953
```

After downloading, place the processed dataset files in the expected data directory used by the training script. Please modify the dataset path in the configuration or source code if your local directory differs.

## Training

To train DKMP\* on multiple GPUs, run:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,4,5,6,7,8 \
NCCL_P2P_DISABLE=1 \
torchrun \
  --master_port 25422 \
  --nnodes=1 \
  --nproc_per_node=8 \
  train.py \
  --epochs 10 \
  --test_epochs 1 \
  --ema_decay 0.9999 \
  --no_wandb \
  --global-batch-size 32 \
  --num_workers 16
```

You may adjust `CUDA_VISIBLE_DEVICES`, `--nproc_per_node`, `--global-batch-size`, and `--num_workers` according to your hardware configuration.

## Evaluation

### Evaluate a Single Protein-Ligand Complex

To evaluate one target structure, run:

```bash
CUDA_VISIBLE_DEVICES=0 python inference.py \
  --model_path model_path \
  --output_path output_path \
  --target_struct 1A09
```

Here, `--target_struct` specifies the protein-ligand complex ID to evaluate.

### Evaluate a Dataset Split

To evaluate a full dataset split, run:

```bash
CUDA_VISIBLE_DEVICES=0 python inference_all.py \
  --model_path model_path \
  --output_path output_path \
  --target_struct test
```

The argument `--target_struct test` evaluates the test split. Replace it with the corresponding split name if needed.

## Citation

If you find this repository useful, please cite our paper:

```bibtex
@inproceedings{hong2026large,
  title     = {Large-Scale Molecular Dynamics Simulation: Direct Interatomic Modeling with Dilated Message Passing},
  author    = {Hong, Haokai and Lin, Wanyu and Tan, Kay Chen},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning},
  year      = {2026}
}
```

## License

Please refer to the license file for usage terms.
