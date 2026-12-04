[README.md](https://github.com/user-attachments/files/35861531/README.md)
# DeMIST: Decoupled Spatial Prior and Local Residual for Spatio-Temporal Kriging with Multimodal Cues

**AAAI 2027**

Official implementation of **DeMIST**, a decoupled multimodal framework for inductive spatio-temporal kriging.

**Junting Liu, Pan Deng, Zi'ang Wang, Shuangshuang Pang**  
Beihang University, Beijing, China

## Abstract

Inductive spatio-temporal kriging aims to infer signals at unobserved locations from partially observed sensors, where target nodes have no historical time-series observations as input. Existing graph-based methods mainly rely on temporal observations and predefined or learned spatial structures, and usually formulate kriging as a single-stage estimation problem. Such a coupled paradigm makes it difficult to simultaneously learn transferable spatial priors for unseen nodes and recover localized residual patterns that are not well captured by graph propagation. To address these limitations, we propose DeMIST, a Decoupled Multimodal framework for Inductive Spatio-Temporal Kriging. It explicitly separates graph-induced spatial prior estimation from uncertainty-guided local residual modeling. In the first stage, DeMIST performs semantic-aware graph adaptation, where multimodal cues are used to construct more informative spatial priors for unseen-node estimation. In the second stage, an uncertainty-guided residual diffusion module refines the remaining local errors, where an error-aware mask controls the refinement strength and multimodal conditions provide contextual evidence for residual recovery. Extensive experiments on multiple multimodal spatio-temporal datasets show that DeMIST consistently outperforms competitive kriging baselines and verify the effectiveness and generality of the proposed decoupled design.

## Framework

![Overview of the DeMIST framework](assets/framework.png)

DeMIST separates inductive spatio-temporal kriging into two stages: **multimodal coarse kriging**, which adapts spatial relations to estimate a graph-induced prior, and **uncertainty-guided residual refinement**, which uses multimodal-conditioned diffusion to recover local residuals.

## Directory Structure

| Directory | Description |
| --- | --- |
| `experiments/` | Training entry point, experiment parameters, and evaluation routines |
| `networks/` | Coarse kriging model, uncertainty estimation, and diffusion components |
| `preprocessing/` | Dataset preprocessing and LLaVA embedding extraction scripts |
| `utils/` | Evaluation metrics, graph utilities, and helper functions |
| `assets/` | Figures used in this README |

## Data Preparation

Datasets and precomputed LLaVA embeddings are not bundled with this repository and must be obtained separately before training. Place them under the `datasets/` paths expected by the preprocessing and training scripts.

The command-line dataset names correspond to the paper as follows:

| Paper | Command-line argument |
| --- | --- |
| TERRA-UK | `--dataset TERRA` |
| TERRA-CH | `--dataset TERRA-CH` |
| BIKE-NYC | `--dataset NYC` |
| JUNCTION-BJ | `--dataset TZ-JUNCTION` |

## Training Commands

```bash
python -m experiments.train_two_stage_ST --dataset TERRA --device cuda:0 --ddim_eta 0.0 --batch_size 32
```

```bash
python -m experiments.train_two_stage_ST --dataset TERRA-CH --device cuda:0 --ddim_eta 0.0 --batch_size 32
```

```bash
python -m experiments.train_two_stage_ST --dataset NYC --device cuda:0 --ddim_eta 0.0 --batch_size 32 --nyc_min_mean 1.0 --nyc_data_path datasets/nyc/bike_flow_matrix_area.npy
```

```bash
python -m experiments.train_two_stage_ST --dataset TZ-JUNCTION --device cuda:0 --ddim_eta 0.0 --batch_size 32
```

## License

This repository includes an [Apache License 2.0](LICENSE).
