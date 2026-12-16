# vTRACE
## Project description
This repository contains the main analysis notebooks for **vTRACE** (*Viral Trajectory-based Antigenic Representation and Evolutionary Analysis*),  an integrated framework for analyzing viral evolution in complex adaptive landscapes by coupling AI-based phenotype inference with dynamic evolutionary modeling. It forms an encode–decode pipeline that links sequence variation to population-level evolutionary trajectories through three interconnected modules.
![scheme](figs/trace_figure1.png)
**Module I: AI-based phenotypic inference.** Viral RBD sequences are mapped to two key fitness-related phenotypes: antigenic distance, which captures immune escape potential, and ACE2-binding affinity, which serves as a proxy for intrinsic transmissibility. Antigenic distance is inferred by EvoRBD, a fine-tuned protein language model trained on transformed deep mutational scanning data, whereas ACE2-binding affinity is predicted using a transfer-learning model that combines EvoRBD embeddings with ACE2 structural representations.

**Module II: Dynamic fitness landscape reconstruction.** These phenotypes are integrated with genomic surveillance, case proxies, and vaccination history to reconstruct time-dependent viral fitness landscapes. Antigenic distance contributes an immune-selection component shaped by accumulated infection- and vaccine-derived immunity, whereas ACE2-binding affinity contributes an intrinsic transmissibility component. vTRACE models fitness at both the antigenic-cluster level and the individual-sequence level.

**Module III: Trajectory prediction in antigenic space.** Sequence-level fitness is then converted into predicted movement in local antigenic space. At each time point, circulating variants are embedded into a local antigenic space, and their fitness values are aggregated into an **antigenic velocity** that quantifies both the speed and direction of population-level antigenic change. This enables identification of drift versus adaptive phases and provides a basis for predicting short-term antigenic trajectories.

Below are the main analysis notebooks implementing this workflow.
## Environment Setup
We provide the `vTRACE` conda environment. You can build it using the following command:
```text
conda env create -f environment.yml
```
```text
conda activate vTRACE
```

## Downloading model weights and precomputed data

The required files are available from our Hugging Face repository:

https://huggingface.co/LinZhang-PKU/vTRACE/tree/main

### Files required for `0_AI_phenotype_inference.ipynb`

To run the phenotype-inference notebook, download the following model weights and place them in:

`./phenotype_inference/model_trained/`

Required files:

* `ace2binding_trained.pth`
* `evoRBD_ba5_trained.pth`
* `evoRBD_wt_trained.pth`

Also download the entire `saprot_model` folder and the `foldseek` executable, and place them in:

`./phenotype_inference/code/ace2_binding_prediction/configs/`

These files are only required for `0_AI_phenotype_inference.ipynb`. This notebook may be skipped because the precomputed phenotype results used in the downstream analyses are provided separately.

### Files required for downstream analyses

Download the complete `data` directory from the Hugging Face repository and place it in the project root, alongside the `notebook` and `output` directories. The downstream notebooks expect the inputs under `./data/`.

The `data/retorspective_mutants_data/` directory contains the EvoRBD-predicted antigenic distance matrix for 4,188 unique RBD mutants, the annotated antigenic data (`adata`) with sequence metadata and cluster assignments, and mutant counts by date. These data support the cluster-level analyses in notebooks 1 and 2.

The `data/prospective_mutants_data/` directory contains the EvoRBD-predicted antigenic distance matrix, Canada mutant counts, and sequence metadata for 7,021 prospectively selected unique RBD mutants. These data are used by the sequence-level fitness model in notebook 3 and antigenic-velocity analyses in notebook 4.

The `data/surveilance_data/` directory contains population and vaccination data, together with the incidence proxy constructed using Ginpipe.

## Contents

### `0_AI_phenotype_inference.ipynb`

Predicts ACE2-binding affinity and pairwise antigenic distances from RBD sequences and evaluates model performance on external validation datasets.

This notebook requires the model weights and supporting files described above. It can be skipped when running the downstream analyses because precomputed results for the real-world RBD sequences are provided.

### `1_Antigenic_cluster.ipynb`

Loads the retrospectively selected mutant data and constructs the antigenic map and cluster summaries. It calculates cluster-to-cluster antigenic distances and average ACE2-binding affinity, plots their temporal trends, and prepares Canada cluster-frequency trajectories for the cluster-level fitness model.

### `2_cluster_level_fitness_model.ipynb`

Builds and evaluates a dynamic fitness model at the antigenic-cluster level for Canada. It combines cluster frequencies, antigenic distances, ACE2-binding estimates, incidence proxies, and vaccination data to calculate infection- and vaccine-derived immune pressure, fit the model, and compare predicted with empirical fitness. It also writes `output/model_data.pkl`, which provides shared Canada inputs to the sequence-level analyses.

### `3.1_sequence_boostrap.ipynb` and `3.2_seq_fitness_model.ipynb`

Notebook 3.1 aggregates prospectively selected Canada mutant counts by the shared observation dates and generates sequence-frequency bootstrap replicates. Notebook 3.2 uses these replicates, sequence-level antigenic distances, and the shared model inputs to fit sequence-level fitness trajectories and evaluate frozen-time predictions. Their main outputs include `output/seq_x_boot.npy`, `output/f_pre_boot.npy`, and `output/s_boot_traj.npy`.

### `4_antigenic_velocity_vaccine.ipynb`

Uses sequence frequencies, sequence-level fitness, and prospective antigenic distances to calculate antigenic velocity, classify drift and adaptive phases, and evaluate vaccine candidates. It also generates local and global antigenic-space visualizations and vaccine-coverage summaries.

Run the downstream notebooks in order: notebook 1, notebook 2, notebook 3.1, notebook 3.2, and notebook 4. Run them from the `notebook/` directory so their relative input and output paths resolve correctly. Generated tables, arrays, model data, and figures are written to `output/`.
