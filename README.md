# ST-EvolVD: Leveraging Multi-Version Code Evolution for Software Vulnerability Detection

This repository contains the official implementation of the paper:  
**"Leveraging Multi-Version Code Evolution for Software Vulnerability Detection via Spatio-Temporal Joint Learning"**

---

## Overview

Static snapshot analysis remains a standard paradigm for deep learning-based vulnerability detection, but it often fails to capture how code vulnerabilities evolve across multiple versions. **ST-EvolVD** (Spatio-Temporal Evolution Vulnerability Detector) addresses this limitation by jointly modeling code's structural topology and its historical evolutionary trajectories.

### Key Features
* **Inverse Chained Fusion**: A multi-version code evolution graph generation algorithm that aligns nodes across versions, significantly reducing redundancy compared to naive AST stacking.
* **Dual-Branch Architecture**: Integrated Relational Graph Convolutional Network (RGCN) for structural evolution learning and Transformer for capturing 5D temporal/cognitive metrics.
* **Cross-Modal Fusion**: A bidirectional cross-attention mechanism that achieves deep alignment between spatial topological features and temporal cognitive vectors.

---

## Repository Structure

```text
ST_EvolVD/
├── data_process/
│   ├── edge_type_baseline_map.json       # Config for baseline graph edge mappings
│   ├── edge_type_map.json                # Config for evolutionary graph edge mappings
│   ├── data_cleaning.py                  # Initial raw data cleaning
│   ├── clean_code_graphs.py              # Preprocessing of parsed code property graphs
│   ├── export_graphson.py                # Export code CPGs in GraphSON format
│   ├── generate_evolution_graphs.py      # Core graph construction algorithm across multiple versions
│   ├── generate_baseline_dataset.py      # Pipeline for building baseline dataset features
│   └── generate_evolution_dataset.py     # Pipeline for building dataset features with evolutionary edges
│
│
└── Model/
    ├── Hyperparameter/                   # Predefined hyperparameter settings
    │   ├── params_DualBranch.json
    │   ├── params_RGCN.json
    │   └── params_transformer.json
    ├── model.py                          # Network architecture (RGCN, Transformer & Cross-Attention)
    ├── run_model.py                      # Single train/validation run execution pipeline
    └── run_model_5Fold.py                # 5-fold cross-validation pipeline for evaluation
   ```

---
## Prerequisites & Installation

### Environment Setup
The complete runtime environment, including Python 3.11, PyTorch, and PyTorch Geometric, is specified in the provided `environment.yml` file. You can recreate our experimental environment using Conda:

1. **Clone the Repository:**
   ```bash
   git clone https://github.com/your_username/ST-EvolVD.git
   cd ST-EvolVD
   ```

2. **Create the Conda Environment:**
   Run the following command to create a new Conda environment from our configuration file:
   ```bash
   conda env create -f environment.yml
   ```

3. **Activate the Environment:**
   After the installation is complete, activate the environment:
   ```bash
   conda activate <your_env_name>
   ```
   *(Note: Please replace `<your_env_name>` with the environment name specified in the first line of your `environment.yml` file.)*

4. **External Dependencies (Graph Generation):**
   To extract Code Property Graphs (CPGs) from raw C/C++ source code, we utilize [Joern (v4.0.432)](https://github.com/joernio/joern). Please refer to the official Joern documentation for installation.

---
## Usage Workflow

> ⚠️ **Important Note Before Running:**  
> To ensure compatibility and avoid execution errors, please inspect the scripts before running them. Several absolute paths and filenames in the code are set as placeholders (e.g., `"your path"` or `"file name"`). You must replace these placeholders with your actual local directory paths and target filenames.

The execution pipeline for data preparation is organized into the following sequential steps:

### Data Preprocessing & Dataset Generation

The preprocessing pipeline cleans the source code, extracts graphs, aligns versions, and encodes them into PyTorch-compatible tensors.

1. **Code Cleaning:**  
   Clean the raw C/C++ source code stored in `.csv` files by stripping comments, redundant whitespaces, and blank lines to ensure semantic purity:
   ```bash
   python data_process/data_cleaning.py
   ```

2. **GraphSon Export:**  
   Export the parsed code property graphs (CPGs) of target functions into the standard GraphSon format:
   ```bash
   python data_process/export_graphson_special_cases.py
   ```

3. **Graph Preprocessing & Cleaning:**  
   Preprocess and clean the exported GraphSon files to remove uninformative metadata and extract functional subgraphs:
   ```bash
   python data_process/clean_code_graphs.py
   ```

4. **Construct Evolution Graphs:**  
   Execute the core Inverse Chained Fusion algorithm to align nodes across versions and construct multi-version code evolution graphs:
   ```bash
   python data_process/generate_evolution_graphs.py
   ```

5. **Generate Spatio-Temporal Dataset:**  
   Encode the constructed evolution graph JSON files into PyTorch `.pt` tensor files, yielding the final sample files ready for model training and evaluation:
   ```bash
   python data_process/generate_evolution_dataset.py
   ```

---

### Note on Baseline Generation (Optional)

If you need to generate standard static graph datasets to train or compare with baseline models (instead of using the proposed spatio-temporal evolution datasets), run:
```bash
python data_process/generate_baseline_dataset.py
```
---

## Empirical Results

Our evaluations on the standard **Devign** and **Big-Vul** benchmarks demonstrate that ST-EvolVD consistently improves classification metrics over competitive baselines:

| Dataset | Metric | Devign (Baseline) | ST-EvolVD |
| :--- | :--- | :---: | :---: |
| **Devign** | F1-Score | 57.95% | **71.70%** |
| **Big-Vul**| F1-Score | 20.98% | **89.35%** |

*For detailed ablation analyses regarding history depths and cognitive feature contributions, please refer to Section 5 of the accompanying manuscript.*
