# 🧬 ChemGAN: AI-Driven Molecule Design for Targeted Drug Discovery

### An AI-Based ChemGAN and Structure-Based Virtual Screening Pipeline for Lead Identification Against Scytalone Dehydratase

## 📌 Project Overview

ChemGAN is an AI-driven drug discovery research project that integrates Generative Adversarial Networks (GANs), molecular generation, active learning concepts, molecular docking, pharmacophore analysis, and ADMET evaluation to identify potential bioactive compounds against **Scytalone Dehydratase (SDH)**, an important enzyme associated with rice blast disease caused by *Magnaporthe oryzae*.

The project combines deep learning and computational chemistry to generate novel molecular structures, evaluate their chemical properties, and investigate their potential binding affinity against the selected protein target.

The primary objective is to develop an integrated computational pipeline that supports early-stage drug discovery and lead identification.

## 🎯 Project Objectives

- Develop a ChemGAN-based framework for generating novel molecular structures.
- Explore AI-driven molecular generation using SMILES representations.
- Apply molecular validity, uniqueness, and novelty evaluation.
- Integrate molecular optimization and active learning concepts.
- Perform structure-based molecular docking against Scytalone Dehydratase.
- Analyze protein-ligand interactions and binding conformations.
- Evaluate drug-likeness, pharmacokinetic properties, and ADMET characteristics.
- Identify promising candidate molecules for further investigation.

## 🧪 Target Protein Information

| Parameter | Details |
|---|---|
| Target Protein | Scytalone Dehydratase |
| Organism | *Magnaporthe oryzae* |
| PDB ID | 1STD |
| UniProt ID | P56221 |
| Research Application | Rice Blast Disease |
| Approach | AI-Based Molecular Generation and Structure-Based Virtual Screening |

## ⚙️ Technology Stack

### Programming Languages
- Python

### Artificial Intelligence & Machine Learning
- PyTorch
- Generative Adversarial Networks (GANs)
- ChemGAN
- Active Learning Concepts

### Computational Chemistry & Cheminformatics
- RDKit
- AutoDock Vina
- Open Babel
- PyMOL

### Drug-Likeness & ADMET Analysis
- SwissADME
- ADMETlab

### Dataset
- MOSES Molecular Dataset
- SMILES-based molecular representations

### Web Development
- Flask
- HTML
- CSS
- JavaScript

## 🔬 Project Workflow

The proposed drug discovery pipeline consists of the following stages:

### 1. Dataset Preparation

The MOSES molecular dataset is used as the primary source for molecular representations.

- Molecular data preprocessing.
- SMILES validation and standardization.
- Removal of invalid and duplicate molecular representations.
- Preparation of molecular data for model training.

### 2. ChemGAN Model Development

A Generative Adversarial Network-based approach is used for molecular generation.

- Learning molecular representations.
- Generating new molecular structures.
- Representing compounds using SMILES strings.
- Exploring chemically meaningful molecular structures.

### 3. Molecular Generation and Evaluation

Generated molecules are evaluated using cheminformatics techniques.

- Molecular validity checking.
- Uniqueness evaluation.
- Novelty assessment.
- Molecular property analysis.
- Drug-likeness evaluation.

### 4. Molecular Docking

AutoDock Vina is integrated to investigate the binding affinity of generated compounds against the selected target protein.

The docking workflow includes:

- Protein structure preparation.
- Ligand preparation.
- Conversion into docking-compatible formats.
- Binding-site configuration.
- Molecular docking.
- Binding affinity evaluation.

### 5. Protein-Ligand Interaction Visualization

PyMOL is used to visualize the docking results and investigate protein-ligand binding conformations.

This stage supports the examination of:

- Ligand binding poses.
- Protein-ligand interactions.
- Binding-site orientation.
- Molecular interaction patterns.

### 6. Drug-Likeness and ADMET Analysis

Promising compounds are further evaluated using SwissADME and ADMETlab.

**SwissADME:**
- Physicochemical properties.
- Lipophilicity.
- Water solubility.
- Lipinski's Rule of Five.
- Drug-likeness.
- Synthetic accessibility.

**ADMETlab:**
- Absorption.
- Distribution.
- Metabolism.
- Excretion.
- Toxicity.

These analyses provide computational predictions of the pharmacokinetic and safety-related characteristics of candidate molecules.

## 📊 Results and Evaluation

The project evaluates generated molecular candidates using molecular quality metrics and structure-based docking.

Key evaluation parameters include:

| Evaluation Metric | Purpose |
|---|---|
| Validity | Measures the percentage of chemically valid generated molecules. |
| Uniqueness | Evaluates the generation of distinct molecular structures. |
| Novelty | Identifies molecules not present in the reference dataset. |
| QED | Estimates quantitative drug-likeness. |
| Molecular Diversity | Measures structural diversity among generated compounds. |
| Docking Score | Estimates protein-ligand binding affinity. |
| ADMET Properties | Evaluates predicted pharmacokinetic and toxicity characteristics. |

### Experimental Results

The following results represent the locally executed molecular generation and docking workflow:

| Parameter | Observed Result |
|---|---:|
| Generated Molecules | 23 |
| Valid Molecules | 23 |
| Molecular Validity | 100% |
| Novel Molecules | 23 |
| Docked Molecules | 22 |
| Best Docking Score | -6.360 kcal/mol |
| Average Docking Score | -5.034 kcal/mol |

**Note:** Docking scores are computational estimates and do not establish biological activity or experimentally validated binding.

## 📁 Repository Structure

The repository is organized into the following major components:

```text
ChemGAN-Drug-Discovery/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── dataset/
│
├── src/
│   ├── model/
│   ├── training/
│   ├── generation/
│   └── evaluation/
│
├── docking/
│   ├── scripts/
│   └── configuration/
│
├── analysis/
│   ├── swissadme/
│   └── admet/
│
├── webapp/
│   ├── app.py
│   ├── templates/
│   └── static/
│
├── results/
│   ├── top_hits.csv
│   └── top_hits_smiles.csv
│
├── visualizations/
│
└── docs/
```

*Note: The directory structure is illustrative. Actual folders may differ depending on the uploaded implementation. Large datasets and model checkpoints are not included in the repository.*

## 💻 Installation and Setup

### Prerequisites

- Python 3.9+
- Git
- PyTorch
- RDKit
- AutoDock Vina
- Open Babel
- PyMOL

### 1. Clone the Repository

```bash
git clone https://github.com/adarshbm07/ChemGAN-Drug-Discovery.git
```

### 2. Navigate to the Project Directory

```bash
cd ChemGAN-Drug-Discovery
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment on Windows:

```bash
venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

**Note:** AutoDock Vina, Open Babel and PyMOL may require separate installation and configuration. Refer to their official documentation.

## 🚀 Future Enhancements

- Improve molecular generation quality and chemical diversity.
- Explore advanced reinforcement learning-based molecular optimization.
- Integrate additional protein-ligand interaction analysis.
- Expand computational ADMET evaluation.
- Improve the interactive Flask-based research dashboard.
- Investigate experimentally validated candidate compounds.
- Extend the framework to additional disease-associated protein targets.

## ⚠️ Disclaimer

This project is an academic computational drug discovery research initiative. Generated molecules, docking scores, drug-likeness metrics, and ADMET predictions are computational results and require further experimental validation.

The identified compounds should not be considered approved drugs or clinically validated therapeutic candidates.

## 👨‍💻 Author

**Adarsha B M**

GitHub: https://github.com/adarshbm07