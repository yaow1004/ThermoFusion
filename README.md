# ThermoFusion

**ThermoFusion: Integrating Sequence and Structure with Machine Learning for Predicting Enzyme Thermostability**

---

## Resources

- **Datasets & Pretrained Models (Zenodo):**  
  https://zenodo.org/records/19436117  (DOI: https://doi.org/10.5281/zenodo.19199076)
- **Protein Thermostability Prediction Tools Benchmarking Results(Zenodo):**  
  [https://zenodo.org/records/19491718](https://zenodo.org/records/19491718)  (DOI: https://doi.org/10.5281/zenodo.19491717)

---
##  Model Architecture
The figure below shows the ThermoFusion model architecture:

<img src="./architecture.png" alt="ThermoFusion Architecture" width="500"/>

## Installation
### **Clone repository**

```bash
git clone https://github.com/yaow1004/ThermoFusion.git
cd ThermoFusion
```

##  Create Conda Environment
### **Option 1 (Recommended): Use environment.yaml**

```bash
conda env create -f environment.yaml
conda activate thermoFusion
```

### **Option 2: Manually setup**
```bash
conda create -n thermoFusion python=3.10
conda activate thermoFusion
```
### **Install dependencies**
```bash
conda install pytorch torchvision torchaudio pytorch-cuda=11.7 -c pytorch -c nvidia
conda install -c conda-forge -c bioconda -c defaults \
    torchmetrics pytorch-lightning biopython wandb mmseqs2 tqdm \
    pandas numpy omegaconf joblib cudatoolkit=11.3 invariant-point-attention
```

## Configuration
### **1. Updates** local.yaml
Set your project directory:
```YAML
thermofusion_dir: /path/to/your/ThermoFusion
```
Also update dataset paths under:
```YAML
data_loc:
```
### **2. Update** config.yaml
Select dataset:
```YAML
datasets: megascale
# or
datasets: fireprot
```

## Training
### **Run training** 
```bash
python train_thermompnn.py config.yaml $@
```
Recommended hardware: NVIDIA A100 GPU

## Inference: Mutation Stability Prediction
### **Input** 
- Protein structure file (.pdb)
- Chain ID
- Pretrained model checkpoint

### **Run prediction** 
```bash
python custom_inference.py \
    --pdb your_structure.pdb \
    --chain A \
    --model_path ~/ThermoFusion_model.ckpt \
    --out_dir ~/mutation_pred/
```

## Model Weights
- Available on Zenodo under the checkpoints folder
- **ThermoFusion_model.ckpt**
  - Best model trained on **FireProt**
  - Selected based on highest validation Spearman correlation

## Ablation study models are also available on zenodo:
- ThermoMPNN
- ThermoMPNN_IPA
- ThermoMPNN_esm2
- All follow the same training and inference protocol as ThermoFusion.

