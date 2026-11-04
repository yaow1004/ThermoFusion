# ThermoFusion

**ThermoFusion: A Multimodal Deep Learning Framework for Generalizable Prediction of Enzyme Thermostability**

---

## Resources

- **Full source code, trained model weights, datasets, benchmarking results (Zenodo):**  
  https://zenodo.org/records/23813258 (DOI: https://doi.org/10.5281/zenodo.23813258)

---
##  Model Architecture
The figure below shows the ThermoFusion model architecture:

<img src="./architecture.png" alt="ThermoFusion Architecture" width="800"/>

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
    torchmetrics pytorch-lightning biopython wandb tqdm \
    pandas numpy omegaconf joblib cudatoolkit=11.3 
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

### 10-Fold Cross-Validation Training Dataset Creation
- To generate the training datasets for 10-fold cross-validation model retraining, follow the instructions provided in the `10CV_training_data_split.ipynb` notebook.

## Inference: Mutation Stability Prediction
### **Input** 
- Protein structure file (.pdb)
- Chain ID
- Pretrained model checkpoint

### **Run prediction** 
```bash
cd analysis
python custom_inference.py \
    --pdb your_structure.pdb \
    --chain A \
    --model_path ~/ThermoFusion_model_weights.ckpt \
    --out_dir ~/mutation_pred/
```

## Model Weights
- Available on Zenodo under the checkpoints folder
- **ThermoFusion_model_weights.ckpt**



