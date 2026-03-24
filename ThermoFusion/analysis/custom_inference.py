import os
import torch
import pandas as pd
from tqdm import tqdm
from Bio.PDB import PDBParser
from omegaconf import OmegaConf

import sys
sys.path.append('../')

from datasets import Mutation
from protein_mpnn_utils import alt_parse_PDB
from thermompnn_benchmarking import get_trained_model
from SSM import get_ssm_mutations

ALPHABET = 'ACDEFGHIKLMNPQRSTVWYX'


def get_chains(pdb_file):
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure('', pdb_file)
    return [chain.id for chain in structure.get_chains()]


def prepare_mutation_objects(mutation_list, pdb_name):
    final_list = []
    for m in mutation_list:
        if not m:
            final_list.append(None)
            continue
        try:
            wtAA, position, mutAA = str(m[0]), int(m[1:-1]), str(m[-1])
            if wtAA not in ALPHABET or mutAA not in ALPHABET:
                continue
            final_list.append(Mutation(position=position, wildtype=wtAA, mutation=mutAA, ddG=None, pdb=pdb_name))
        except:
            continue
    return final_list


def main(cfg, args):

    default_cfg = OmegaConf.create({
        "training": {
            "learn_rate": 0.001,
            "epochs": 50,
            "lr_schedule": True
        },
        "model": {
            "hidden_dims": [64, 32],
            "num_final_layers": 2,
            "freeze_weights": True,
            "load_pretrained": True,
            "ipa": True,
        }
    })

    cfg = OmegaConf.merge(default_cfg, cfg)

    print("\n Final merged config:\n", cfg)


    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = get_trained_model(model_name=args.model_path, config=cfg, override_custom=True)
    model = model.eval().to(device)

    pdb_file = args.pdb
    pdb_id = os.path.basename(pdb_file).rstrip('.pdb')
    
    if args.chain.lower() == 'auto':
        chain = get_chains(pdb_file)[0]
    else:
        chain = args.chain

    parsed_pdb = alt_parse_PDB(pdb_file, chain)
    mutations = get_ssm_mutations(parsed_pdb[0])
    final_mutations = prepare_mutation_objects(mutations, pdb_id)

    # DataFrame to collect results
    results = []

    print(f"\nRunning inference on {len(final_mutations)} mutations...\n")
    preds, _ = model(parsed_pdb, final_mutations)

    for mut, pred in zip(final_mutations, preds):
        if mut and pred:
            results.append({
                "Model": "ThermoMPNN",
                "Dataset": pdb_id,
                "ddG_pred": float(pred["ddG"].cpu()),
                "position": mut.position,
                "wildtype": mut.wildtype,
                "mutation": mut.mutation,
                "pdb": mut.pdb,
                "chain": chain,
            })

    df = pd.DataFrame(results)
    print(df)

    os.makedirs(args.out_dir, exist_ok=True)
    csv_file = os.path.join(args.out_dir, f"ThermoFusion_{pdb_id}.csv")
    df.to_csv(csv_file, index=False)
    print(f"\nSaved results to {csv_file}\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--pdb', type=str, required=True, help='Input PDB file for inference')
    parser.add_argument('--chain', type=str, default='auto', help='Chain ID (or auto)')
    parser.add_argument('--model_path', type=str, required=True, help='Path to saved ThermoMPNN model')
    parser.add_argument('--out_dir', type=str, default='./results', help='Output directory')

    args = parser.parse_args()

    cfg = OmegaConf.load("../local.yaml")

    with torch.no_grad():
        main(cfg, args)
