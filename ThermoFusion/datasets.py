import torch
from torch.utils.data import ConcatDataset
import pandas as pd
import numpy as np
import pickle
import os
from Bio import pairwise2
from math import isnan
from tqdm import tqdm
from dataclasses import dataclass
from typing import Optional

from protein_mpnn_utils import alt_parse_PDB, parse_PDB
from cache import cache


ALPHABET = 'ACDEFGHIKLMNPQRSTVWY-'


@cache(lambda cfg, pdb_file: pdb_file)
def parse_pdb_cached(cfg, pdb_file):
    return parse_PDB(pdb_file)


@dataclass
class Mutation:
    position: int
    wildtype: str
    mutation: str
    ddG: Optional[float] = None
    pdb: Optional[str] = ''


def seq1_index_to_seq2_index(align, index):
    """Do quick conversion of index after alignment"""
    cur_seq1_index = 0

    # first find the aligned index
    for aln_idx, char in enumerate(align.seqA):
        if char != '-':
            cur_seq1_index += 1
        if cur_seq1_index > index:
            break
    
    # now the index in seq 2 cooresponding to aligned index
    if align.seqB[aln_idx] == '-':
        return None

    seq2_to_idx = align.seqB[:aln_idx+1]
    seq2_idx = aln_idx
    for char in seq2_to_idx:
        if char == '-':
            seq2_idx -= 1
    
    if seq2_idx < 0:
        return None

    return seq2_idx


import os
import pickle
from typing import List, Dict

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
import warnings


class MegaScaleDataset(torch.utils.data.Dataset):
    """Robust MegaScale dataset loader that filters-out invalid proteins up-front.

    Behavior changes from the previous implementation:
      - Any WT entries with missing/invalid WT sequence or missing mutation rows or missing pdb file
        are skipped during initialization so they never reach __getitem__.
      - Supports the same cfg.reduce logic as before (float fraction or 'prot' special case).
      - Builds a compact list of valid protein names (self.wt_names) and dictionaries
        self.wt_seqs / self.mut_rows indexed by those names.

    Notes:
      - This class avoids returning None from __getitem__ so it is compatible with PyTorch DataLoader batching.
      - If you want to log skipped items to a file, replace warnings.warn(...) with a logger call.
    """

    def __init__(self, cfg, split: str):
        super().__init__()
        self.cfg = cfg
        self.split = split

        # --- load dataframe ---
        fname = self.cfg.data_loc.megascale_csv
        # only load columns we need
        df = pd.read_csv(fname, usecols=["ddG_ML", "mut_type", "WT_name", "aa_seq", "dG_ML"])  # may raise

        # filter out unreliable rows and complicated mutations
        df = df.loc[df.ddG_ML != '-', :].reset_index(drop=True)
        df = df.loc[
            ~df.mut_type.str.contains("ins", na=False)
            & ~df.mut_type.str.contains("del", na=False)
            & ~df.mut_type.str.contains(":", na=False), :
        ].reset_index(drop=True)

        self.df = df

        # --- load split mapping ---
        with open(self.cfg.data_loc.megascale_splits, 'rb') as f:
            splits = pickle.load(f)  # expected dict with keys like 'train','val','test'

        if not hasattr(self.cfg, 'reduce'):
            self.cfg.reduce = ''

        # build candidate wt list for this split
        if self.split == 'all':
            all_names = []
            for k in ('train', 'val', 'test'):
                all_names.extend(splits.get(k, []))
            candidate_wt_names = list(dict.fromkeys(all_names))  # unique preserve order
        else:
            if getattr(self.cfg, 'reduce', '') == 'prot' and self.split == 'train':
                n_prots_reduced = int(getattr(self.cfg, 'n_prots_reduced', 58))
                candidate_wt_names = list(np.random.choice(splits['train'], n_prots_reduced, replace=False))
            else:
                candidate_wt_names = list(splits.get(self.split, []))

        # prepare containers
        self.wt_seqs: Dict[str, str] = {}
        self.mut_rows: Dict[str, pd.DataFrame] = {}
        self.wt_names: List[str] = []  # final filtered list of names

        pdb_dir = self.cfg.data_loc.megascale_pdbs

        # iterate and keep only valid proteins
        for wt_name in tqdm(candidate_wt_names, desc=f"Preparing MegaScale ({self.split})"):
            # collect rows
            wt_rows = df.query('WT_name == @wt_name and mut_type == "wt"').reset_index(drop=True)
            mut_rows = df.query('WT_name == @wt_name and mut_type != "wt"').reset_index(drop=True)

            # require at least one mutation row
            if mut_rows.empty:
                warnings.warn(f"Skipping {wt_name}: no mutation rows found.")
                continue

            # require a valid WT sequence
            if wt_rows.empty or wt_rows.aa_seq.isna().all():
                warnings.warn(f"Skipping {wt_name}: no WT (aa_seq) available.")
                continue

            wt_seq_val = wt_rows.aa_seq.iloc[0]
            if pd.isna(wt_seq_val) or not isinstance(wt_seq_val, str) or len(wt_seq_val) == 0:
                warnings.warn(f"Skipping {wt_name}: invalid WT sequence value: {wt_seq_val}")
                continue

            # optionally sample mutations if cfg.reduce is a float and we are in train split
            if isinstance(self.cfg.reduce, float) or (isinstance(self.cfg.reduce, str) and self.cfg.reduce.replace('.', '', 1).isdigit()):
                # allow strings like '0.5' or numeric floats
                frac = float(self.cfg.reduce)
                if self.split == 'train' and 0.0 < frac < 1.0:
                    mut_rows = mut_rows.sample(frac=frac, replace=False, random_state=getattr(self.cfg, 'seed', None)).reset_index(drop=True)

            # check corresponding pdb file exists; skip if not found
            wt_name_for_pdb = wt_name.split('.pdb')[0].replace('|', ':')
            pdb_file = os.path.join(pdb_dir, f"{wt_name_for_pdb}.pdb")
            if not os.path.exists(pdb_file):
                warnings.warn(f"Skipping {wt_name}: pdb file not found at {pdb_file}")
                continue

            # passed all checks — keep
            self.wt_seqs[wt_name] = wt_seq_val
            self.mut_rows[wt_name] = mut_rows
            self.wt_names.append(wt_name)

        if len(self.wt_names) == 0:
            warnings.warn("MegaScaleDataset initialized with 0 valid proteins — check your data and splits.")

    def __len__(self) -> int:
        return len(self.wt_names)

    def __getitem__(self, index):
        """Return a single protein (pdb, list[Mutation]).

        This dataset returns one protein per index so batching should be done at the protein level.
        """
        wt_name = self.wt_names[index]

        mut_data = self.mut_rows[wt_name]
        wt_seq = self.wt_seqs[wt_name]

        # prepare pdb file
        wt_name_for_pdb = wt_name.split('.pdb')[0].replace('|', ':')
        pdb_file = os.path.join(self.cfg.data_loc.megascale_pdbs, f"{wt_name_for_pdb}.pdb")

        pdb = parse_pdb_cached(self.cfg, pdb_file)
        if pdb is None or len(pdb) == 0:
            raise RuntimeError(f"parse_pdb_cached returned empty for {pdb_file}")

        # enforce seq length matches
        if len(pdb[0]["seq"]) != len(wt_seq):
            # prefer to raise here because mismatch usually indicates alignment problems in the data
            raise ValueError(f"Sequence length mismatch for {wt_name}: pdb seq len {len(pdb[0]['seq'])} vs wt_seq len {len(wt_seq)}")

        # overwrite pdb sequence with the canonical WT sequence from the CSV
        pdb[0]["seq"] = wt_seq

        mutations = []
        for i, row in mut_data.iterrows():
            # skip malformed / multi / indel mutants defensively (they should have been filtered earlier)
            mt = row.mut_type
            if not isinstance(mt, str) or 'ins' in mt or 'del' in mt or ':' in mt:
                continue

            # basic format: A12B (wt, position, mut)
            try:
                wt = mt[0]
                mut = mt[-1]
                idx = int(mt[1:-1]) - 1  # convert to 0-based
            except Exception:
                # skip malformed entries
                continue

            # safety checks
            if idx < 0 or idx >= len(wt_seq):
                continue
            if wt_seq[idx] != wt:
                # data inconsistency — skip
                continue

            # ddG filtering
            if row.ddG_ML == '-' or pd.isna(row.ddG_ML):
                continue

            try:
                ddg_val = float(row.ddG_ML)
            except Exception:
                continue

            ddG = -torch.tensor([ddg_val], dtype=torch.float32)
            mutations.append(Mutation(idx, wt, mut, ddG, wt_name))

        return pdb, mutations



class FireProtDataset(torch.utils.data.Dataset):

    def __init__(self, cfg, split):

        self.cfg = cfg
        self.split = split

        filename = self.cfg.data_loc.fireprot_csv

        df = pd.read_csv(filename).dropna(subset=['ddG'])
        df = df.where(pd.notnull(df), None)

        self.seq_to_data = {}
        seq_key = "pdb_sequence"

        for wt_seq in df[seq_key].unique():
            self.seq_to_data[wt_seq] = df.query(f"{seq_key} == @wt_seq").reset_index(drop=True)

        self.df = df

        # load splits produced by mmseqs clustering
        with open(self.cfg.data_loc.fireprot_splits, 'rb') as f:
            splits = pickle.load(f)  # this is a dict with keys train/val/test and items holding FULL PDB names for a given split
            
        self.split_wt_names = {
            "val": [],
            "test": [],
            "train": [],
            "homologue-free": [],
            "all": []
        }

        self.wt_seqs = {}
        self.mut_rows = {}

        if self.split == 'all':
            all_names = list(splits.values())
            all_names = [j for sub in all_names for j in sub]
            self.split_wt_names[self.split] = all_names
        else:
            self.split_wt_names[self.split] = splits[self.split]

        self.wt_names = self.split_wt_names[self.split]

        for wt_name in self.wt_names:
            self.mut_rows[wt_name] = df.query('pdb_id_corrected == @wt_name').reset_index(drop=True)
            self.wt_seqs[wt_name] = self.mut_rows[wt_name].pdb_sequence[0]


    def __len__(self):
        return len(self.wt_names)

    def __getitem__(self, index):

        wt_name = self.wt_names[index]
        seq = self.wt_seqs[wt_name]
        data = self.seq_to_data[seq]

        pdb_file = os.path.join(self.cfg.data_loc.fireprot_pdbs, f"{data.pdb_id_corrected[0]}.pdb")
        pdb = parse_pdb_cached(self.cfg, pdb_file)

        mutations = []
        for i, row in data.iterrows():
            try:
                pdb_idx = row.pdb_position
                assert pdb[0]['seq'][pdb_idx] == row.wild_type == row.pdb_sequence[row.pdb_position]
                
            except AssertionError:  # contingency for mis-alignments
                align, *rest = pairwise2.align.globalxx(seq, pdb[0]['seq'].replace("-", "X"))
                pdb_idx = seq1_index_to_seq2_index(align, row.pdb_position)
                if pdb_idx is None:
                    continue
                assert pdb[0]['seq'][pdb_idx] == row.wild_type == row.pdb_sequence[row.pdb_position]

            ddG = None if row.ddG is None or isnan(row.ddG) else torch.tensor([row.ddG], dtype=torch.float32)
            mut = Mutation(pdb_idx, pdb[0]['seq'][pdb_idx], row.mutation, ddG, wt_name)
            mutations.append(mut)

        return pdb, mutations


class ddgBenchDataset(torch.utils.data.Dataset):

    def __init__(self, cfg, pdb_dir, csv_fname):

        self.cfg = cfg
        self.pdb_dir = pdb_dir

        df = pd.read_csv(csv_fname)
        self.df = df

        self.wt_seqs = {}
        self.mut_rows = {}
        self.wt_names = df.PDB.unique()

        for wt_name in self.wt_names:
            wt_name_query = wt_name
            wt_name = wt_name[:-1]
            self.mut_rows[wt_name] = df.query('PDB == @wt_name_query').reset_index(drop=True)
            if 'S669' not in self.pdb_dir:
                self.wt_seqs[wt_name] = self.mut_rows[wt_name].SEQ[0]

    def __len__(self):
        return len(self.wt_names)

    def __getitem__(self, index):
        """Batch retrieval fxn - each batch is a single protein"""

        wt_name = self.wt_names[index]
        chain = [wt_name[-1]]

        wt_name = wt_name.split(".pdb")[0][:-1]
        mut_data = self.mut_rows[wt_name]

        pdb_file = os.path.join(self.pdb_dir, wt_name + '.pdb')

        # modified PDB parser returns list of residue IDs so we can align them easier
        pdb = alt_parse_PDB(pdb_file, chain)
        resn_list = pdb[0]["resn_list"]

        mutations = []
        for i, row in mut_data.iterrows():
            mut_info = row.MUT
            wtAA, mutAA = mut_info[0], mut_info[-1]
            try:
                pos = mut_info[1:-1]
                pdb_idx = resn_list.index(pos)
            except ValueError:  # skip positions with insertion codes for now - hard to parse
                continue
            try:
                assert pdb[0]['seq'][pdb_idx] == wtAA
            except AssertionError:  # contingency for mis-alignments
                # if gaps are present, add these to idx (+10 to get any around the mutation site, kinda a hack)
                if 'S669' in self.pdb_dir:
                    gaps = [g for g in pdb[0]['seq'] if g == '-']
                else:
                    gaps = [g for g in pdb[0]['seq'][:pdb_idx + 10] if g == '-']                

                if len(gaps) > 0:
                    pdb_idx += len(gaps)
                else:
                    pdb_idx += 1

                if pdb_idx is None:
                    continue
                assert pdb[0]['seq'][pdb_idx] == wtAA
            ddG = None if row.DDG is None or isnan(row.DDG) else torch.tensor([row.DDG * -1.], dtype=torch.float32)
            mut = Mutation(pdb_idx, pdb[0]['seq'][pdb_idx], mutAA, ddG, wt_name)
            mutations.append(mut)

        return pdb, mutations


class ComboDataset(torch.utils.data.Dataset):

    def __init__(self, cfg, split):

        datasets = []
        if "fireprot" in cfg.datasets:
            fireprot = FireProtDataset(cfg, split)
            datasets.append(fireprot)
        if "megascale" in cfg.datasets:
            mega_scale = MegaScaleDataset(cfg, split)
            datasets.append(mega_scale)
        self.mut_dataset = ConcatDataset(datasets)

    def __len__(self):
        return len(self.mut_dataset)

    def __getitem__(self, index):
        return self.mut_dataset[index]

