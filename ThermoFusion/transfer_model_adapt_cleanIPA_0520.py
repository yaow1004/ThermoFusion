import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Any, Optional
from torch.utils.checkpoint import checkpoint
from protein_mpnn_utils import ProteinMPNN, tied_featurize
import esm


def load_esm2(model_name: str = "esm2_t33_650M_UR50D", device: Optional[torch.device] = None,):
    
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    if not hasattr(esm.pretrained, model_name):
        raise ValueError(f"ESM pretrained loader not found for {model_name}")

    loader = getattr(esm.pretrained, model_name)
    esm_model, alphabet = loader()
    esm_model = esm_model.eval().to(device)
    return esm_model, alphabet


def get_esm2_embeddings_for_sequence(esm_model, alphabet, sequence: str, 
                                     device: Optional[torch.device] = None, require_grad: bool = False,):
    
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    batch_converter = alphabet.get_batch_converter()
    _, _, tokens = batch_converter([("seq", sequence)])
    tokens = tokens.to(device)

    ctx = (
        torch.enable_grad()
        if require_grad
        else torch.no_grad()
    )

    with ctx:
        results = esm_model(tokens, repr_layers=[ esm_model.num_layers if hasattr(esm_model, "num_layers") else 33],)
        reprs = results["representations"]
        layer_key = max(reprs.keys())
        token_representations = reprs[layer_key]

        # remove BOS token
        per_res = token_representations[0, 1:1 + len(sequence), :]
        if not require_grad:
            per_res = per_res.detach()
    return per_res.to(device)


def get_protein_mpnn(cfg, version: str = "v_48_020.pt",) -> ProteinMPNN:
    
    hidden_dim = getattr(cfg.model, "hidden_dim", 128,)
    num_layers = getattr(cfg.model, "mpnn_num_layers", 3,)
    model_weight_dir = os.path.join(cfg.platform.thermompnn_dir, "vanilla_model_weights",)

    checkpoint_path = os.path.join(model_weight_dir, version,)
    map_location = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=map_location,)

    k_neighbors = ckpt.get("num_edges", 16,)

    model = ProteinMPNN(
        ca_only=False,
        num_letters=21,
        node_features=hidden_dim,
        edge_features=hidden_dim,
        hidden_dim=hidden_dim,
        num_encoder_layers=num_layers,
        num_decoder_layers=num_layers,
        k_neighbors=k_neighbors,
        augment_eps=0.0,
    )

    if (getattr(cfg.model, "load_pretrained", False) and "model_state_dict" in ckpt):
        model.load_state_dict(ckpt["model_state_dict"], strict=False,)
        
    if getattr(cfg.model, "freeze_weights", False):
        model.eval()
        
        for p in model.parameters():
            p.requires_grad = False

    return model

class TransferModel(nn.Module):
    def __init__(self, cfg):
        
        super().__init__()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        esm_name = getattr(cfg.model, "esm_model_name", "esm2_t33_650M_UR50D",)
        self.freeze_esm = getattr(cfg.model, "freeze_esm", True,)
        self.num_final_layers = getattr(cfg.model, "num_final_layers", 1,)
        self.esm_model, self.alphabet = load_esm2(esm_name, device=device,)
        self.esm_dim = getattr(self.esm_model, "embed_dim", 1280,)

        self.prot_mpnn = get_protein_mpnn(cfg)
        self.mpnn_dim = (
            getattr(cfg.model, "mpnn_out_dim", 128) * self.num_final_layers + getattr(cfg.model, "embed_dim", 128)
        )

        self.struct_modulator = nn.Sequential(
            nn.LayerNorm(self.mpnn_dim),
            nn.Linear(self.mpnn_dim, self.esm_dim // 2,),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(self.esm_dim // 2, self.esm_dim,),
        )

        self.struct_gate = nn.Sequential(
            nn.Linear(self.esm_dim, self.esm_dim,),
            nn.Sigmoid(),
        )

        self.fusion_norm = nn.LayerNorm(self.esm_dim)

        self.pos_reduction = nn.Sequential(
            nn.Linear(self.esm_dim, 640),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(640, 320),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(320, 160),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(160, 1),
        )

        self.ddg_out = nn.Sequential(
            nn.LayerNorm(self.esm_dim + 1),
            nn.Linear(self.esm_dim + 1, 128,),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(64, 1),
        )

        if self.freeze_esm:
            for p in self.esm_model.parameters():
                p.requires_grad = False
        self.cfg = cfg

    def _ensure_device(self):
        return next(self.parameters()).device

    def forward(self, pdb, mutations: List[Any], tied_feat: bool = True,):
        device = self._ensure_device()
        
        (X, S, mask, lengths, chain_M, chain_encoding_all, chain_list_list, visible_list_list, masked_list_list, 
         masked_chain_length_list_list, chain_M_pos, omit_AA_mask, residue_idx, dihedral_mask, tied_pos_list_of_lists_list, 
         pssm_coef, pssm_bias, pssm_log_odds_all, bias_by_res_all, tied_beta,) = tied_featurize([pdb[0]],
            device, None, None, None, None, None, None, ca_only=False,)

        all_mpnn_hid, mpnn_embed, _ = self.prot_mpnn(X, S, mask, chain_M, residue_idx, chain_encoding_all, None,)
        
        mpnn_hid = torch.cat(all_mpnn_hid[-self.num_final_layers:], dim=-1,)
        mpnn_feats = torch.cat([mpnn_hid, mpnn_embed,],dim=-1,).float().to(device)

        seq = (
            pdb[0].seq
            if hasattr(pdb[0], "seq")
            else pdb[0]["seq"]
        )

        wt_esm = get_esm2_embeddings_for_sequence(self.esm_model, self.alphabet, seq, device=device, require_grad=(not self.freeze_esm),)

        if self.freeze_esm:
            wt_esm = wt_esm.detach()

        L = min(mpnn_feats.size(1), wt_esm.size(0),)

        struct_feats = mpnn_feats[:, :L, :]
        esm_feats = wt_esm[:L].unsqueeze(0)
        struct_cond = self.struct_modulator(struct_feats)
        gate = self.struct_gate(struct_cond)
        fused_feats = self.fusion_norm(esm_feats + gate * struct_cond)
        out = []

        for mut in mutations:
            if mut is None:
                out.append(None)
                continue
            pos = int(mut.position)
            if pos < 0 or pos >= L:
                out.append(
                    {
                        "error":
                        (
                            f"mutation position "
                            f"{pos} out of range "
                            f"(L={L})"
                        )
                    }
                )
                continue
            
            mt_seq = (seq[:pos] + mut.mutation + seq[pos + 1:])
            mt_esm = get_esm2_embeddings_for_sequence(self.esm_model, self.alphabet, mt_seq, device=device, require_grad=(not self.freeze_esm),)

            if self.freeze_esm:
                mt_esm = mt_esm.detach()

            delta_feat = (mt_esm[pos] - wt_esm[pos]).unsqueeze(0).to(device)
            delta_score = self.pos_reduction(delta_feat).squeeze(0)

            hid = fused_feats[0, pos]
            ddg_input = torch.cat([hid.view(-1), delta_score.view(-1),], dim=0,).unsqueeze(0)
            
            ddg_pred = self.ddg_out(ddg_input)[0, 0]
            out.append({"ddG": ddg_pred})
        return out, None
    