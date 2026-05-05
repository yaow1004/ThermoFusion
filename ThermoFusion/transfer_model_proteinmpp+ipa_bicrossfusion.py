import os
import torch
import torch.nn as nn
from typing import List, Any, Optional
from torch.utils.checkpoint import checkpoint
from protein_mpnn_utils import ProteinMPNN, tied_featurize
import esm

try:
    from invariant_point_attention import InvariantPointAttention
except Exception:
    InvariantPointAttention = None

def load_esm2(model_name: str = "esm2_t33_650M_UR50D", device: Optional[torch.device] = None,):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not hasattr(esm.pretrained, model_name):
        raise ValueError(f"ESM pretrained loader not found for {model_name}")
    loader = getattr(esm.pretrained, model_name,)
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
        results = esm_model(tokens, repr_layers=[
                esm_model.num_layers
                if hasattr(esm_model, "num_layers")
                else 33],)

        reprs = results["representations"]
        layer_key = max(reprs.keys())
        token_representations = reprs[layer_key]

        # remove BOS token
        per_res = token_representations[0, 1:1 + len(sequence),:]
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

class IPAWrapper(nn.Module):
    def __init__(self, input_dim: int = 256, ipa_dim: int = 256, pairwise_dim: int = 32, use_checkpoint: bool = True,):
        super().__init__()
        self.use_checkpoint = use_checkpoint
        self.pairwise_dim = pairwise_dim
        self.ipa_dim = ipa_dim
        self.proj_seq = (
            nn.Linear(input_dim, ipa_dim)
            if input_dim != ipa_dim
            else nn.Identity()
        )
        self.proj_pairwise = (
            nn.Linear(pairwise_dim, ipa_dim)
            if pairwise_dim != ipa_dim
            else nn.Identity()
        )
        self.ipa = InvariantPointAttention(dim=ipa_dim)
        self.ipa.to(torch.float32)

    def _run_ipa_fp32(self, seq_feats_fp32, pairwise_fp32, rotations_fp32, translations_fp32, mask,):
        out = self.ipa(seq_feats_fp32, pairwise_fp32, rotations=rotations_fp32, translations=translations_fp32, mask=mask,)
        return out

    def forward(self, seq_feats, coords, mask=None, pairwise_feats=None,):
        B, L, _ = seq_feats.shape
        device = seq_feats.device
        input_dtype = seq_feats.dtype
        seq_feats_proj = self.proj_seq(seq_feats)
        
        if pairwise_feats is None:
            pairwise_feats = torch.zeros(B, L, L, self.pairwise_dim, device=device, dtype=seq_feats.dtype,)
        pairwise_feats_proj = self.proj_pairwise(pairwise_feats)

        if coords is None:
            translations = torch.zeros(B, L, 3, device=device, dtype=seq_feats.dtype,)
        else:
            translations = coords.to(device)

        rotations = (torch.eye(3, device=device, dtype=seq_feats.dtype,).unsqueeze(0).unsqueeze(0).repeat(B, L, 1, 1))

        seq_fp32 = seq_feats_proj.float()
        pairwise_fp32 = pairwise_feats_proj.float()
        rotations_fp32 = rotations.float()
        translations_fp32 = translations.float()
        mask_for_call = (
            mask.bool().to(device)
            if mask is not None
            else None
        )

        def _call_for_checkpoint(s, p, r, t,):
            return self._run_ipa_fp32(s, p, r, t, mask_for_call,)

        if (self.training and self.use_checkpoint):
            out_fp32 = checkpoint(_call_for_checkpoint, seq_fp32, pairwise_fp32, 
                                  rotations_fp32, translations_fp32, use_reentrant=False,)
        else:
            out_fp32 = _call_for_checkpoint(seq_fp32, pairwise_fp32, rotations_fp32,translations_fp32,)
        out = out_fp32.to(input_dtype)
        return out

class BidirectionalCrossAttention(nn.Module):
    def __init__(self, mpnn_dim, esm_dim, fusion_dim, nheads=8, dropout=0.1,):
        super().__init__()
        self.mpnn_proj = nn.Linear(mpnn_dim, fusion_dim,)
        self.esm_proj = nn.Linear(esm_dim, fusion_dim,)
        self.attn_mpnn = nn.MultiheadAttention(embed_dim=fusion_dim, num_heads=nheads, 
                                               dropout=dropout, batch_first=True,)
        self.attn_esm = nn.MultiheadAttention(embed_dim=fusion_dim, num_heads=nheads,
                                              dropout=dropout, batch_first=True,)
        self.norm1 = nn.LayerNorm(fusion_dim)
        self.norm2 = nn.LayerNorm(fusion_dim)
        self.ffn = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim * 4,),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim * 4, fusion_dim,),
            nn.Dropout(dropout),
        )

    def forward(self, mpnn_feats, esm_feats, mask=None,):
        mpnn = self.mpnn_proj(mpnn_feats)
        esm = self.esm_proj(esm_feats)
        
        key_padding_mask = (
            ~mask.bool()
            if mask is not None
            else None
        )

        mpnn_attn, _ = self.attn_mpnn(query=mpnn, key=esm, value=esm, 
                                      key_padding_mask=key_padding_mask, need_weights=False,)

        esm_attn, _ = self.attn_esm(query=esm, key=mpnn,value=mpnn,
                                    key_padding_mask=key_padding_mask, need_weights=False,)

        fused = (mpnn + esm + mpnn_attn + esm_attn)
        fused = self.norm1(fused)
        fused = fused + self.ffn(fused)
        fused = self.norm2(fused)
        return fused

class TransferModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        esm_name = getattr(cfg.model, "esm_model_name", "esm2_t33_650M_UR50D",)
        self.freeze_esm = getattr(cfg.model, "freeze_esm", True,)

        self.use_ckpt_ipa = getattr(cfg.model, "use_ckpt_ipa", True,)
        self.use_ckpt_transformer = getattr(cfg.model, "use_ckpt_transformer", False,)
        self.num_final_layers = getattr(cfg.model, "num_final_layers", 1,)

        self.esm_model, self.alphabet = (load_esm2(esm_name, device=device,))

        self.prot_mpnn = get_protein_mpnn(cfg)
        self.esm_dim = getattr(self.esm_model, "embed_dim", 1280,)

        self.mpnn_dim = (getattr(cfg.model, "mpnn_out_dim", 128,) * self.num_final_layers
            + getattr(cfg.model, "embed_dim", 128,))

        fusion_dim = (self.mpnn_dim + self.esm_dim)
        self.use_ipa = (getattr(cfg.model, "ipa", False,) and (InvariantPointAttention is not None))
        if self.use_ipa:
            self.ipa = IPAWrapper(
                input_dim=self.mpnn_dim,
                ipa_dim=self.mpnn_dim,
                use_checkpoint=self.use_ckpt_ipa,
            )
        else:
            self.ipa = None

        self.cross_attn_fusion = (
            BidirectionalCrossAttention(
                mpnn_dim=self.mpnn_dim,
                esm_dim=self.esm_dim,
                fusion_dim=fusion_dim,
                nheads=max(1, min(8, fusion_dim // 64),),
                dropout=0.1,
            )
        )

        self.pos_reduction = nn.Sequential(
            nn.Linear(self.esm_dim, 640,),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(640, 320,),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(320, 160,),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(160, 1,),
        )

        # Structural bottleneck
        self.struct_proj = nn.Sequential(
            nn.LayerNorm(fusion_dim),
            nn.Linear(fusion_dim, 128,),
            nn.ReLU(),
            nn.Dropout(0.1),
        )

        # ddG head
        self.ddg_out = nn.Sequential(
            nn.Linear(129, 32,),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(32, 1,),
        )

        if self.freeze_esm:
            for p in self.esm_model.parameters():
                p.requires_grad = False
        self.cfg = cfg

    def _ensure_device(self):
        return next(self.parameters()).device

    def forward(self, pdb, mutations: List[Any], tied_feat: bool = True,):
        device = self._ensure_device()

        (X, S, mask, lengths, chain_M, chain_encoding_all, chain_list_list, visible_list_list, masked_list_list, masked_chain_length_list_list,
        chain_M_pos, omit_AA_mask, residue_idx, dihedral_mask, tied_pos_list_of_lists_list, pssm_coef, pssm_bias, pssm_log_odds_all, 
        bias_by_res_all, tied_beta,) = tied_featurize([pdb[0]], device, None, None, None, None, None, None, ca_only=False,)

        all_mpnn_hid, mpnn_embed, _ = (self.prot_mpnn(X, S, mask, chain_M, residue_idx, chain_encoding_all, None,))

        # LAST N hidden layers
        mpnn_hid = torch.cat(all_mpnn_hid[-self.num_final_layers:], dim=-1,)

        mpnn_feats = torch.cat([mpnn_hid, mpnn_embed,],dim=-1,).float().to(device)

        if self.ipa is not None:
            B, L_, _ = mpnn_feats.shape
            try:
                coords_t = X[:, :, 1, :].to(device)
            except Exception:
                coords_t = torch.zeros(B, L_, 3, device=device,)
            mask_tensor = (mask.bool() if mask is not None else None)
            with torch.amp.autocast(device_type="cuda", enabled=False,):
                ipa_out = self.ipa(mpnn_feats, coords_t, mask=mask_tensor,)
                
            mpnn_feats = (mpnn_feats + ipa_out)

        seq = (
            pdb[0].seq
            if hasattr(pdb[0], "seq")
            else pdb[0]["seq"]
        )

        wt_esm = (get_esm2_embeddings_for_sequence(self.esm_model, self.alphabet, seq, device=device, 
                                                   require_grad=( not self.freeze_esm),))
        if self.freeze_esm:
            wt_esm = wt_esm.detach()
            
        L = min(mpnn_feats.size(1), wt_esm.size(0),)
        struct_feats = mpnn_feats[:, :L, :]

        esm_feats = wt_esm[:L].unsqueeze(0)
        mask_b = (mask[:, :L].bool() if mask is not None else None)

        if (self.use_ckpt_transformer and self.training):
            fused_feats = checkpoint(lambda a, b: self.cross_attn_fusion(a, b, mask_b,),
                struct_feats, esm_feats, use_reentrant=False,)
        else:
            fused_feats = self.cross_attn_fusion(struct_feats, esm_feats, mask_b,)
            
        fused_feats = fused_feats.to(device)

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

            # mutant sequence
            mt_seq = (seq[:pos] + mut.mutation + seq[pos + 1:])
            mt_esm = (get_esm2_embeddings_for_sequence(self.esm_model, self.alphabet, mt_seq, device=device,
                    require_grad=(not self.freeze_esm),))
            if self.freeze_esm:
                mt_esm = mt_esm.detach()

            # mutation delta
            delta_feat = (mt_esm[pos] - wt_esm[pos]).unsqueeze(0).to(device)
            delta_score = (self.pos_reduction(delta_feat).squeeze(0))

            # fused structural context
            hid = fused_feats[0, pos,]
            struct_proj = self.struct_proj(hid.unsqueeze(0))
            ddg_input = torch.cat(
                [ struct_proj.view(-1), delta_score.view(-1),], dim=0,).unsqueeze(0)
            ddg_pred = self.ddg_out(ddg_input)[0, 0]
            out.append({"ddG": ddg_pred})
        return out, None