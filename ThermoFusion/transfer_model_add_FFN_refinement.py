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


def load_esm2(model_name: str = "esm2_t33_650M_UR50D", device: Optional[torch.device] = None):
    device = device or (torch.device("gpu"))
    if not hasattr(esm.pretrained, model_name):
        raise ValueError(f"ESM pretrained loader not found for {model_name}. Available: {dir(esm.pretrained)[:20]}")
    loader = getattr(esm.pretrained, model_name)
    esm_model, alphabet = loader()
    esm_model = esm_model.eval().to(device)
    return esm_model, alphabet


def get_esm2_embeddings_for_sequence(esm_model, alphabet, sequence: str, device: Optional[torch.device] = None,
                                     require_grad: bool = False):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    batch_converter = alphabet.get_batch_converter()
    labels, strs, tokens = batch_converter([("seq", sequence)])
    tokens = tokens.to(device)

    ctx = torch.enable_grad() if require_grad else torch.no_grad()
    with ctx:
        results = esm_model(tokens, repr_layers=[esm_model.num_layers if hasattr(esm_model, "num_layers") else 33])
        reprs = results.get("representations", {})
        if len(reprs) == 0:
            token_representations = results
        else:
            layer_key = max(reprs.keys()) if all(isinstance(k, int) for k in reprs.keys()) else list(reprs.keys())[-1]
            token_representations = reprs[layer_key]
        per_res = token_representations[0, 1: 1 + len(sequence), :]
        if not require_grad:
            per_res = per_res.detach()

    return per_res.to(device)

def get_protein_mpnn(cfg, version: str = "v_48_020.pt") -> ProteinMPNN:
    hidden_dim = getattr(cfg.model, "hidden_dim", 128)
    num_layers = getattr(cfg.model, "mpnn_num_layers", 3)

    model_weight_dir = os.path.join(cfg.platform.thermompnn_dir, "vanilla_model_weights")
    checkpoint_path = os.path.join(model_weight_dir, version)
    map_location = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=map_location)

    k_neighbors = checkpoint.get("num_edges", 16)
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

    if getattr(cfg.model, "load_pretrained", False) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"], strict=False)

    if getattr(cfg.model, "freeze_weights", False):
        model.eval()
        for p in model.parameters():
            p.requires_grad = False

    return model

class IPAWrapper(nn.Module):
    """
    Improved IPA block:
      - LayerNorm before IPA
      - pairwise geometric features
      - residual connection
      - FFN refinement
      - checkpoint support
    """

    def __init__(
        self,
        input_dim: int = 1664,
        ipa_dim: int = 1664,
        pairwise_dim: int = 32,
        ff_mult: int = 2,
        dropout: float = 0.1,
        use_checkpoint: bool = True,
    ):
        super().__init__()

        self.use_checkpoint = use_checkpoint
        self.ipa_dim = ipa_dim
        self.pairwise_dim = pairwise_dim

        # projections
        self.proj_seq = (
            nn.Linear(input_dim, ipa_dim)
            if input_dim != ipa_dim
            else nn.Identity()
        )

        # pairwise distance embedding
        self.pair_proj = nn.Sequential(
            nn.Linear(1, pairwise_dim),
            nn.ReLU(),
            nn.Linear(pairwise_dim, pairwise_dim),
        )

        # normalization
        self.norm1 = nn.LayerNorm(ipa_dim)
        self.norm2 = nn.LayerNorm(ipa_dim)

        # IPA
        try:
            self.ipa = InvariantPointAttention(
                dim=ipa_dim,
                pairwise_repr_dim=pairwise_dim,
            )
        except Exception:
            try:
                self.ipa = InvariantPointAttention(ipa_dim)
            except Exception:
                self.ipa = InvariantPointAttention()

        self.ipa.to(torch.float32)

        # FFN refinement
        self.ffn = nn.Sequential(
            nn.Linear(ipa_dim, ipa_dim * ff_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ipa_dim * ff_mult, ipa_dim),
            nn.Dropout(dropout),
        )

    def build_pairwise_features(self, coords):
        """
        Build simple pairwise distance features.
        coords: [B, L, 3]
        """

        dists = torch.cdist(coords, coords)  # [B, L, L]
        pairwise = dists.unsqueeze(-1)       # [B, L, L, 1]

        return self.pair_proj(pairwise)

    def _ipa_forward(self, seq_feats, pairwise_feats, rotations, translations, mask,):

        return self.ipa(seq_feats, pairwise_feats, rotations=rotations, translations=translations, mask=mask,)

    def forward(self, seq_feats, coords, mask=None,):

        B, L, D = seq_feats.shape
        device = seq_feats.device
        dtype = seq_feats.dtype

        seq_feats = self.proj_seq(seq_feats)

        # fallback coords
        if coords is None:
            coords = torch.zeros(B, L, 3, device=device)

        coords = coords.to(device)

        # pairwise geometry
        pairwise_feats = self.build_pairwise_features(coords)

        # identity rotations
        rotations = (torch.eye(3, device=device).unsqueeze(0).unsqueeze(0).repeat(B, L, 1, 1))

        # fp32 for IPA stability
        seq_fp32 = self.norm1(seq_feats).float()
        pair_fp32 = pairwise_feats.float()
        rot_fp32 = rotations.float()
        trans_fp32 = coords.float()

        mask_tensor = mask.bool() if mask is not None else None

        def _call(s, p, r, t):
            return self._ipa_forward(s, p, r, t, mask_tensor,)

        if self.training and self.use_checkpoint:
            ipa_out = checkpoint(_call, seq_fp32, pair_fp32, rot_fp32, trans_fp32,)
        else:
            ipa_out = _call(seq_fp32, pair_fp32, rot_fp32, trans_fp32,)

        ipa_out = ipa_out.to(dtype)

        # residual IPA
        seq_feats = seq_feats + ipa_out

        # FFN refinement
        seq_feats = seq_feats + self.ffn(self.norm2(seq_feats))

        return seq_feats
    
class TransferModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        esm_name = getattr(cfg.model, "esm_model_name", "esm2_t33_650M_UR50D")

        self.freeze_esm = getattr(cfg.model, "freeze_esm", True)
        self.use_ckpt_ipa = getattr(cfg.model, "use_ckpt_ipa", True)
        self.use_ckpt_transformer = getattr(cfg.model, "use_ckpt_transformer", False)
        self.num_final_layers = getattr(cfg.model, "num_final_layers", 1)

        # Load ESM2 + ProteinMPNN
        self.esm_model, self.alphabet = load_esm2(
            esm_name,
            device=device
        )

        self.prot_mpnn = get_protein_mpnn(cfg)

        # Feature dimensions
        esm_dim = getattr(self.esm_model, "embed_dim", 1280)

        mpnn_out_dim = (
            getattr(cfg.model, "mpnn_out_dim", 128)
            * self.num_final_layers
            + getattr(cfg.model, "embed_dim", 128)
        )
        self.esm_dim = esm_dim
        self.mpnn_dim = mpnn_out_dim
        fusion_dim = self.mpnn_dim + self.esm_dim

        # Fusion transformer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=fusion_dim,
            nhead=max(1, min(8, fusion_dim // 64)),
            dropout=0.1,
            dim_feedforward=2 * fusion_dim,
            batch_first=True,
        )

        self.transformer_fusion = nn.TransformerEncoder(
            encoder_layer,
            num_layers=getattr(cfg.model, "fusion_layers", 2)
        )

        # Mutation delta reduction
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

        # Structural bottleneck
        self.struct_proj = nn.Sequential(
            nn.LayerNorm(fusion_dim),
            nn.Linear(fusion_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
        )

        # ddG prediction head
        self.ddg_out = nn.Sequential(
            nn.Linear(129, 32),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(32, 1),
        )

        # IPA
        self.use_ipa = (
            getattr(cfg.model, "ipa", False)
            and (InvariantPointAttention is not None)
        )

        if self.use_ipa:
            self.ipa = IPAWrapper(
                input_dim=fusion_dim,
                ipa_dim=fusion_dim,
                use_checkpoint=self.use_ckpt_ipa,
            )
        else:
            self.ipa = None

        # Freeze ESM if requested
        if self.freeze_esm:
            for p in self.esm_model.parameters():
                p.requires_grad = False

        self.cfg = cfg

    def _ensure_device(self):
        return next(self.parameters()).device

    def forward(
        self,
        pdb,
        mutations: List[Any],
        tied_feat: bool = True
    ):

        device = self._ensure_device()

        # Step 1. ProteinMPNN features
        (X, S, mask, lengths, chain_M, chain_encoding_all, chain_list_list, visible_list_list, masked_list_list, masked_chain_length_list_list,
        chain_M_pos, omit_AA_mask, residue_idx, dihedral_mask, tied_pos_list_of_lists_list, pssm_coef, pssm_bias,pssm_log_odds_all, bias_by_res_all,
        tied_beta,) = tied_featurize([pdb[0]], device, None, None, None, None, None, None, ca_only=False,)

        all_mpnn_hid, mpnn_embed, _ = self.prot_mpnn(X, S, mask, chain_M, residue_idx, chain_encoding_all, None,)

        mpnn_hid = torch.cat(all_mpnn_hid[: self.num_final_layers], dim=-1)

        mpnn_feats = torch.cat([mpnn_hid[0], mpnn_embed[0]], dim=-1).float()

        # Step 2. ESM2 embeddings
        seq = (pdb[0].seq
            if hasattr(pdb[0], "seq")
            else pdb[0]["seq"])

        wt_esm = get_esm2_embeddings_for_sequence(self.esm_model, self.alphabet, seq, device=device, require_grad=(not self.freeze_esm),)

        if self.freeze_esm:
            wt_esm = wt_esm.detach()

        # Step 3. Fuse ProteinMPNN + ESM2
        L = min(mpnn_feats.size(0), wt_esm.size(0))

        combined = torch.cat(
            [mpnn_feats[:L], wt_esm[:L],], dim=-1,).unsqueeze(0).to(device)

        fused_feats = (
            checkpoint(lambda x: self.transformer_fusion(x), combined)
            if (self.use_ckpt_transformer and self.training)
            else self.transformer_fusion(combined))

        fused_feats = fused_feats.to(device)

        # Step 4. IPA structural refinement
        if self.ipa is not None:
            B, L_, D = fused_feats.shape
            try:
                # use CA coordinates
                coords = X[:, :, 1, :].to(device)
            except Exception:
                coords = torch.zeros(B, L_, 3, device=device)

            mask_tensor = (mask.bool()
                if mask is not None
                else None
            )

            with torch.cuda.amp.autocast(enabled=False):

                fused_feats = self.ipa(fused_feats, coords, mask=mask_tensor,)
                
        # Step 5. ddG prediction
        out = []
        for mut in mutations:
            if mut is None:
                out.append(None)
                continue
            pos = int(mut.position)

            if pos < 0 or pos >= L:
                out.append({"error": f"mutation position {pos} out of range (L={L})"})
                continue

            # Mutated sequence ESM embedding
            mt_seq = "".join(
                [*seq[:pos], mut.mutation, *seq[pos + 1:]])

            mt_esm = get_esm2_embeddings_for_sequence(
                self.esm_model, self.alphabet, mt_seq, device=device, require_grad=(not self.freeze_esm),)

            if self.freeze_esm:
                mt_esm = mt_esm.detach()

            # Delta mutation representation
            delta_feat = (
                mt_esm[pos] - wt_esm[pos]
            ).to(device).unsqueeze(0)

            delta_score = self.pos_reduction(
                delta_feat
            ).squeeze(0)

            # Structural representation
            hid = fused_feats[0, pos]

            struct_proj = self.struct_proj(hid.unsqueeze(0))

            # Final ddG prediction
            ddg_input = torch.cat([struct_proj.view(-1), delta_score.view(-1),], dim=0,).unsqueeze(0).to(device)
            ddg_pred = self.ddg_out(ddg_input)[0, 0]
            out.append({"ddG": ddg_pred})

        return out, None