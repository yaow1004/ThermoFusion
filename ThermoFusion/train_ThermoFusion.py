import sys
import os
import glob
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
from pytorch_lightning.loggers import WandbLogger
from torchmetrics import MeanSquaredError, R2Score, SpearmanCorrCoef
from omegaconf import OmegaConf
import wandb

from transfer_model import TransferModel
from datasets import FireProtDataset, MegaScaleDataset, ComboDataset


def get_metrics():
    """Return a dict of metrics for ddG regression."""
    return {
        "r2": R2Score(),
        "mse": MeanSquaredError(squared=True),
        "rmse": MeanSquaredError(squared=False),
        "spearman": SpearmanCorrCoef(),
    }


class TransferModelPL(pl.LightningModule):
    """Lightning wrapper for TransferModel (ESM2 + ProteinMPNN fusion)."""

    def __init__(self, cfg):
        super().__init__()
        self.save_hyperparameters(OmegaConf.to_container(cfg, resolve=True))
        self.cfg = cfg
        self.model = TransferModel(cfg)

        self.learn_rate = cfg.training.learn_rate
        self.mpnn_learn_rate = getattr(cfg.training, "mpnn_learn_rate", None)
        self.lr_schedule = getattr(cfg.training, "lr_schedule", False)

        self.metrics = nn.ModuleDict()
        for split in ("train_metrics", "val_metrics"):
            self.metrics[split] = nn.ModuleDict({
                name: metric for name, metric in get_metrics().items()
            })

    def forward(self, *args, **kwargs):
        return self.model(*args, **kwargs)

    def shared_eval(self, batch, batch_idx, prefix: str):
        assert len(batch) == 1, "Each batch must contain a single (pdb, mutations) tuple"
        mut_pdb, mutations = batch[0]

        preds, _ = self(mut_pdb, mutations)
        ddg_losses, preds_list, trues_list = [], [], []

        for mut, out in zip(mutations, preds):
            if out is None or getattr(mut, "ddG", None) is None:
                continue

            ddg_pred = out["ddG"].view(-1)
            ddg_true = mut.ddG.to(ddg_pred.device).view(-1)
            loss = F.mse_loss(ddg_pred, ddg_true)
            ddg_losses.append(loss)
            preds_list.append(ddg_pred)
            trues_list.append(ddg_true)

        loss = torch.stack(ddg_losses).mean() if ddg_losses else torch.tensor(0.0, device=self.device)

        if preds_list:
            preds_all = torch.cat(preds_list)
            trues_all = torch.cat(trues_list)
            for name, metric in self.metrics[f"{prefix}_metrics"].items():
                metric.update(preds_all, trues_all)
                self.log(f"{prefix}_ddG_{name}", metric, prog_bar=True, on_epoch=True, on_step=False)

        self.log(f"{prefix}_loss", loss, prog_bar=True, on_epoch=True)
        return loss

    def training_step(self, batch, batch_idx):
        return self.shared_eval(batch, batch_idx, "train")

    def validation_step(self, batch, batch_idx):
        return self.shared_eval(batch, batch_idx, "val")

    def test_step(self, batch, batch_idx):
        return self.shared_eval(batch, batch_idx, "test")

    def configure_optimizers(self):
        if getattr(self, "stage", 1) == 2:
            self.learn_rate /= 10.0
            self.print(f"Second-stage learning rate: {self.learn_rate}")

        param_groups = []

        if not getattr(self.cfg.model, "freeze_weights", False):
            lr_mpnn = self.mpnn_learn_rate or self.learn_rate
            param_groups.append({"params": self.model.prot_mpnn.parameters(), "lr": lr_mpnn})
        else:
            for p in self.model.prot_mpnn.parameters():
                p.requires_grad = False

        param_groups += [
            {"params": self.model.transformer_fusion.parameters()},
            {"params": self.model.pos_reduction.parameters()},
            {"params": self.model.ddg_out.parameters()},
        ]

        if getattr(self.model, "ipa", False):
            param_groups.append({"params": self.model.ipa.parameters()})

        optimizer = torch.optim.AdamW(param_groups, lr=self.learn_rate)

        if self.lr_schedule:
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="min", factor=0.5, patience=5
            )
            return {
                "optimizer": optimizer,
                "lr_scheduler": {"scheduler": scheduler,
                                 "monitor": "val_ddG_mse",
                                 "interval": "epoch",
                                 "frequency": 1},
            }

        return optimizer


def get_latest_checkpoint(folder="checkpoints"):
    if not os.path.exists(folder):
        return None

    ckpts = sorted(glob.glob(os.path.join(folder, "*.ckpt")))
    if len(ckpts) == 0:
        return None

    # choose newest checkpoint by modification time
    return max(ckpts, key=os.path.getmtime)

def train(cfg):
    print("========== CONFIG ==========")
    print(OmegaConf.to_yaml(cfg))
    print("============================")

    if getattr(cfg, "project", None):
        try:
            wandb.init(project=cfg.project, name=getattr(cfg, "name", "run"))
        except wandb.UsageError:
            print("WandB init failed — running offline.")
            wandb.init(mode="disabled")

    if len(cfg.datasets) == 1:
        dataset = cfg.datasets[0].lower()
        if dataset == "fireprot":
            train_dataset = FireProtDataset(cfg, "train")
            val_dataset = FireProtDataset(cfg, "val")
        elif dataset in {"megascale", "megascale_s669"}:
            suffix = "train_s669" if dataset.endswith("s669") else "train"
            train_dataset = MegaScaleDataset(cfg, suffix)
            val_dataset = MegaScaleDataset(cfg, "val")
        elif dataset.startswith("megascale_cv"):
            cv = dataset.split("_")[-1]
            train_dataset = MegaScaleDataset(cfg, f"cv_train_{cv}")
            val_dataset = MegaScaleDataset(cfg, f"cv_val_{cv}")
        else:
            raise ValueError(f"Unknown dataset {dataset}")
    else:
        train_dataset = ComboDataset(cfg, "train")
        val_dataset = ComboDataset(cfg, "val")

    num_workers = getattr(cfg.training, "num_workers", 0)
    train_loader = DataLoader(train_dataset, collate_fn=lambda x: x, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_dataset, collate_fn=lambda x: x, num_workers=max(1, num_workers // 2))

    ckpt_path = get_latest_checkpoint("checkpoints")
    if ckpt_path:
        print(f"\n Found checkpoint → Resuming from: {ckpt_path}\n")
        model_pl = TransferModelPL.load_from_checkpoint(ckpt_path, cfg=cfg)
    else:
        print("\n No checkpoint found → Starting from scratch\n")
        model_pl = TransferModelPL(cfg)

    model_pl.stage = 1

    filename = f"{cfg.name}_{{epoch:02d}}_{{val_ddG_spearman:.3f}}"
    ckpt_cb = ModelCheckpoint(
        monitor="val_ddG_spearman",
        mode="max",
        dirpath="checkpoints",
        filename=filename,
        save_top_k=2,
        save_last=True,
    )

    lr_cb = LearningRateMonitor(logging_interval="epoch")
    logger = WandbLogger(project=getattr(cfg, "project", None), name=cfg.name, log_model="all") if getattr(cfg, "project", None) else None
    max_epochs = getattr(cfg.training, "epochs", 100)

    trainer = pl.Trainer(
        accelerator="gpu",
        devices=1,
        max_epochs=max_epochs,
        precision=16,
        logger=logger,
        callbacks=[ckpt_cb, lr_cb],
        log_every_n_steps=10,
        deterministic=True,
        gradient_clip_val=1.0,
    )

    trainer.fit(model_pl, train_loader, val_loader, ckpt_path=ckpt_path)


if __name__ == "__main__":
    yaml_path = sys.argv[1] if len(sys.argv) > 1 else "config.yaml"
    cfg = OmegaConf.load(yaml_path)

    if os.path.exists("local.yaml"):
        cfg = OmegaConf.merge(cfg, OmegaConf.load("local.yaml"))

    cfg = OmegaConf.merge(cfg, OmegaConf.from_cli())

    train(cfg)
