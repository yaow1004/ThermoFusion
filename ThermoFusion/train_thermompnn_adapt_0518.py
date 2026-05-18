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
    return {
        "r2": R2Score(),
        "mse": MeanSquaredError(squared=True),
        "rmse": MeanSquaredError(squared=False),
        "spearman": SpearmanCorrCoef(),
    }

class TransferModelPL(pl.LightningModule):

    def __init__(self, cfg):
        super().__init__()
        self.save_hyperparameters(OmegaConf.to_container(cfg, resolve=True,))
        self.cfg = cfg
        self.model = TransferModel(cfg)
        self.learn_rate = cfg.training.learn_rate
        self.mpnn_learn_rate = getattr(cfg.training, "mpnn_learn_rate", None,)
        self.lr_schedule = getattr(cfg.training, "lr_schedule", True,)
        self.warmup_epochs = getattr(cfg.training, "warmup_epochs", 3,)
        self.weight_decay = getattr(cfg.training, "weight_decay", 1e-4,)
        self.metrics = nn.ModuleDict()

        for split in ("train_metrics", "val_metrics", "test_metrics",):
            self.metrics[split] = nn.ModuleDict(
                {
                    name: metric
                    for name, metric in get_metrics().items()
                }
            )

    def forward(self, *args, **kwargs):
        return self.model(*args, **kwargs)

    def shared_eval(self, batch, batch_idx, prefix: str,):
        mut_pdb, mutations = batch[0]
        preds, _ = self(mut_pdb, mutations,)
        ddg_losses = []
        preds_list = []
        trues_list = []

        for mut, out in zip(mutations, preds):
            if out is None:
                continue
            if getattr(mut, "ddG", None) is None:
                continue

            ddg_pred = out["ddG"].view(-1)
            ddg_true = (mut.ddG.to(ddg_pred.device).view(-1).float())

            if torch.isnan(ddg_pred).any():
                continue

            if torch.isnan(ddg_true).any():
                continue

            ddg_pred = torch.clamp(ddg_pred, min=-15.0, max=15.0,)
            loss = F.huber_loss(ddg_pred, ddg_true, delta=1.0,)
            ddg_losses.append(loss)
            preds_list.append(ddg_pred.detach())
            trues_list.append(ddg_true.detach())

        if len(ddg_losses) == 0:
            loss = torch.tensor(0.0, device=self.device, requires_grad=True,)
            self.log(
                f"{prefix}_loss",
                loss,
                prog_bar=True,
                on_epoch=True,
                sync_dist=True,
            )
            return loss

        loss = torch.stack(ddg_losses).mean()
        preds_all = torch.cat(preds_list)
        trues_all = torch.cat(trues_list)

        for name, metric in self.metrics[f"{prefix}_metrics"].items():
            metric.update(preds_all, trues_all,)
            self.log(
                f"{prefix}_ddG_{name}",
                metric,
                prog_bar=(name == "spearman"),
                on_step=False,
                on_epoch=True,
                sync_dist=True,
            )
        self.log(
            f"{prefix}_loss",
            loss,
            prog_bar=True,
            on_epoch=True,
            on_step=False,
            sync_dist=True,
        )
        return loss

    def training_step(self, batch, batch_idx,):
        return self.shared_eval(batch, batch_idx, "train",)

    def validation_step(self, batch, batch_idx,):
        return self.shared_eval(batch, batch_idx,"val",)

    def test_step(self, batch, batch_idx,):
        return self.shared_eval(batch, batch_idx, "test",)

    def configure_optimizers(self):
        param_groups = []
        if not getattr(self.cfg.model, "freeze_weights", False,):
            lr_mpnn = (self.mpnn_learn_rate or self.learn_rate * 0.25)
            param_groups.append(
                {
                    "params": self.model.prot_mpnn.parameters(),
                    "lr": lr_mpnn,
                }
            )
        else:
            for p in self.model.prot_mpnn.parameters():
                p.requires_grad = False
        param_groups.append(
            {
                "params": self.model.struct_modulator.parameters(),
                "lr": self.learn_rate,
            }
        )
        param_groups.append(
            {
                "params": self.model.struct_gate.parameters(),
                "lr": self.learn_rate,
            }
        )
        param_groups.append(
            {
                "params": self.model.pos_reduction.parameters(),
                "lr": self.learn_rate,
            }
        )
        param_groups.append(
            {
                "params": self.model.ddg_out.parameters(),
                "lr": self.learn_rate,
            }
        )
        if getattr(self.model, "ipa", None,) is not None:
            param_groups.append(
                {
                    "params": self.model.ipa.parameters(),
                    "lr": self.learn_rate * 0.3,
                }
            )
        if not self.model.freeze_esm:
            esm_lr = getattr(
                self.cfg.training,
                "esm_learn_rate",
                self.learn_rate * 0.02,
            )
            param_groups.append(
                {
                    "params": self.model.esm_model.parameters(),
                    "lr": esm_lr,
                }
            )
        optimizer = torch.optim.AdamW(param_groups,lr=self.learn_rate, weight_decay=self.weight_decay, betas=(0.9, 0.95),)
        if not self.lr_schedule:
            return optimizer
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2, eta_min=self.learn_rate * 0.01,)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
                "frequency": 1,
            },
        }

def get_latest_checkpoint(folder="checkpoints",):
    if not os.path.exists(folder):
        return None
    ckpts = sorted(
        glob.glob(os.path.join(folder, "*.ckpt")))
    if len(ckpts) == 0:
        return None
    return max(ckpts, key=os.path.getmtime,)

def build_datasets(cfg):
    if len(cfg.datasets) == 1:
        dataset = cfg.datasets[0].lower()
        if dataset == "fireprot":
            train_dataset = FireProtDataset(cfg, "train",)
            val_dataset = FireProtDataset(cfg, "val",)
        elif dataset in {"megascale", "megascale_s669",}:
            suffix = (
                "train_s669"
                if dataset.endswith("s669")
                else "train"
            )
            train_dataset = MegaScaleDataset(cfg, suffix,)
            val_dataset = MegaScaleDataset(cfg, "val",)

        elif dataset.startswith("megascale_cv"):
            cv = dataset.split("_")[-1]
            train_dataset = MegaScaleDataset(cfg,f"cv_train_{cv}",)
            val_dataset = MegaScaleDataset(cfg, f"cv_val_{cv}",)
        else:
            raise ValueError(f"Unknown dataset {dataset}")
    else:
        train_dataset = ComboDataset(cfg, "train",)
        val_dataset = ComboDataset(cfg, "val",)
    return train_dataset, val_dataset

def train(cfg):
    print("========== CONFIG ==========")
    print(OmegaConf.to_yaml(cfg))
    print("============================")
    logger = None
    if getattr(cfg, "project", None):
        try:
            wandb.init(
                project=cfg.project,
                name=getattr(cfg, "name", "run",),)
            logger = WandbLogger(project=cfg.project, name=cfg.name, log_model="all",)
        except wandb.UsageError:
            print("WandB init failed — running offline.")
            wandb.init(mode="disabled")
    train_dataset, val_dataset = build_datasets(cfg)
    num_workers = getattr(cfg.training, "num_workers", 0,)
    train_loader = DataLoader(
        train_dataset,
        batch_size=1,
        shuffle=True,
        collate_fn=lambda x: x,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        collate_fn=lambda x: x,
        num_workers=max(1, num_workers // 2,),
        pin_memory=True,
        persistent_workers=(
            num_workers > 0
        ),
    )
    ckpt_path = get_latest_checkpoint("checkpoints")
    if ckpt_path:
        print(
            f"\nFound checkpoint → "
            f"Resuming from: {ckpt_path}\n"
        )
        model_pl = TransferModelPL.load_from_checkpoint(ckpt_path, cfg=cfg,)
    else:
        print(
            "\nNo checkpoint found → "
            "Starting from scratch\n"
        )
        model_pl = TransferModelPL(cfg)

    filename = (
        f"{cfg.name}"
        "_{epoch:02d}"
        "_{val_ddG_spearman:.3f}"
    )

    ckpt_cb = ModelCheckpoint(
        monitor="val_ddG_spearman",
        mode="max",
        dirpath="checkpoints",
        filename=filename,
        save_top_k=3,
        save_last=True,
        auto_insert_metric_name=False,
    )
    lr_cb = LearningRateMonitor(logging_interval="epoch")
    max_epochs = getattr(cfg.training, "epochs", 100,)
    trainer = pl.Trainer(
        accelerator="gpu", 
        devices=1, 
        max_epochs=max_epochs,
        precision="16-mixed",
        logger=logger,
        callbacks=[ckpt_cb, lr_cb,],
        log_every_n_steps=10,
        deterministic=True,
        benchmark=True,
        detect_anomaly=False,
        gradient_clip_val=2.0,
        accumulate_grad_batches=getattr(cfg.training, "grad_accumulation", 1,),
        enable_progress_bar=True,
    )
    trainer.fit(model_pl, train_loader, val_loader, ckpt_path=ckpt_path,)

if __name__ == "__main__":
    yaml_path = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "config.yaml"
    )
    cfg = OmegaConf.load(yaml_path)
    if os.path.exists("local.yaml"):
        cfg = OmegaConf.merge(cfg, OmegaConf.load("local.yaml"),)
    cfg = OmegaConf.merge(cfg, OmegaConf.from_cli(),)
    train(cfg)