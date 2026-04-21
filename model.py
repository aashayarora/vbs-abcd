import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl

from utilities import closure, distance_corr

class MLP(nn.Module):
    def __init__(self, input_size, hidden_layers, use_batchnorm=True, dropout=0.0):
        super().__init__()
        if not hidden_layers:
            raise ValueError("hidden_layers must contain at least one layer size")

        layers = []
        in_features = input_size
        for out_features in hidden_layers:
            layers.append(nn.Linear(in_features, out_features))
            if use_batchnorm:
                layers.append(nn.BatchNorm1d(out_features))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            in_features = out_features

        layers.append(nn.Linear(in_features, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x).squeeze(-1)


class ABCDLightningModule(pl.LightningModule):
    def __init__(
        self,
        input_size,
        hidden_layers,
        learning_rate=1e-3,
        bce_weight=1.0,
        disco_lambda=0.0,
        closure_lambda=0.0,
        closure_n_events_min=10,
        closure_symmetrize=True,
        flavor="single",
        use_batchnorm=True,
        dropout=0.0,
        weight_decay=1e-2,
        label_smoothing=0.0,
    ):
        super().__init__()
        if flavor not in {"single", "double"}:
            raise ValueError("flavor must be either 'single' or 'double'")

        if flavor == "single":
            self.model = MLP(
                input_size=input_size,
                hidden_layers=hidden_layers,
                use_batchnorm=use_batchnorm,
                dropout=dropout,
            )
        else:
            self.model = nn.ModuleList(
                [
                    MLP(
                        input_size=input_size,
                        hidden_layers=hidden_layers,
                        use_batchnorm=use_batchnorm,
                        dropout=dropout,
                    ),
                    MLP(
                        input_size=input_size,
                        hidden_layers=hidden_layers,
                        use_batchnorm=use_batchnorm,
                        dropout=dropout,
                    ),
                ]
            )

        self.learning_rate = learning_rate
        self.bce_weight = bce_weight
        self.disco_lambda = disco_lambda
        self.closure_lambda = closure_lambda
        self.closure_n_events_min = closure_n_events_min
        self.closure_symmetrize = closure_symmetrize
        self.flavor = flavor
        self.weight_decay = weight_decay
        self.label_smoothing = label_smoothing
        
        self.save_hyperparameters()

    def forward(self, x):
        if self.flavor == "single":
            return self.model(x)

        logits_0 = self.model[0](x)
        logits_1 = self.model[1](x)
        return torch.stack([logits_0, logits_1], dim=1)

    def _loss_components(self, batch):
        data, constraint_data, labels, weights = batch
        logits = self(data)

        if logits.ndim == 1:
            logits = logits.unsqueeze(-1)

        finite_core = (
            torch.all(torch.isfinite(logits), dim=1)
            & torch.isfinite(labels)
            & torch.isfinite(weights)
            & torch.isfinite(constraint_data[:, 0])
        )

        if finite_core.sum() <= 1:
            zero = logits.sum() * 0.0
            return {
                "loss": zero,
                "bce": zero,
                "disco": zero,
                "closure": zero,
                "bce_components": [zero],
            }

        logits = logits[finite_core]
        labels = labels[finite_core]
        weights = weights[finite_core]
        constraint_data = constraint_data[finite_core]

        smoothed_labels = labels.float()
        if self.label_smoothing > 0:
            smoothed_labels = smoothed_labels * (1.0 - self.label_smoothing) + 0.5 * self.label_smoothing

        scores = torch.sigmoid(logits)

        safe_weights = torch.clamp(weights, min=0.0)
        if torch.sum(safe_weights) <= 0:
            safe_weights = torch.ones_like(safe_weights)
        safe_weights = safe_weights / (torch.mean(safe_weights) + 1e-12)

        bce_components = []
        for head_idx in range(logits.shape[1]):
            bce_components.append(
                F.binary_cross_entropy_with_logits(
                    logits[:, head_idx],
                    smoothed_labels,
                    weight=safe_weights,
                )
            )
        bce = torch.stack(bce_components).sum()

        bkg_mask = labels < 0.5
        disco_term = torch.zeros(1, device=self.device, dtype=logits.dtype).squeeze(0)
        closure_term = torch.zeros(1, device=self.device, dtype=logits.dtype).squeeze(0)

        if bkg_mask.sum() > 2:
            bkg_scores = scores[bkg_mask]
            bkg_constraint = constraint_data[bkg_mask, 0]
            bkg_weights = safe_weights[bkg_mask]

            finite_mask = (
                torch.all(torch.isfinite(bkg_scores), dim=1)
                & torch.isfinite(bkg_constraint)
                & torch.isfinite(bkg_weights)
            )

            if finite_mask.sum() > 2:
                bkg_scores = bkg_scores[finite_mask]
                bkg_constraint = bkg_constraint[finite_mask]
                bkg_weights = bkg_weights[finite_mask]

                bkg_score_0 = bkg_scores[:, 0]

                if self.flavor == "single":
                    if (torch.max(bkg_score_0) - torch.min(bkg_score_0) > 1e-8) and (
                        torch.max(bkg_constraint) - torch.min(bkg_constraint) > 1e-8
                    ):
                        disco_term = distance_corr(
                            bkg_score_0,
                            bkg_constraint,
                            bkg_weights,
                            power=2,
                        )
                else:
                    bkg_score_1 = bkg_scores[:, 1]
                    if (torch.max(bkg_score_0) - torch.min(bkg_score_0) > 1e-8) and (
                        torch.max(bkg_score_1) - torch.min(bkg_score_1) > 1e-8
                    ):
                        disco_term = distance_corr(bkg_score_0, bkg_score_1, bkg_weights, power=2)

        if bkg_mask.sum() > max(4, self.closure_n_events_min):
            finite_mask_all = (
                torch.all(torch.isfinite(scores), dim=1)
                & torch.isfinite(constraint_data[:, 0])
                & torch.isfinite(safe_weights)
                & torch.isfinite(labels)
            )
            closure_mask = bkg_mask & finite_mask_all
            if closure_mask.sum() > max(4, self.closure_n_events_min):
                try:
                    closure_labels = torch.zeros_like(labels[closure_mask])
                    closure_term = closure(
                        var_1=scores[:, 0][closure_mask],
                        var_2=(
                            constraint_data[:, 0][closure_mask]
                            if self.flavor == "single"
                            else scores[:, 1][closure_mask]
                        ),
                        weights=safe_weights[closure_mask],
                        labels=closure_labels,
                        symmetrize=self.closure_symmetrize,
                        n_events_min=self.closure_n_events_min,
                    )
                except Exception:
                    closure_term = torch.zeros(1, device=self.device, dtype=logits.dtype).squeeze(0)

        total_loss = (
            self.bce_weight * bce
            + self.disco_lambda * disco_term
            + self.closure_lambda * closure_term
        )
        total_loss = torch.nan_to_num(total_loss, nan=0.0, posinf=1e6, neginf=0.0)

        return {
            "loss": total_loss,
            "bce": bce,
            "disco": disco_term,
            "closure": closure_term,
            "bce_components": bce_components,
        }

    def training_step(self, batch, batch_idx):
        losses = self._loss_components(batch)
        self.log("train_loss", losses["loss"], on_step=False, on_epoch=True, prog_bar=True)
        self.log("train_bce", losses["bce"], on_step=False, on_epoch=True)
        for idx, bce_i in enumerate(losses["bce_components"]):
            self.log(f"train_bce_{idx}", bce_i, on_step=False, on_epoch=True)
        self.log("train_disco", losses["disco"], on_step=False, on_epoch=True)
        self.log("train_closure", losses["closure"], on_step=False, on_epoch=True)
        return losses["loss"]

    def validation_step(self, batch, batch_idx):
        losses = self._loss_components(batch)
        self.log("val_loss", losses["loss"], on_step=False, on_epoch=True, prog_bar=True)
        self.log("val_bce", losses["bce"], on_step=False, on_epoch=True)
        for idx, bce_i in enumerate(losses["bce_components"]):
            self.log(f"val_bce_{idx}", bce_i, on_step=False, on_epoch=True)
        self.log("val_disco", losses["disco"], on_step=False, on_epoch=True)
        self.log("val_closure", losses["closure"], on_step=False, on_epoch=True)

    def configure_optimizers(self):
        return torch.optim.AdamW(
            self.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )
