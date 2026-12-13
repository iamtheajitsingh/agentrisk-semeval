import torch
from torch import nn
from torch.nn import functional as F


class RiskHead(nn.Module):
    """Ordinal/regression severity head with optional training-only multi-task risk_domains & risk_drivers heads."""

    def __init__(self, width, objective, dropout, n_domains=0, n_drivers=0):
        super().__init__()
        self.objective = objective
        self.drop = nn.Dropout(dropout)
        self.score = nn.Linear(width, 4 if objective == "corn" else 1)
        if objective in ("coral", "hybrid"):
            self.gaps = nn.Parameter(torch.zeros(3))
        if objective == "hybrid":
            self.regression = nn.Linear(width, 1)
        self.domain_head = nn.Linear(width, n_domains) if n_domains > 0 else None
        self.driver_head = nn.Linear(width, n_drivers) if n_drivers > 0 else None

    def forward(
        self,
        hidden,
        y=None,
        weight=0.5,
        sample_weight=None,
        y_domains=None,
        y_drivers=None,
        aux_weight=0.25,
    ):
        hidden = self.drop(hidden)
        logits = self.score(hidden)
        if self.objective in ("mae", "mse"):
            pred = logits.flatten()
            if y is None:
                return pred, None
            err = (pred - y.float()).abs() if self.objective == "mae" else (pred - y.float()).pow(2)
            loss = (err * sample_weight.to(hidden.device)).mean() if sample_weight is not None else err.mean()
        else:
            levels = torch.arange(1, 5, device=hidden.device)
            if self.objective != "corn":
                offsets = torch.cat([logits.new_zeros(1), F.softplus(self.gaps).cumsum(0)])
                logits = logits - offsets
            prob = logits.sigmoid()
            if self.objective == "corn":
                prob = prob.cumprod(1)
            pred = 1 + prob.sum(1)
            if self.objective == "hybrid":
                reg = self.regression(hidden).flatten()
                pred = (1 - weight) * pred + weight * reg
            if y is None:
                return pred, None
            loss_mat = F.binary_cross_entropy_with_logits(logits, (y[:, None] > levels).float(), reduction="none")
            if sample_weight is not None:
                w_mat = sample_weight.to(hidden.device)[:, None].expand_as(loss_mat)
                if self.objective == "corn":
                    mask = y[:, None] >= levels
                    loss = (loss_mat[mask] * w_mat[mask]).mean()
                else:
                    loss = (loss_mat * w_mat).mean()
            else:
                if self.objective == "corn":
                    loss_mat = loss_mat[y[:, None] >= levels]
                loss = loss_mat.mean()
            if self.objective == "hybrid":
                reg_err = (reg - y.float()).abs()
                reg_loss = (reg_err * sample_weight.to(hidden.device)).mean() if sample_weight is not None else reg_err.mean()
                loss = (1 - weight) * loss + weight * reg_loss

        aux_losses = []
        if self.domain_head is not None and y_domains is not None:
            aux_losses.append(F.binary_cross_entropy_with_logits(self.domain_head(hidden), y_domains.float().to(hidden.device)))
        if self.driver_head is not None and y_drivers is not None:
            aux_losses.append(F.binary_cross_entropy_with_logits(self.driver_head(hidden), y_drivers.float().to(hidden.device)))
        if aux_losses:
            loss = loss + aux_weight * sum(aux_losses) / len(aux_losses)
        return pred, loss
