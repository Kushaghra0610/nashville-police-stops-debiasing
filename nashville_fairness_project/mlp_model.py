"""
mlp_model.py  (was model2.py)
=============================
The MLP network used by mlp_adversarial.py. Only the network lives here;
training, thresholds and evaluation are in mlp_adversarial.py.

  alpha = 0  -> plain classifier: "will this stop be searched?"
  alpha > 0  -> adversarial debiasing (Zhang, Lemoine & Mitchell, 2018)

Architecture (fixed)
--------------------
  Predictor : n_features -> 256 -> 128 -> 64 -> 1 logit   (ReLU + Dropout 0.2)
  Adversary : 3 -> 32 -> 32 -> 3 race scores              (ReLU)
              input = [logit * y, logit * (1 - y), y]

Predictor features (race is never one of them):
  lat, lng, hour, age, male, p_* (precinct one-hot), v_* (violation one-hot)

Usage (see mlp_adversarial.py):
    from mlp_model import SearchNet
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import lightning as L
from typing import cast


ALLOWED = ("lat", "lng", "hour", "age", "male")


def allowed_columns(feature_names):
    """Indices of the columns the predictor may use."""
    keep = []
    for i, name in enumerate(feature_names):
        name = str(name)
        if name in ALLOWED or name.startswith("p_") or name.startswith("v_"):
            keep.append(i)
    return keep


class Predictor(nn.Module):
    """Stop features -> logit of P(search)."""

    def __init__(self, n_features):
        super().__init__()
        self.fc1 = nn.Linear(n_features, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 64)
        self.out = nn.Linear(64, 1)
        self.drop = nn.Dropout(0.2)

    def forward(self, x):
        x = self.drop(F.relu(self.fc1(x)))
        x = self.drop(F.relu(self.fc2(x)))
        x = self.drop(F.relu(self.fc3(x)))
        return self.out(x).squeeze(1)


class Adversary(nn.Module):
    """[logit*y, logit*(1-y), y] -> scores for black / hispanic / white."""

    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(3, 32)
        self.fc2 = nn.Linear(32, 32)
        self.out = nn.Linear(32, 3)

    def forward(self, logit, y):
        x = torch.stack([logit * y, logit * (1 - y), y], dim=1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.out(x)


class SearchNet(L.LightningModule):

    def __init__(self, feature_names, class_weights, alpha=0.0, lr=1e-3, adv_lr=1e-3):
        super().__init__()
        self.save_hyperparameters(ignore=["class_weights"])
        self.automatic_optimization = False   # we do the Zhang update by hand
        self.alpha = float(alpha)
        self.lr = float(lr)
        self.adv_lr = float(adv_lr)

        idx = allowed_columns(feature_names)
        self.used_features = [str(feature_names[i]) for i in idx]
        self.register_buffer("feature_idx", torch.tensor(idx, dtype=torch.long))
        self.register_buffer("class_weights", class_weights)
        self.register_buffer("threshold", torch.tensor(0.5))

        self.predictor = Predictor(len(idx))
        self.adversary = Adversary()

    # ---------- forward ----------

    def forward(self, x):
        """x = full feature matrix; only allowed columns reach the predictor."""
        result = self.predictor(x[:, torch.as_tensor(self.feature_idx)])
        return cast(torch.Tensor, result)

    def adv_loss(self, logit, y, race):
        scores = self.adversary(logit, y)
        weights = torch.as_tensor(self.class_weights, dtype=torch.float32)
        return F.cross_entropy(scores, race, weight=weights)

    # ---------- training ----------

    def training_step(self, batch, batch_idx):
        _ = batch_idx
        x, y, race = batch
        optimizers = list(getattr(self, "optimizers")())
        opt_pred = optimizers[0]
        opt_adv = optimizers[1]

        logit = SearchNet.forward(self, x)
        loss_pred = F.binary_cross_entropy_with_logits(logit, y)

        # 1) Adversary step: learn to guess race.  detach() = predictor untouched.
        loss_adv = self.adv_loss(logit.detach(), y, race)
        opt_adv.zero_grad()
        self.manual_backward(loss_adv)
        opt_adv.step()

        # 2) Predictor step.
        opt_pred.zero_grad()
        params = list(self.predictor.parameters())

        if self.alpha == 0:
            self.manual_backward(loss_pred)           # ordinary training
        else:
            # Zhang et al.:  g = gP - proj_{gA}(gP) - alpha * gA
            gP = torch.autograd.grad(loss_pred, params, retain_graph=True)
            gA = torch.autograd.grad(self.adv_loss(logit, y, race), params)
            gP = torch.cat([g.flatten() for g in gP])
            gA = torch.cat([g.flatten() for g in gA])

            unit = gA / (gA.norm() + 1e-12)
            g = gP - torch.dot(gP, unit) * unit - self.alpha * gA

            # write the combined vector back into each parameter's .grad
            start = 0
            for p in params:
                n = p.numel()
                p.grad = g[start:start + n].view_as(p).clone()
                start += n

        opt_pred.step()

        # adv_loss near ln(3) = 1.099 -> adversary cannot guess race
        self.log_dict({"pred_loss": loss_pred, "adv_loss": loss_adv},
                      prog_bar=True, on_step=False, on_epoch=True)

    def configure_optimizers(self):
        opt_pred = torch.optim.Adam(self.predictor.parameters(), lr=self.lr)
        opt_adv = torch.optim.Adam(self.adversary.parameters(), lr=self.adv_lr)
        return opt_pred, opt_adv

    # ---------- inference ----------

    @torch.no_grad()
    def predict_proba(self, x):
        """P(search) in [0, 1] as a numpy array."""
        self.eval()
        logit = cast(torch.Tensor, SearchNet.forward(self, x))
        probabilities = torch.sigmoid(logit)
        return probabilities.cpu().numpy()

    def set_threshold(self, thr):
        threshold = torch.as_tensor(self.threshold)
        threshold.fill_(float(thr))

    @torch.no_grad()
    def predict(self, x):
        """1 = predict search, 0 = no search."""
        threshold = torch.as_tensor(self.threshold)
        threshold_value = float(threshold.item())
        return (self.predict_proba(x) >= threshold_value).astype(np.int64)
