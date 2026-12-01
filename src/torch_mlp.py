"""A PyTorch neural network wrapped as a scikit-learn classifier.

Wrapping it (fit / predict_proba / get_params) lets it run through exactly the same
preprocessing pipeline, GridSearchCV and cross-validation as every other model, so the
comparison stays fair. PyTorch is imported inside fit/predict, so the rest of the
project works without it installed.

The training loop is the same one used in notebooks/04_pytorch_mlp.ipynb:
predict -> loss -> backward() -> optimizer step, with early stopping on a held-out
part of the training data it is given (never on the outer test fold).
"""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import train_test_split


def _to_float32(X):
    if hasattr(X, "toarray"):          # sparse output from the preprocessor
        X = X.toarray()
    return np.asarray(X, dtype=np.float32)


class TorchMLPClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, hidden=(64, 32), lr=1e-3, weight_decay=1e-4, batch_size=256,
                 max_epochs=100, patience=8, val_fraction=0.15, random_state=42):
        self.hidden = hidden
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.val_fraction = val_fraction
        self.random_state = random_state

    def fit(self, X, y):
        import torch
        import torch.nn as nn

        X = _to_float32(X)
        y = np.asarray(y).astype(np.float32)
        self.classes_ = np.array([0, 1])
        torch.manual_seed(self.random_state)

        X_fit, X_val, y_fit, y_val = train_test_split(
            X, y, test_size=self.val_fraction, stratify=y, random_state=self.random_state)
        Xf, Xv = torch.from_numpy(X_fit), torch.from_numpy(X_val)
        yf, yv = torch.from_numpy(y_fit), torch.from_numpy(y_val)

        layers, d = [], X.shape[1]
        for h in self.hidden:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        layers.append(nn.Linear(d, 1))      # one logit; sigmoid is applied in the loss / predict
        model = nn.Sequential(*layers)

        loss_fn = nn.BCEWithLogitsLoss()
        opt = torch.optim.Adam(model.parameters(), lr=self.lr, weight_decay=self.weight_decay)

        best_val, best_state, best_epoch, bad = float("inf"), None, 0, 0
        n = len(Xf)
        for epoch in range(1, self.max_epochs + 1):
            model.train()
            perm = torch.randperm(n)
            for i in range(0, n, self.batch_size):
                idx = perm[i:i + self.batch_size]
                opt.zero_grad()
                loss = loss_fn(model(Xf[idx]).squeeze(1), yf[idx])
                loss.backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                val_loss = loss_fn(model(Xv).squeeze(1), yv).item()
            if val_loss < best_val - 1e-4:
                best_val, best_epoch, bad = val_loss, epoch, 0
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break

        model.load_state_dict(best_state)
        self.model_ = model.eval()
        self.best_epoch_ = best_epoch
        self.best_val_loss_ = best_val
        return self

    def predict_proba(self, X):
        import torch

        X = torch.from_numpy(_to_float32(X))
        with torch.no_grad():
            p = torch.sigmoid(self.model_(X).squeeze(1)).numpy()
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
