import numpy as np
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class MF_svm(nn.Module):
    def __init__(
        self,
        n_factors=192,
        learning_rate=0.01,
        n_epochs=30,
        reg_lambda=5e-5,
        batch_size=4096,
        patience=3,
        verbose=True,
    ):
        super().__init__()
        self.n_factors = n_factors
        self.learning_rate = learning_rate
        self.n_epochs = n_epochs
        self.reg_lambda = reg_lambda
        self.batch_size = batch_size
        self.patience = patience
        self.verbose = verbose

        self.device = self._device()
        self.user_to_idx = None
        self.anime_to_idx = None
        self.global_bias = None
        self.svm_head = None
        self.svm_mean = None
        self.svm_scale = None
        self.ready = False

    @staticmethod
    def _device():
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    def _init_model(self, n_users, n_anime):
        self.user_emb = nn.Embedding(n_users, self.n_factors)
        self.anime_emb = nn.Embedding(n_anime, self.n_factors)
        self.user_bias = nn.Embedding(n_users, 1)
        self.anime_bias = nn.Embedding(n_anime, 1)
        self.global_bias = nn.Parameter(torch.zeros(()))
        nn.init.normal_(self.user_emb.weight, std=0.01)
        nn.init.normal_(self.anime_emb.weight, std=0.01)
        nn.init.zeros_(self.user_bias.weight)
        nn.init.zeros_(self.anime_bias.weight)
        self.to(self.device)
        self.ready = True

    def forward(self, users, anime):
        if self.svm_head is not None:
            return self.svm_head(self._svm_features(users, anime)).squeeze(1)

        score = (self.user_emb(users) * self.anime_emb(anime)).sum(dim=1)
        return score + self.user_bias(users).squeeze(1) + self.anime_bias(anime).squeeze(1) + self.global_bias

    def _svm_features(self, users, anime):
        user_emb = self.user_emb(users)
        anime_emb = self.anime_emb(anime)
        features = torch.cat(
            [
                user_emb * anime_emb,
                torch.abs(user_emb - anime_emb),
                self.user_bias(users),
                self.anime_bias(anime),
            ],
            dim=1,
        )
        if self.svm_mean is not None and self.svm_scale is not None:
            features = (features - self.svm_mean) / self.svm_scale
        return features

    def _make_loader(self, df, shuffle=True):
        if df is None:
            return None
        users = df["user_id"].map(self.user_to_idx)
        anime = df["anime_id"].map(self.anime_to_idx)
        mask = users.notna() & anime.notna()
        if not mask.any():
            return None
        users = torch.tensor(users[mask].to_numpy(dtype=np.int64), dtype=torch.long)
        anime = torch.tensor(anime[mask].to_numpy(dtype=np.int64), dtype=torch.long)
        labels = torch.tensor(df.loc[mask, "is_recommended"].to_numpy(dtype=np.float32))
        return DataLoader(TensorDataset(users, anime, labels), self.batch_size, shuffle=shuffle)

    def _loss(self, scores, labels):
        labels = labels.mul(2).sub(1)
        return torch.clamp(1 - scores * labels, min=0).mean()

    def fit(self, train_set, val_set=None):
        self.user_to_idx = {u: i for i, u in enumerate(sorted(train_set["user_id"].unique()))}
        self.anime_to_idx = {a: i for i, a in enumerate(sorted(train_set["anime_id"].unique()))}
        self._init_model(len(self.user_to_idx), len(self.anime_to_idx))

        train_loader = self._make_loader(train_set)
        val_loader = self._make_loader(val_set, shuffle=False)
        optimizer = torch.optim.Adam(self.parameters(), lr=self.learning_rate, weight_decay=float(self.reg_lambda))

        best_loss = float("inf")
        best_state = None
        wait = 0

        for epoch in range(1, self.n_epochs + 1):
            self.train()
            total = 0.0
            for users, anime, labels in train_loader:
                users, anime, labels = users.to(self.device), anime.to(self.device), labels.to(self.device)
                loss = self._loss(self(users, anime), labels)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total += loss.item()

            train_loss = total / len(train_loader)
            val_loss = self._val_loss(val_loader)
            if self.verbose:
                msg = f"[MF-SVM] Epoch {epoch}/{self.n_epochs} train: {train_loss:.6f}"
                if val_loss is not None:
                    msg += f" val: {val_loss:.6f}"
                print(msg)

            if val_loss is None:
                continue
            if val_loss < best_loss:
                best_loss = val_loss
                best_state = {k: v.detach().clone() for k, v in self.state_dict().items()}
                wait = 0
            else:
                wait += 1
                if wait >= self.patience:
                    if self.verbose:
                        print(f"[MF-SVM] Early stop at epoch {epoch}")
                    break

        if best_state:
            self.load_state_dict(best_state)

    def _val_loss(self, loader):
        if loader is None:
            return None
        self.eval()
        total = 0.0
        with torch.no_grad():
            for users, anime, labels in loader:
                users, anime, labels = users.to(self.device), anime.to(self.device), labels.to(self.device)
                total += self._loss(self(users, anime), labels).item()
        return total / len(loader)

    def predict(self, user_id, anime_list):
        if not self.ready or user_id not in self.user_to_idx:
            return [-0.1] * len(anime_list)
        valid = [a for a in anime_list if a in self.anime_to_idx]
        if not valid:
            return [-0.1] * len(anime_list)

        users = torch.full((len(valid),), self.user_to_idx[user_id], dtype=torch.long, device=self.device)
        anime = torch.tensor([self.anime_to_idx[a] for a in valid], dtype=torch.long, device=self.device)
        self.eval()
        with torch.no_grad():
            scores = self(users, anime).cpu().tolist()
        score_by_anime = dict(zip(valid, scores))
        return [score_by_anime.get(a, -0.1) for a in anime_list]

    def save(self, path):
        torch.save(
            {
                "state_dict": {k: v.detach().cpu() for k, v in self.state_dict().items()},
                "user_to_idx": self.user_to_idx,
                "anime_to_idx": self.anime_to_idx,
                "config": {
                    "n_factors": self.n_factors,
                    "learning_rate": self.learning_rate,
                    "n_epochs": self.n_epochs,
                    "reg_lambda": self.reg_lambda,
                    "batch_size": self.batch_size,
                    "patience": self.patience,
                },
            },
            path,
        )

    @classmethod
    def load(cls, path, train_df=None):
        state = torch.load(path, map_location=cls._device(), weights_only=False)
        model_state = state.get("state_dict") or state.get("model_state_dict") or state.get("model_state")
        if model_state is None:
            raise KeyError("Checkpoint must contain state_dict, model_state_dict, or model_state")

        if "user_embedding.weight" in model_state and "item_embedding.weight" in model_state:
            return cls._load_mf_svm_bundle(path, state, model_state, train_df)

        config = state.get("config") or {k: state[k] for k in ("n_factors", "learning_rate", "n_epochs", "reg_lambda", "patience") if k in state}
        model = cls(**config, verbose=False)
        model.user_to_idx = state["user_to_idx"]
        model.anime_to_idx = state["anime_to_idx"]
        model._init_model(len(model.user_to_idx), len(model.anime_to_idx))
        model.load_state_dict(model_state, strict=False)
        model.eval()
        return model

    @classmethod
    def _load_mf_svm_bundle(cls, path, state, model_state, train_df):
        path = Path(path)
        n_users, n_factors = model_state["user_embedding.weight"].shape
        n_anime = model_state["item_embedding.weight"].shape[0]

        model = cls(n_factors=int(n_factors), verbose=False)
        if "user_to_idx" in state and "anime_to_idx" in state:
            model.user_to_idx = state["user_to_idx"]
            model.anime_to_idx = state["anime_to_idx"]
        elif train_df is not None:
            model.user_to_idx = {u: i for i, u in enumerate(sorted(train_df["user_id"].unique()))}
            model.anime_to_idx = {a: i for i, a in enumerate(sorted(train_df["anime_id"].unique()))}
        else:
            raise KeyError(
                "Checkpoint does not contain user_to_idx/anime_to_idx. "
                "Pass train_df to MF_svm.load() so mappings can be rebuilt."
            )

        if len(model.user_to_idx) != n_users or len(model.anime_to_idx) != n_anime:
            raise ValueError(
                "Checkpoint size does not match train_df mappings: "
                f"checkpoint users/items=({n_users}, {n_anime}), "
                f"train_df users/items=({len(model.user_to_idx)}, {len(model.anime_to_idx)})"
            )

        model._init_model(n_users, n_anime)
        model.load_state_dict(
            {
                "global_bias": model_state["global_bias"],
                "user_emb.weight": model_state["user_embedding.weight"],
                "anime_emb.weight": model_state["item_embedding.weight"],
                "user_bias.weight": model_state["user_bias.weight"],
                "anime_bias.weight": model_state["item_bias.weight"],
            },
            strict=False,
        )

        linear_path = path.with_name("linear_svm_l6_best.pth")
        scaler_path = path.with_name("svm_scaler.pkl")
        if not linear_path.exists():
            raise FileNotFoundError(f"Missing linear SVM checkpoint: {linear_path}")
        if not scaler_path.exists():
            raise FileNotFoundError(f"Missing SVM scaler: {scaler_path}")

        linear_state = torch.load(linear_path, map_location=model.device, weights_only=False)
        linear_model_state = linear_state.get("state_dict") or linear_state.get("model_state_dict") or linear_state["model_state"]
        model.svm_head = nn.Linear(linear_model_state["linear.weight"].shape[1], linear_model_state["linear.weight"].shape[0])
        model.svm_head.load_state_dict(
            {
                "weight": linear_model_state["linear.weight"],
                "bias": linear_model_state["linear.bias"],
            }
        )

        import joblib

        scaler = joblib.load(scaler_path)
        model.svm_mean = torch.tensor(scaler.mean_, dtype=torch.float32, device=model.device)
        model.svm_scale = torch.tensor(scaler.scale_, dtype=torch.float32, device=model.device)
        model.svm_head.to(model.device)
        model.eval()
        return model
