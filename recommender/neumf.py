import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class NeuMF(nn.Module):
    def __init__(
        self,
        n_factors=32,
        layers=None,
        dropout=0.2,
        learning_rate=0.001,
        n_epochs=20,
        reg_lambda=1e-4,
        batch_size=2048,
        patience=3,
        verbose=True,
    ):
        super().__init__()
        self.n_factors = n_factors
        self.layers = layers or [64, 32, 16]
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.n_epochs = n_epochs
        self.reg_lambda = reg_lambda
        self.batch_size = batch_size
        self.patience = patience
        self.verbose = verbose

        self.device = self._device()
        self.user_to_idx = None
        self.anime_to_idx = None
        self.ready = False

    @staticmethod
    def _device():
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    def _init_model(self, n_users, n_anime):
        self.gmf_user = nn.Embedding(n_users, self.n_factors)
        self.gmf_anime = nn.Embedding(n_anime, self.n_factors)
        self.mlp_user = nn.Embedding(n_users, self.layers[0] // 2)
        self.mlp_anime = nn.Embedding(n_anime, self.layers[0] // 2)

        blocks = []
        for in_dim, out_dim in zip(self.layers, self.layers[1:]):
            blocks += [nn.Linear(in_dim, out_dim), nn.ReLU()]
            if self.dropout:
                blocks.append(nn.Dropout(self.dropout))
        self.mlp = nn.Sequential(*blocks)
        self.head = nn.Linear(self.n_factors + self.layers[-1], 1)
        self.to(self.device)
        self.ready = True

    def forward(self, users, anime):
        gmf = self.gmf_user(users) * self.gmf_anime(anime)
        mlp_input = torch.cat([self.mlp_user(users), self.mlp_anime(anime)], dim=1)
        return self.head(torch.cat([gmf, self.mlp(mlp_input)], dim=1)).squeeze(1)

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

    def fit(self, train_set, val_set=None):
        self.user_to_idx = {u: i for i, u in enumerate(sorted(train_set["user_id"].unique()))}
        self.anime_to_idx = {a: i for i, a in enumerate(sorted(train_set["anime_id"].unique()))}
        self._init_model(len(self.user_to_idx), len(self.anime_to_idx))

        train_loader = self._make_loader(train_set)
        val_loader = self._make_loader(val_set, shuffle=False)
        optimizer = torch.optim.Adam(self.parameters(), lr=self.learning_rate, weight_decay=float(self.reg_lambda))
        criterion = nn.BCEWithLogitsLoss()

        best_loss = float("inf")
        best_state = None
        wait = 0

        for epoch in range(1, self.n_epochs + 1):
            train_loss = self._run_epoch(train_loader, optimizer, criterion)
            val_loss = self._val_loss(val_loader, criterion)
            if self.verbose:
                msg = f"[NeuMF] Epoch {epoch}/{self.n_epochs} train: {train_loss:.6f}"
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
                        print(f"[NeuMF] Early stop at epoch {epoch}")
                    break

        if best_state:
            self.load_state_dict(best_state)

    def _run_epoch(self, loader, optimizer, criterion):
        self.train()
        total = 0.0
        for users, anime, labels in loader:
            users, anime, labels = users.to(self.device), anime.to(self.device), labels.to(self.device)
            loss = criterion(self(users, anime), labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()
        return total / len(loader)

    def _val_loss(self, loader, criterion):
        if loader is None:
            return None
        self.eval()
        total = 0.0
        with torch.no_grad():
            for users, anime, labels in loader:
                users, anime, labels = users.to(self.device), anime.to(self.device), labels.to(self.device)
                total += criterion(self(users, anime), labels).item()
        return total / len(loader)

    def predict(self, user_id, anime_list):
        if not self.ready or user_id not in self.user_to_idx:
            return [0.49] * len(anime_list)
        valid = [a for a in anime_list if a in self.anime_to_idx]
        if not valid:
            return [0.49] * len(anime_list)

        users = torch.full((len(valid),), self.user_to_idx[user_id], dtype=torch.long, device=self.device)
        anime = torch.tensor([self.anime_to_idx[a] for a in valid], dtype=torch.long, device=self.device)
        self.eval()
        with torch.no_grad():
            scores = torch.sigmoid(self(users, anime)).cpu().tolist()
        score_by_anime = dict(zip(valid, scores))
        return [score_by_anime.get(a, 0.49) for a in anime_list]

    def save(self, path):
        torch.save(
            {
                "state_dict": {k: v.detach().cpu() for k, v in self.state_dict().items()},
                "user_to_idx": self.user_to_idx,
                "anime_to_idx": self.anime_to_idx,
                "config": {
                    "n_factors": self.n_factors,
                    "layers": self.layers,
                    "dropout": self.dropout,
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
    def load(cls, path):
        state = torch.load(path, map_location=cls._device(), weights_only=False)
        config = state.get("config") or {
            k: state[k]
            for k in ("n_factors", "layers", "dropout", "learning_rate", "n_epochs", "reg_lambda", "batch_size", "patience")
            if k in state
        }
        model = cls(**config, verbose=False)
        model.user_to_idx = state["user_to_idx"]
        model.anime_to_idx = state["anime_to_idx"]
        model._init_model(len(model.user_to_idx), len(model.anime_to_idx))
        model.load_state_dict(model._normalize_state_dict(state.get("state_dict") or state.get("model_state_dict")))
        model.eval()
        return model

    @staticmethod
    def _normalize_state_dict(state_dict):
        rename = {
            "user_emb_gmf.weight": "gmf_user.weight",
            "anime_emb_gmf.weight": "gmf_anime.weight",
            "user_emb_mlp.weight": "mlp_user.weight",
            "anime_emb_mlp.weight": "mlp_anime.weight",
        }
        return {rename.get(key, key): value for key, value in state_dict.items()}
