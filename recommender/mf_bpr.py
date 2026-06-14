import random

import torch
import torch.nn as nn


class MF_bpr(nn.Module):
    def __init__(
        self,
        n_factors=256,
        learning_rate=5e-4,
        n_epochs=10,
        reg_lambda=1e-4,
        batch_size=2048,
        n_negatives=10,
        patience=3,
        verbose=True,
    ):
        super().__init__()
        self.n_factors = n_factors
        self.learning_rate = learning_rate
        self.n_epochs = n_epochs
        self.reg_lambda = reg_lambda
        self.batch_size = batch_size
        self.n_negatives = n_negatives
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
        self.user_emb = nn.Embedding(n_users, self.n_factors)
        self.anime_emb = nn.Embedding(n_anime, self.n_factors)
        self.user_bias = nn.Embedding(n_users, 1)
        self.anime_bias = nn.Embedding(n_anime, 1)
        nn.init.normal_(self.user_emb.weight, std=0.01)
        nn.init.normal_(self.anime_emb.weight, std=0.01)
        nn.init.zeros_(self.user_bias.weight)
        nn.init.zeros_(self.anime_bias.weight)
        self.to(self.device)
        self.ready = True

    def forward(self, users, anime):
        score = (self.user_emb(users) * self.anime_emb(anime)).sum(dim=1)
        return score + self.user_bias(users).squeeze(1) + self.anime_bias(anime).squeeze(1)

    def _make_triples(self, df):
        positives = {}
        negatives = {}
        for user_id, anime_id, label in df[["user_id", "anime_id", "is_recommended"]].itertuples(index=False):
            if user_id not in self.user_to_idx or anime_id not in self.anime_to_idx:
                continue
            target = positives if int(label) == 1 else negatives
            target.setdefault(user_id, []).append(anime_id)

        triples = []
        for user_id, pos_items in positives.items():
            neg_items = negatives.get(user_id, [])
            if not neg_items:
                continue
            user = self.user_to_idx[user_id]
            for pos_item in pos_items:
                sampled = random.sample(neg_items, min(len(neg_items), self.n_negatives))
                for neg_item in sampled:
                    triples.append((user, self.anime_to_idx[pos_item], self.anime_to_idx[neg_item]))
        return triples

    def fit(self, train_set, val_set=None):
        self.user_to_idx = {u: i for i, u in enumerate(sorted(train_set["user_id"].unique()))}
        self.anime_to_idx = {a: i for i, a in enumerate(sorted(train_set["anime_id"].unique()))}
        self._init_model(len(self.user_to_idx), len(self.anime_to_idx))

        triples = self._make_triples(train_set)
        if not triples:
            raise ValueError("MF_bpr needs users with both positive and negative samples.")

        optimizer = torch.optim.Adam(self.parameters(), lr=self.learning_rate, weight_decay=float(self.reg_lambda))
        best_loss = float("inf")
        best_state = None
        wait = 0

        for epoch in range(1, self.n_epochs + 1):
            train_loss = self._train_epoch(triples, optimizer)
            val_loss = self._val_loss(val_set)
            if self.verbose:
                msg = f"[MF-BPR] Epoch {epoch}/{self.n_epochs} train: {train_loss:.6f}"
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
                        print(f"[MF-BPR] Early stop at epoch {epoch}")
                    break

        if best_state:
            self.load_state_dict(best_state)

    def _train_epoch(self, triples, optimizer):
        random.shuffle(triples)
        self.train()
        total = 0.0
        batches = 0

        for start in range(0, len(triples), self.batch_size):
            batch = triples[start : start + self.batch_size]
            users, pos, neg = zip(*batch)
            users = torch.tensor(users, dtype=torch.long, device=self.device)
            pos = torch.tensor(pos, dtype=torch.long, device=self.device)
            neg = torch.tensor(neg, dtype=torch.long, device=self.device)

            loss = -torch.nn.functional.logsigmoid(self(users, pos) - self(users, neg)).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()
            batches += 1
        return total / max(batches, 1)

    def _val_loss(self, val_set):
        if val_set is None:
            return None
        triples = self._make_triples(val_set)
        if not triples:
            return None

        self.eval()
        total = 0.0
        batches = 0
        with torch.no_grad():
            for start in range(0, len(triples), self.batch_size):
                batch = triples[start : start + self.batch_size]
                users, pos, neg = zip(*batch)
                users = torch.tensor(users, dtype=torch.long, device=self.device)
                pos = torch.tensor(pos, dtype=torch.long, device=self.device)
                neg = torch.tensor(neg, dtype=torch.long, device=self.device)
                total += -torch.nn.functional.logsigmoid(self(users, pos) - self(users, neg)).mean().item()
                batches += 1
        return total / max(batches, 1)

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
                    "learning_rate": self.learning_rate,
                    "n_epochs": self.n_epochs,
                    "reg_lambda": self.reg_lambda,
                    "batch_size": self.batch_size,
                    "n_negatives": self.n_negatives,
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
            for k in ("n_factors", "learning_rate", "n_epochs", "reg_lambda", "batch_size", "n_negatives", "patience")
            if k in state
        }
        model = cls(**config, verbose=False)
        model.user_to_idx = state["user_to_idx"]
        model.anime_to_idx = state["anime_to_idx"]
        model._init_model(len(model.user_to_idx), len(model.anime_to_idx))
        model.load_state_dict(state.get("state_dict") or state.get("model_state_dict"))
        model.eval()
        return model
