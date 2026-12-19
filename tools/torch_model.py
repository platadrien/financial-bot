"""
Version PyTorch du transformer de train_basket.py (équivalent couche par couche du modèle Keras).

Points d'équivalence avec Keras :
  - MultiHeadAttention(num_heads=4, key_dim=16) : les projections Q/K/V font 4*16 = 64 dims
    (et non d_model), puis une projection de sortie 64 -> d_model. nn.MultiheadAttention de
    PyTorch découpe d_model à la place, donc on réimplémente l'attention ici.
  - Post-LayerNorm (norm après l'addition résiduelle), epsilon 1e-6, comme Keras.
  - PositionalEncoding sinusoïdal identique à tools/positionnal_encoding.py.
"""

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

D_MODEL = 32


class PositionalEncoding(nn.Module):
    def __init__(self, max_len=512, d_model=D_MODEL):
        super().__init__()
        pe = np.zeros((max_len, d_model), dtype=np.float32)
        positions = np.arange(max_len)[:, None]
        dims = np.arange(d_model)[None, :]
        angles = positions / np.power(10000.0, (2 * (dims // 2)) / d_model)
        pe[:, 0::2] = np.sin(angles[:, 0::2])
        pe[:, 1::2] = np.cos(angles[:, 1::2])
        self.register_buffer("pe", torch.from_numpy(pe)[None], persistent=False)

    def forward(self, x):
        return x + self.pe[:, : x.shape[1]]


class KerasStyleMHA(nn.Module):
    """Attention multi-têtes avec key_dim par tête, comme keras.layers.MultiHeadAttention."""

    def __init__(self, d_model, num_heads, key_dim, dropout=0.0):
        super().__init__()
        self.h, self.k = num_heads, key_dim
        self.q = nn.Linear(d_model, num_heads * key_dim)
        self.kk = nn.Linear(d_model, num_heads * key_dim)
        self.v = nn.Linear(d_model, num_heads * key_dim)
        self.out = nn.Linear(num_heads * key_dim, d_model)
        self.dropout = (
            dropout  # Keras : dropout=0.0 par défaut sur la couche d'attention
        )

    def forward(self, x):
        b, t, _ = x.shape
        split = lambda z: z.view(b, t, self.h, self.k).transpose(1, 2)  # noqa: E731
        q, k, v = split(self.q(x)), split(self.kk(x)), split(self.v(x))
        a = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout if self.training else 0.0
        )
        return self.out(a.transpose(1, 2).reshape(b, t, self.h * self.k))


class EncoderBlock(nn.Module):
    def __init__(self, d_model, head_size, num_heads, ff_dim, dropout):
        super().__init__()
        self.attn = KerasStyleMHA(d_model, num_heads, head_size)
        self.drop1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model, eps=1e-6)
        self.ff1 = nn.Linear(d_model, ff_dim)
        self.ff2 = nn.Linear(ff_dim, d_model)
        self.drop2 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model, eps=1e-6)

    def forward(self, x):
        x = self.norm1(x + self.drop1(self.attn(x)))
        ff = self.drop2(self.ff2(F.relu(self.ff1(x))))
        return self.norm2(x + ff)


class IntradayTransformer(nn.Module):
    def __init__(self, window, n_features, d_model=D_MODEL):
        super().__init__()
        self.cfg = {"window": window, "n_features": n_features, "d_model": d_model}
        self.inp = nn.Linear(n_features, d_model)
        self.pos = PositionalEncoding(max_len=512, d_model=d_model)
        self.enc1 = EncoderBlock(d_model, 16, 4, 64, 0.2)
        self.enc2 = EncoderBlock(d_model, 16, 4, 64, 0.2)
        self.fc = nn.Linear(2 * d_model, 32)
        self.drop = nn.Dropout(0.2)
        self.head = nn.Linear(32, 1)

    def forward(self, x):
        x = self.enc2(self.enc1(self.pos(self.inp(x))))
        x = torch.cat([x.mean(dim=1), x[:, -1]], dim=-1)  # moyenne + dernière barre
        return self.head(self.drop(F.relu(self.fc(x)))).squeeze(-1)


@torch.no_grad()
def predict_batches(model, X, device, batch_size=1024):
    """X : ndarray float32 (N, WINDOW, N_FEATURES) -> ndarray (N,)."""
    model.eval()
    out = []
    for i in range(0, len(X), batch_size):
        xb = torch.from_numpy(np.ascontiguousarray(X[i : i + batch_size])).to(device)
        out.append(model(xb).float().cpu().numpy())
    return np.concatenate(out) if out else np.empty(0, dtype=np.float32)


def fit_model(Xtr, ytr, Xva, yva, window, n_features, device, seed, epochs, log=print):
    """Même protocole que Keras : Adam 3e-4, Huber(1.0), batch 128, EarlyStopping(6,
    restore_best) et ReduceLROnPlateau(0.5, patience 3) sur la val_loss."""
    torch.manual_seed(seed)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    model = IntradayTransformer(window, n_features).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=3e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=0.5, patience=3, threshold=1e-4, threshold_mode="abs"
    )
    loss_fn = nn.HuberLoss(delta=1.0)

    # Les données tiennent largement en mémoire GPU : pas de DataLoader.
    Xt = torch.from_numpy(np.ascontiguousarray(Xtr)).to(device)
    yt = torch.from_numpy(np.ascontiguousarray(ytr)).to(device)
    Xv = torch.from_numpy(np.ascontiguousarray(Xva)).to(device)
    yv = torch.from_numpy(np.ascontiguousarray(yva)).to(device)

    best, best_state, wait, val_hist = math.inf, None, 0, []
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt), generator=gen).to(device)
        for i in range(0, len(Xt), 128):
            b = perm[i : i + 128]
            opt.zero_grad(set_to_none=True)
            loss_fn(model(Xt[b]), yt[b]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            tot = sum(
                loss_fn(model(Xv[i : i + 1024]), yv[i : i + 1024]).item()
                * len(Xv[i : i + 1024])
                for i in range(0, len(Xv), 1024)
            )
        val = tot / len(Xv)
        val_hist.append(val)
        sched.step(val)
        if val < best:
            best, wait = val, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= 6:
                break
    model.load_state_dict(best_state)
    log(f"    transformer : {len(val_hist)} epochs, meilleure val_loss {best:.4f}")
    return model.eval(), val_hist
