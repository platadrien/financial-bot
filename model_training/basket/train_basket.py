"""
Entraînement commun sur un panier d'actions, évalué en walk-forward.

MODE=eval  : walk-forward uniquement (le plus important : « y a-t-il un edge ? »)
MODE=final : entraîne et sauvegarde le modèle de production (FINAL_HORIZON)
MODE=all   : les deux (défaut)

Ce que fait l'évaluation, et pourquoi :
  - split par DATE (jamais par titre) + purge de 2 jours : deux actions réagissent
    aux mêmes nouvelles le même jour, séparer par titre ferait fuir de l'information
  - HOLDOUT : titres jamais vus à l'entraînement, pour tester la généralisation
  - baseline ridge à côté du transformer : si un modèle linéaire ne trouve rien,
    le transformer n'a probablement rien à trouver non plus
  - trades simulés avec détention de H barres, sortie à heure fixe, coûts réels
    (commission avec minimum par ordre + slippage), jamais de position la nuit
  - significativité par IC poolé (rangs globaux) avec erreur-type par grappes de jours :
    robuste à la corrélation entre titres et entre barres voisines, sans biais de petit échantillon
"""

import json
import os
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from dotenv import load_dotenv
from numpy.lib.stride_tricks import sliding_window_view
from tensorflow.keras import callbacks, layers

load_dotenv()
ROOT_PATH = os.getenv("ROOT_PATH") or str(Path(__file__).resolve().parents[2])
sys.path.insert(0, ROOT_PATH)

from tools.costs import round_trip_cost_bps  # noqa: E402
from tools.features import (  # noqa: E402
    CLIP,
    FEATURE_NAMES,
    N_FEATURES,
    N_RAW,
    RAW_COLS,
    WINDOW,
    apply_scaler,
    compute_features,
)
from tools.positionnal_encoding import PositionalEncoding  # noqa: E402
from tools.universe import DEFAULT_HOLDOUT, DEFAULT_SYMBOLS  # noqa: E402


# ===================== Configuration (variables d'environnement) =====================
def env_list(name, default):
    return [x.strip().upper() for x in os.getenv(name, default).split(",") if x.strip()]


SYMBOLS = env_list("SYMBOLS", ",".join(DEFAULT_SYMBOLS))
HOLDOUT = env_list("HOLDOUT", ",".join(DEFAULT_HOLDOUT))
TARGET_SYMBOL = os.getenv(
    "TARGET_SYMBOL", "NVDA"
).upper()  # celui que tu trades en priorité
HORIZONS = [
    int(x) for x in os.getenv("HORIZONS", "6").split(",") if x.strip()
]  # en barres de 10 min
FINAL_HORIZON = int(os.getenv("FINAL_HORIZON", "6"))
MODE = os.getenv("MODE", "all")
MODEL_DIR = os.getenv("MODEL_DIR", "basket")

N_FOLDS = int(os.getenv("N_FOLDS", "3"))
EPOCHS = int(os.getenv("EPOCHS", "25"))
TRAIN_STRIDE = int(
    os.getenv("TRAIN_STRIDE", "3")
)  # 1 barre sur 3 : les fenêtres se chevauchent à 97 %
TOP_FRAC = float(
    os.getenv("TOP_FRAC", "0.2")
)  # on n'achète que le top 20 % des prédictions (seuil fixé sur val)

ORDER_QTY = int(os.getenv("ORDER_QTY", "100"))
PLAN = os.getenv("COMMISSION_PLAN", "tiered")
SLIPPAGE_BPS = float(os.getenv("SLIPPAGE_BPS", "2.0"))  # par côté, hors commissions

SEED = 42
VAL_FRAC = 0.12
PURGE_DAYS = 2
BAR_MIN = 10
LAST_EXIT_START = (
    15 * 60 + 40
)  # la barre de sortie démarre au plus tard à 15:40 (sortie à 15:50)
ALL_H = sorted(set(HORIZONS) | {FINAL_HORIZON})
HMAX = max(ALL_H)

tf.keras.utils.set_random_seed(SEED)


# ===================== 1. Données =====================
def load_symbol(sym):
    path = os.path.join(
        ROOT_PATH, "data", "csv", sym.lower(), f"{sym}_10min_2years.csv"
    )
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"], utc=True)
    df = df.sort_values("date").drop_duplicates(subset="date").reset_index(drop=True)
    ok = (
        (df[["open", "high", "low", "close", "average"]] > 0).all(axis=1)
        & (df["volume"] > 0)
        & (df["barCount"] > 0)
    )
    return df[ok].reset_index(drop=True)


def build_samples(df):
    """Fenêtres, features et cibles d'UN symbole (on ne mélange jamais deux symboles dans une fenêtre)."""
    raw = df[RAW_COLS].to_numpy(dtype=np.float64)
    n = len(raw) - N_RAW - HMAX
    if n < 200:
        return None
    local = df["date"].dt.tz_convert("America/New_York")
    minute = (local.dt.hour * 60 + local.dt.minute).to_numpy()
    ymd = (local.dt.year * 10000 + local.dt.month * 100 + local.dt.day).to_numpy()
    ts = df["date"].dt.tz_convert("UTC").dt.tz_localize(None).to_numpy()

    windows = sliding_window_view(raw, N_RAW, axis=0)[:n].transpose(0, 2, 1)
    e = np.arange(n) + WINDOW  # dernière barre de chaque fenêtre
    close = raw[:, 3]
    out = {
        "X": compute_features(windows).astype(np.float32),
        "ymd": ymd[e],
        "price": close[e],
        "s_local": np.arange(n),
        "last_raw": raw[-N_RAW:],
    }
    for H in ALL_H:
        out[f"y{H}"] = close[e + H] / close[e] - 1
        # cible valide : barre de sortie exactement H barres plus tard (pas de trou, pas de nuit)
        # ET sortie avant 15:50 (le bot est à plat chaque soir)
        out[f"v{H}"] = ((ts[e + H] - ts[e]) == np.timedelta64(H * BAR_MIN, "m")) & (
            minute[e + H] <= LAST_EXIT_START
        )
    return out


def load_all():
    parts, names, missing = [], [], []
    for sym in SYMBOLS:
        df = load_symbol(sym)
        if df is None:
            missing.append(sym)
            continue
        s = build_samples(df)
        if s is None:
            print(f"  {sym}: trop peu de données, ignoré")
            continue
        parts.append(s)
        names.append(sym)
        print(f"  {sym}: {len(df)} barres, {len(s['X'])} échantillons")
    if missing:
        print(f"Fichiers CSV absents (collecte à faire) : {missing}")
    if not parts:
        raise SystemExit("Aucune donnée. Lance d'abord collect_basket.py.")

    D = {"names": names, "n_sym": len(names)}
    D["sym"] = np.concatenate(
        [np.full(len(p["X"]), i, dtype=np.int32) for i, p in enumerate(parts)]
    )
    for key in ("X", "ymd", "price", "s_local"):
        D[key] = np.concatenate([p[key] for p in parts])
    for H in ALL_H:
        D[f"y{H}"] = np.concatenate([p[f"y{H}"] for p in parts])
        D[f"v{H}"] = np.concatenate([p[f"v{H}"] for p in parts])
    days = np.unique(D["ymd"])
    D["day"] = np.searchsorted(days, D["ymd"])
    D["n_days"] = len(days)
    D["last_raw"] = {names[i]: p["last_raw"] for i, p in enumerate(parts)}
    hold_ids = [i for i, s in enumerate(names) if s in HOLDOUT]
    if len(hold_ids) >= len(names):
        hold_ids = []  # il faut au moins un titre pour entraîner
    D["is_hold"] = np.isin(D["sym"], hold_ids)
    D["hold_names"] = [names[i] for i in hold_ids]
    return D


# ===================== 2. Split par date avec purge =====================
def split(H, k, include_holdout):
    """k=None : split final (train/val). Sinon pli k du walk-forward (train/val/test)."""
    day, valid = D["day"], D[f"v{H}"]
    nd = D["n_days"]
    if k is None:
        end, test_start, test_end = nd, None, None
    else:
        t0 = int(0.5 * nd)
        block = (nd - t0) // N_FOLDS
        test_start = t0 + k * block
        test_end = nd if k == N_FOLDS - 1 else test_start + block
        end = test_start - PURGE_DAYS
    val_len = max(int(VAL_FRAC * end), 5)
    val_start = end - val_len
    train_end = val_start - PURGE_DAYS

    base = valid if include_holdout else valid & ~D["is_hold"]
    tr = np.where(base & (day < train_end))[0][::TRAIN_STRIDE]
    va = np.where(base & (day >= val_start) & (day < end))[0]
    te = None
    if k is not None:
        te = np.where(valid & (day >= test_start) & (day < test_end))[
            0
        ]  # holdout inclus
    return tr, va, te, train_end


def symbol_sigma(H, train_end):
    """Écart-type du rendement de chaque symbole, estimé sur le PASSÉ uniquement."""
    y, valid, day, sym = D[f"y{H}"], D[f"v{H}"], D["day"], D["sym"]
    past = valid & (day < train_end)
    sig = np.full(D["n_sym"], np.nan)
    for sid in range(D["n_sym"]):
        m = past & (sym == sid)
        if m.sum() > 100:
            sig[sid] = y[m].std()
    return np.where(np.isnan(sig), np.nanmedian(sig), sig)


# ===================== 3. Modèles =====================
D_MODEL = 32


def transformer_encoder(inputs, head_size, num_heads, ff_dim, dropout):
    attn = layers.MultiHeadAttention(num_heads=num_heads, key_dim=head_size)(
        inputs, inputs
    )
    attn = layers.Dropout(dropout)(attn)
    x = layers.LayerNormalization(epsilon=1e-6)(inputs + attn)
    ff = layers.Dense(ff_dim, activation="relu")(x)
    ff = layers.Dense(inputs.shape[-1])(ff)
    ff = layers.Dropout(dropout)(ff)
    return layers.LayerNormalization(epsilon=1e-6)(x + ff)


def build_model():
    inputs = tf.keras.Input(shape=(WINDOW, N_FEATURES))
    x = layers.Dense(D_MODEL)(inputs)
    x = PositionalEncoding(max_len=512, d_model=D_MODEL)(x)
    x = transformer_encoder(x, head_size=16, num_heads=4, ff_dim=64, dropout=0.2)
    x = transformer_encoder(x, head_size=16, num_heads=4, ff_dim=64, dropout=0.2)
    pooled = layers.GlobalAveragePooling1D()(x)
    last = layers.Flatten()(
        layers.Cropping1D(cropping=(WINDOW - 1, 0))(x)
    )  # barre la plus récente
    x = layers.Concatenate()([pooled, last])
    x = layers.Dense(32, activation="relu")(x)
    x = layers.Dropout(0.2)(x)
    return tf.keras.Model(inputs, layers.Dense(1)(x))


def fit_transformer(Xtr, ytr, Xva, yva):
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(SEED)
    model = build_model()
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=3e-4),
        loss=tf.keras.losses.Huber(delta=1.0),
    )
    hist = model.fit(
        Xtr,
        ytr,
        validation_data=(Xva, yva),
        epochs=EPOCHS,
        batch_size=128,
        callbacks=[
            callbacks.EarlyStopping(
                monitor="val_loss", patience=6, restore_best_weights=True
            ),
            callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3),
        ],
        verbose=0,
    )
    print(
        f"    transformer : {len(hist.history['loss'])} epochs, meilleure val_loss {min(hist.history['val_loss']):.4f}"
    )
    return model, hist


def fit_ridge(Xtr, ytr, Xva, yva):
    """Régression linéaire régularisée sur la fenêtre aplatie : la baseline à battre."""
    A = Xtr.reshape(len(Xtr), -1).astype(np.float64)
    Av = Xva.reshape(len(Xva), -1).astype(np.float64)
    ymean = ytr.mean()
    G, b = A.T @ A, A.T @ (ytr - ymean)
    best = None
    for alpha in (1e1, 1e2, 1e3, 1e4, 1e5):
        w = np.linalg.solve(G + alpha * np.eye(G.shape[0]), b)
        mse = np.mean((Av @ w + ymean - yva) ** 2)
        if best is None or mse < best[0]:
            best = (mse, w, alpha)
    w = best[1]
    print(f"    ridge : alpha={best[2]:g}")
    return lambda X: X.reshape(len(X), -1).astype(np.float64) @ w + ymean


# ===================== 4. Simulation de trades et métriques =====================
def simulate(idx, pred, H, thr):
    """
    Long-only, une position par symbole à la fois, détention de H barres puis sortie.
    Même logique que le bot : jamais de position qui se chevauche.
    """
    gross, cost, usd, sids = [], [], [], []
    next_free = {}
    y = D[f"y{H}"]
    for j in np.where(pred > thr)[0]:
        i = idx[j]
        sid, s = int(D["sym"][i]), int(D["s_local"][i])
        if s < next_free.get(sid, -1):
            continue
        next_free[sid] = s + H
        price, r = float(D["price"][i]), float(y[i])
        c_bps = round_trip_cost_bps(ORDER_QTY, price, PLAN, SLIPPAGE_BPS)
        gross.append(r * 1e4)
        cost.append(c_bps)
        usd.append((r * 1e4 - c_bps) / 1e4 * ORDER_QTY * price)
        sids.append(sid)
    return np.array(gross), np.array(cost), np.array(usd)


def rank_products(pred, ret):
    """
    Produits des rangs centrés-réduits (rangs GLOBAUX sur tout l'échantillon).
    Leur moyenne = corrélation de Spearman poolée.

    Pourquoi pas un IC calculé jour par jour : sur ~30 points par jour, des séries lissées
    qui se chevauchent subissent un biais négatif (retrait de la moyenne sur petit échantillon).
    Mesuré sur du bruit pur : IC journalier moyen = -0,25 (t = -14) au lieu de 0.
    """
    rp = pd.Series(pred).rank().to_numpy()
    rr = pd.Series(ret).rank().to_numpy()
    return ((rp - rp.mean()) / rp.std()) * ((rr - rr.mean()) / rr.std())


def cluster_ic(prods, days):
    """IC moyen et t-stat avec erreur-type par grappes de jours (robuste à la corrélation entre titres et barres)."""
    n = len(prods)
    ic = float(prods.mean())
    g = pd.Series(prods).groupby(days).agg(["sum", "count"])
    se = np.sqrt(((g["sum"] - g["count"] * ic) ** 2).sum()) / n
    return ic, (ic / se if se > 0 else float("nan")), int(len(g))


def subset_stats(H, folds, sym_mask):
    prods, pdays, gross, cost, usd, fold_net, rets = [], [], [], [], [], [], []
    for f in folds:
        sel = sym_mask[D["sym"][f["te"]]]
        if not sel.any():
            continue
        idx, p = f["te"][sel], f["pred"][sel]
        r = D[f"y{H}"][idx]
        rets.append(r)
        prods.append(rank_products(p, r))
        pdays.append(D["day"][idx])
        g, c, u = simulate(idx, p, H, f["thr"])
        gross.append(g)
        cost.append(c)
        usd.append(u)
        fold_net.append(float(u.sum()))
    if not prods:
        return None
    gross, cost, usd = np.concatenate(gross), np.concatenate(cost), np.concatenate(usd)
    n_tr = len(gross)
    ic, t, n_days = cluster_ic(np.concatenate(prods), np.concatenate(pdays))
    return {
        "ic": ic,
        "t_stat": float(t),
        "n_days": n_days,
        "trades": int(n_tr),
        "gross_bps": float(gross.mean()) if n_tr else 0.0,
        "cost_bps": float(cost.mean()) if n_tr else 0.0,
        "net_bps": float((gross - cost).mean()) if n_tr else 0.0,
        "net_usd": float(usd.sum()),
        "folds_positive": int(sum(x > 0 for x in fold_net)),
        "n_folds": len(fold_net),
        "uncond_bps": float(np.concatenate(rets).mean() * 1e4),
        "net_curve": (gross - cost).tolist(),
    }


def has_edge(s_all, s_hold):
    """Critère strict. Un seul des trois qui échoue = pas d'edge démontré."""
    if not s_all or not np.isfinite(s_all["t_stat"]):
        return False
    ok = (
        s_all["t_stat"] > 2
        and s_all["net_bps"] > 0
        and s_all["folds_positive"] >= int(np.ceil(0.75 * s_all["n_folds"]))
    )
    if s_hold:
        ok = ok and s_hold["net_bps"] > 0
    return bool(ok)


def fmt(s):
    if s is None:
        return "—"
    return (
        f"IC {s['ic']:+.3f} (t={s['t_stat']:+.1f}, {s['n_days']} jours) | {s['trades']:>5} trades | "
        f"brut {s['gross_bps']:+6.1f} coût {s['cost_bps']:5.1f} net {s['net_bps']:+6.1f} bps | "
        f"net {s['net_usd']:+9.0f}$ | plis>0 {s['folds_positive']}/{s['n_folds']}"
    )


# ===================== 5. Walk-forward =====================
def scale_fit(tr):
    flat = D["X"][tr].reshape(-1, N_FEATURES)
    mean = flat.mean(axis=0).astype(np.float32)
    std = flat.std(axis=0)
    return mean, np.where(std > 1e-12, std, 1.0).astype(np.float32)


def walk_forward():
    results, curves = {}, {}
    all_mask = ~np.isin(
        np.arange(D["n_sym"]), [D["names"].index(s) for s in D["hold_names"]]
    )
    hold_mask = ~all_mask
    tgt_mask = np.zeros(D["n_sym"], dtype=bool)
    if TARGET_SYMBOL in D["names"]:
        tgt_mask[D["names"].index(TARGET_SYMBOL)] = True

    for H in HORIZONS:
        print(f"\n######## Horizon {H} barres ({H * BAR_MIN} min) ########")
        folds = {"ridge": [], "transformer": []}
        for k in range(N_FOLDS):
            t_start = time.time()
            tr, va, te, train_end = split(H, k, include_holdout=False)
            if min(len(tr), len(va), len(te)) < 500:
                print(f"  pli {k + 1}: trop peu d'échantillons, ignoré")
                continue
            print(
                f"  pli {k + 1}/{N_FOLDS} — train {len(tr)}, val {len(va)}, test {len(te)}"
            )
            mean, scale = scale_fit(tr)
            sig = symbol_sigma(H, train_end)
            y = D[f"y{H}"]
            ztr = (y[tr] / sig[D["sym"][tr]]).astype(np.float32)
            zva = (y[va] / sig[D["sym"][va]]).astype(np.float32)
            Xtr = apply_scaler(D["X"][tr], mean, scale)
            Xva = apply_scaler(D["X"][va], mean, scale)
            Xte = apply_scaler(D["X"][te], mean, scale)

            model, _ = fit_transformer(Xtr, ztr, Xva, zva)
            predictors = {
                "ridge": fit_ridge(Xtr, ztr, Xva, zva),
                "transformer": lambda X, m=model: m.predict(
                    X, batch_size=1024, verbose=0
                ).flatten(),
            }
            for name, fn in predictors.items():
                pva = fn(Xva) * sig[D["sym"][va]]  # rendement prédit (fraction)
                thr = max(float(np.quantile(pva, 1 - TOP_FRAC)), 0.0)
                pte = fn(Xte) * sig[D["sym"][te]]
                folds[name].append({"te": te, "pred": pte, "thr": thr})
            print(f"    pli terminé en {time.time() - t_start:.0f}s")

        results[H], curves[H] = {}, {}
        print(
            f"\n--- Résultats horizon {H} ({ORDER_QTY} actions, plan {PLAN}, slippage {SLIPPAGE_BPS} bps/côté) ---"
        )
        for name in ("ridge", "transformer"):
            if not folds[name]:
                continue
            s_all = subset_stats(H, folds[name], all_mask)
            s_hold = (
                subset_stats(H, folds[name], hold_mask) if hold_mask.any() else None
            )
            s_tgt = subset_stats(H, folds[name], tgt_mask) if tgt_mask.any() else None
            edge = has_edge(s_all, s_hold)
            results[H][name] = {
                "all": s_all,
                "holdout": s_hold,
                "target": s_tgt,
                "edge": edge,
            }
            curves[H][name] = s_all["net_curve"] if s_all else []
            print(f"{name:>12} | titres d'entraînement : {fmt(s_all)}")
            if s_hold:
                print(
                    f"{'':>12} | titres jamais vus ({','.join(D['hold_names'])}) : {fmt(s_hold)}"
                )
            if s_tgt:
                print(f"{'':>12} | {TARGET_SYMBOL} seul : {fmt(s_tgt)}")
            print(
                f"{'':>12} | prix moyen d'un trade au hasard : {s_all['uncond_bps']:+.1f} bps  -> EDGE DÉMONTRÉ : {'OUI' if edge else 'NON'}"
            )
    return results, curves


def plot_curves(curves):
    fig, axes = plt.subplots(
        1, max(len(curves), 1), figsize=(6 * max(len(curves), 1), 4), squeeze=False
    )
    for ax, (H, c) in zip(axes[0], curves.items()):
        for name, net in c.items():
            ax.plot(np.cumsum(net), label=name)
        ax.set_title(f"Horizon {H} barres — net cumulé (bps, somme des trades)")
        ax.set_xlabel("trade #")
        ax.legend()
    plt.tight_layout()
    plt.savefig("walk_forward.png", dpi=130)


# ===================== 6. Modèle final =====================
def train_final(H, wf):
    print(
        f"\n######## Entraînement final, horizon {H} barres ({len(D['names'])} symboles) ########"
    )
    tr, va, _, train_end = split(H, None, include_holdout=True)  # tout l'univers
    mean, scale = scale_fit(tr)
    sig = symbol_sigma(H, train_end)
    y = D[f"y{H}"]
    ztr = (y[tr] / sig[D["sym"][tr]]).astype(np.float32)
    zva = (y[va] / sig[D["sym"][va]]).astype(np.float32)
    Xtr = apply_scaler(D["X"][tr], mean, scale)
    Xva = apply_scaler(D["X"][va], mean, scale)
    model, _ = fit_transformer(Xtr, ztr, Xva, zva)

    pva = model.predict(Xva, batch_size=1024, verbose=0).flatten() * sig[D["sym"][va]]
    thr_bps = max(float(np.quantile(pva, 1 - TOP_FRAC)), 0.0) * 1e4

    out_dir = os.path.join(ROOT_PATH, "models", MODEL_DIR)
    os.makedirs(out_dir, exist_ok=True)
    model.save(os.path.join(out_dir, "intraday_transformer.keras"))

    edge, wf_summary = None, None
    if wf and H in wf and "transformer" in wf[H]:
        r = wf[H]["transformer"]
        edge = r["edge"]
        wf_summary = {
            k: (
                {kk: vv for kk, vv in r[k].items() if kk != "net_curve"}
                if r[k]
                else None
            )
            for k in ("all", "holdout", "target")
        }
    meta = {
        "version": "basket-v1",
        "horizon_bars": H,
        "window": WINDOW,
        "n_raw_bars": N_RAW,
        "raw_cols": RAW_COLS,
        "feature_names": FEATURE_NAMES,
        "clip": CLIP,
        "scaler_mean": mean.astype(float).tolist(),
        "scaler_scale": scale.astype(float).tolist(),
        "target_std_by_symbol": {s: float(sig[i]) for i, s in enumerate(D["names"])},
        "threshold_bps": thr_bps,
        "top_frac": TOP_FRAC,
        "cost_model": {
            "order_qty": ORDER_QTY,
            "plan": PLAN,
            "slippage_bps_per_side": SLIPPAGE_BPS,
        },
        "edge_demonstrated": edge,  # None = walk-forward non lancé dans cette exécution
        "walk_forward": wf_summary,
        "symbols": D["names"],
    }
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    sym = TARGET_SYMBOL if TARGET_SYMBOL in D["last_raw"] else D["names"][0]
    last = compute_features(D["last_raw"][sym][None])
    z = float(
        model.predict(apply_scaler(last, mean, scale).astype(np.float32), verbose=0)[
            0, 0
        ]
    )
    print(
        f"\nDernières barres {sym} -> rendement prévu sur {H} barres : {z * sig[D['names'].index(sym)] * 1e4:+.2f} bps"
    )
    print(
        f"Seuil de signal : {thr_bps:.2f} bps (top {TOP_FRAC:.0%} des prédictions de validation)"
    )
    print(f"Modèle et meta.json sauvegardés dans models/{MODEL_DIR}/")
    if edge is not True:
        print(
            "ATTENTION : aucun edge démontré en walk-forward"
            if edge is False
            else "Walk-forward non exécuté : edge non évalué"
        )


# ===================== main =====================
if __name__ == "__main__":
    print(f"Chargement de {len(SYMBOLS)} symboles...")
    D = load_all()
    print(
        f"\n{len(D['X'])} échantillons, {D['n_days']} jours, {D['n_sym']} symboles"
        f"{' — titres de contrôle : ' + ', '.join(D['hold_names']) if D['hold_names'] else ''}"
    )

    wf = None
    if MODE in ("eval", "all"):
        wf, curves = walk_forward()
        plot_curves(curves)
        with open("walk_forward.json", "w") as f:
            json.dump(
                {
                    str(H): {
                        m: {
                            k: (
                                {kk: vv for kk, vv in v.items() if kk != "net_curve"}
                                if isinstance(v, dict)
                                else v
                            )
                            for k, v in r.items()
                        }
                        for m, r in res.items()
                    }
                    for H, res in wf.items()
                },
                f,
                indent=2,
            )
    if MODE in ("final", "all"):
        train_final(FINAL_HORIZON, wf)
