"""
Entraînement commun sur un panier d'actions, évalué en walk-forward (v2).

MODE=eval  : walk-forward uniquement (« y a-t-il un edge ? »)
MODE=final : entraîne et sauvegarde le modèle de production (FINAL_HORIZON)
MODE=all   : les deux (défaut)

Changements par rapport à la v1 :
  1. Exécution réaliste : signal calculé à la clôture de la barre e, entrée à l'OUVERTURE
     de la barre e+1, sortie à l'ouverture de la barre e+1+H (et avant 15:50).
  2. Alpha = rendement du trade moins le rendement moyen non conditionnel du titre
     (sur la période de test) : on ne récompense plus la dérive haussière du marché.
  3. IC calculé sur les z-scores (direction pure), sans que la volatilité des titres domine.
  4. IC clusterisé par jour (comme avant) + bootstrap par jour sur l'alpha net par trade.
  5. Test de stress : coûts avec slippage doublé.
  6. Vraie courbe de capital par jour (chronologique) et Sharpe net annualisé journalier.
  7. Seuil de significativité corrigé pour les comparaisons multiples (Bonferroni).
  8. Critère d'edge durci : t-stat, alpha net > 0 (IC bootstrap), stress positif, plis, holdout.
"""

import json
import os
import sys
import time
from pathlib import Path
from statistics import NormalDist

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


# ===================== Configuration =====================
def env_list(name, default):
    return [x.strip().upper() for x in os.getenv(name, default).split(",") if x.strip()]


SYMBOLS = env_list("SYMBOLS", ",".join(DEFAULT_SYMBOLS))
HOLDOUT = env_list("HOLDOUT", ",".join(DEFAULT_HOLDOUT))
TARGET_SYMBOL = os.getenv("TARGET_SYMBOL", "NVDA").upper()
HORIZONS = [int(x) for x in os.getenv("HORIZONS", "6").split(",") if x.strip()]
FINAL_HORIZON = int(os.getenv("FINAL_HORIZON", "6"))
MODE = os.getenv("MODE", "all")
MODEL_DIR = os.getenv("MODEL_DIR", "basket")

N_FOLDS = int(os.getenv("N_FOLDS", "3"))
EPOCHS = int(os.getenv("EPOCHS", "25"))
TRAIN_STRIDE = int(os.getenv("TRAIN_STRIDE", "3"))
TOP_FRAC = float(os.getenv("TOP_FRAC", "0.2"))

ORDER_QTY = int(os.getenv("ORDER_QTY", "100"))
PLAN = os.getenv("COMMISSION_PLAN", "tiered")
SLIPPAGE_BPS = float(os.getenv("SLIPPAGE_BPS", "2.0"))  # par côté, hors commissions
STRESS_MULT = float(
    os.getenv("STRESS_MULT", "2.0")
)  # multiplicateur du slippage (test de stress)
N_BOOT = int(os.getenv("N_BOOT", "2000"))

SEED = 42
VAL_FRAC = 0.12
PURGE_DAYS = 2
BAR_MIN = 10
LAST_EXIT_MIN = (
    15 * 60 + 50
)  # la sortie (ouverture de la barre e+1+H) a lieu au plus tard à 15:50
ALL_H = sorted(set(HORIZONS) | {FINAL_HORIZON})
HMAX = max(ALL_H)
N_TESTS = max(
    len(HORIZONS) * 2, 1
)  # horizons x modèles : sert à la correction de Bonferroni
T_CRIT = max(2.0, NormalDist().inv_cdf(1 - 0.025 / N_TESTS))
DROP_KEYS = {"net_curve", "daily"}  # non sérialisés dans le JSON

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
    """
    Fenêtres, features et cibles d'UN symbole.
    Le signal est connu à la clôture de la barre e. On entre à open[e+1], on sort à open[e+1+H].
    """
    raw = df[RAW_COLS].to_numpy(dtype=np.float64)
    n = len(raw) - N_RAW - HMAX - 1
    if n < 200:
        return None
    local = df["date"].dt.tz_convert("America/New_York")
    minute = (local.dt.hour * 60 + local.dt.minute).to_numpy()
    ymd = (local.dt.year * 10000 + local.dt.month * 100 + local.dt.day).to_numpy()
    ts = df["date"].dt.tz_convert("UTC").dt.tz_localize(None).to_numpy()
    opn = df["open"].to_numpy(dtype=np.float64)

    windows = sliding_window_view(raw, N_RAW, axis=0)[:n].transpose(0, 2, 1)
    e = np.arange(n) + WINDOW  # dernière barre de chaque fenêtre
    entry_px = opn[e + 1]
    bar = np.timedelta64(BAR_MIN, "m")
    contiguous_entry = (
        ts[e + 1] - ts[e]
    ) == bar  # la barre d'entrée suit immédiatement le signal

    out = {
        "X": compute_features(windows).astype(np.float32),
        "ymd": ymd[e],
        "price": entry_px,
        "s_local": np.arange(n),
        "last_raw": raw[-N_RAW:],
    }
    for H in ALL_H:
        out[f"y{H}"] = opn[e + 1 + H] / entry_px - 1
        # valide : pas de trou entre entrée et sortie, pas de nuit, sortie avant 15:50
        out[f"v{H}"] = (
            contiguous_entry
            & ((ts[e + 1 + H] - ts[e + 1]) == np.timedelta64(H * BAR_MIN, "m"))
            & (minute[e + 1 + H] <= LAST_EXIT_MIN)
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
        hold_ids = []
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
    last = layers.Flatten()(layers.Cropping1D(cropping=(WINDOW - 1, 0))(x))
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
        f"    transformer : {len(hist.history['loss'])} epochs, "
        f"meilleure val_loss {min(hist.history['val_loss']):.4f}"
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
def simulate(idx, pred, H, thr, sym_mean):
    """
    Long-only, une position par symbole à la fois, détention de H barres puis sortie.
    Retourne, par trade : brut, coût, coût sous stress, alpha brut (brut - dérive du titre),
    P&L en dollars, jour.
    """
    gross, cost, cost_x, alpha, usd, days = [], [], [], [], [], []
    next_free = {}
    y = D[f"y{H}"]
    for j in np.where(pred > thr)[0]:
        i = idx[j]
        sid, s = int(D["sym"][i]), int(D["s_local"][i])
        if s < next_free.get(sid, -1):
            continue
        next_free[sid] = s + H + 1  # la sortie tombe à l'ouverture de la barre s+1+H
        price, r = float(D["price"][i]), float(y[i])
        c = round_trip_cost_bps(ORDER_QTY, price, PLAN, SLIPPAGE_BPS)
        cx = round_trip_cost_bps(ORDER_QTY, price, PLAN, SLIPPAGE_BPS * STRESS_MULT)
        gross.append(r * 1e4)
        cost.append(c)
        cost_x.append(cx)
        alpha.append((r - sym_mean[sid]) * 1e4)
        usd.append((r * 1e4 - c) / 1e4 * ORDER_QTY * price)
        days.append(int(D["day"][i]))
    return tuple(np.array(a) for a in (gross, cost, cost_x, alpha, usd, days))


def rank_products(pred, ret):
    """
    Produits des rangs centrés-réduits (rangs GLOBAUX). Leur moyenne = Spearman poolé.
    (Un IC jour par jour est biaisé négativement sur de petits échantillons lissés.)
    """
    rp = pd.Series(pred).rank().to_numpy()
    rr = pd.Series(ret).rank().to_numpy()
    return ((rp - rp.mean()) / rp.std()) * ((rr - rr.mean()) / rr.std())


def cluster_ic(prods, days):
    """IC moyen et t-stat avec erreur-type par grappes de jours."""
    n = len(prods)
    ic = float(prods.mean())
    g = pd.Series(prods).groupby(days).agg(["sum", "count"])
    se = np.sqrt(((g["sum"] - g["count"] * ic) ** 2).sum()) / n
    return ic, (ic / se if se > 0 else float("nan")), int(len(g))


def day_bootstrap(values, days, n_boot=N_BOOT, seed=SEED):
    """Bootstrap par jour de la moyenne par trade. Retourne (moyenne, borne basse 2,5 %, borne haute 97,5 %)."""
    if len(values) == 0:
        return 0.0, 0.0, 0.0
    g = pd.DataFrame({"v": values, "d": days}).groupby("d")["v"].agg(["sum", "count"])
    s, c = g["sum"].to_numpy(), g["count"].to_numpy()
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(s), size=(n_boot, len(s)))
    means = s[pick].sum(axis=1) / c[pick].sum(axis=1)
    return (
        float(values.mean()),
        float(np.quantile(means, 0.025)),
        float(np.quantile(means, 0.975)),
    )


def daily_sharpe(usd, trade_days, test_days):
    """Sharpe net annualisé sur le P&L journalier (les jours sans trade comptent comme 0)."""
    daily = pd.Series(0.0, index=np.sort(np.unique(test_days)))
    if len(usd):
        daily = daily.add(
            pd.Series(usd).groupby(trade_days).sum(), fill_value=0.0
        ).sort_index()
    sd = daily.std()
    sharpe = float(daily.mean() / sd * np.sqrt(252)) if sd > 0 else 0.0
    return sharpe, daily


def subset_stats(H, folds, sym_mask):
    prods, pdays, rets = [], [], []
    G, C, CX, A, U, TD, test_days, fold_alpha = [], [], [], [], [], [], [], []
    for f in folds:
        sel = sym_mask[D["sym"][f["te"]]]
        if not sel.any():
            continue
        idx, p = f["te"][sel], f["pred"][sel]
        r = D[f"y{H}"][idx]
        rets.append(r)
        prods.append(rank_products(f["z"][sel], f["zy"][sel]))  # IC sur z-scores
        pdays.append(D["day"][idx])
        test_days.append(D["day"][idx])
        sym_mean = {
            int(s): float(r[D["sym"][idx] == s].mean())
            for s in np.unique(D["sym"][idx])
        }
        g, c, cx, a, u, d = simulate(idx, p, H, f["thr"], sym_mean)
        G.append(g), C.append(c), CX.append(cx), A.append(a), U.append(u), TD.append(d)
        fold_alpha.append(float((a - c).sum()) if len(a) else 0.0)
    if not prods:
        return None
    gross, cost, cost_x, alpha, usd, tdays = (
        np.concatenate(x) for x in (G, C, CX, A, U, TD)
    )
    n_tr = len(gross)
    ic, t, n_days = cluster_ic(np.concatenate(prods), np.concatenate(pdays))
    net = gross - cost
    alpha_net = alpha - cost  # rendement net de coûts ET de la dérive du titre
    a_mean, a_lo, a_hi = day_bootstrap(alpha_net, tdays)
    sharpe, daily = daily_sharpe(usd, tdays, np.concatenate(test_days))
    return {
        "ic": ic,
        "t_stat": float(t),
        "n_days": n_days,
        "trades": int(n_tr),
        "gross_bps": float(gross.mean()) if n_tr else 0.0,
        "cost_bps": float(cost.mean()) if n_tr else 0.0,
        "net_bps": float(net.mean()) if n_tr else 0.0,
        "net_stress_bps": float((gross - cost_x).mean()) if n_tr else 0.0,
        "alpha_net_bps": a_mean,
        "alpha_net_ci": [a_lo, a_hi],
        "net_usd": float(usd.sum()),
        "sharpe_daily": sharpe,
        "max_drawdown_usd": float((daily.cumsum() - daily.cumsum().cummax()).min()),
        "folds_positive": int(sum(x > 0 for x in fold_alpha)),
        "n_folds": len(fold_alpha),
        "uncond_bps": float(np.concatenate(rets).mean() * 1e4),
        "net_curve": net.tolist(),
        "daily": daily,
    }


def has_edge(s_all, s_hold):
    """
    Critère strict : tout doit passer.
      - IC significatif (seuil corrigé des comparaisons multiples)
      - alpha net (après coûts ET dérive) > 0 avec borne basse du bootstrap > 0
      - encore > 0 sous coûts de stress
      - alpha positif sur au moins 75 % des plis
      - net > 0 sur les titres jamais vus
    """
    if not s_all or not np.isfinite(s_all["t_stat"]):
        return False
    ok = (
        s_all["t_stat"] > T_CRIT
        and s_all["alpha_net_ci"][0] > 0
        and s_all["net_stress_bps"] > 0
        and s_all["folds_positive"] >= int(np.ceil(0.75 * s_all["n_folds"]))
    )
    if s_hold:
        ok = ok and s_hold["net_bps"] > 0
    return bool(ok)


def fmt(s):
    if s is None:
        return "—"
    return (
        f"IC {s['ic']:+.3f} (t={s['t_stat']:+.1f}, {s['n_days']} j) | {s['trades']:>5} trades | "
        f"brut {s['gross_bps']:+6.1f} coût {s['cost_bps']:5.1f} net {s['net_bps']:+6.1f} bps | "
        f"alpha net {s['alpha_net_bps']:+6.1f} [{s['alpha_net_ci'][0]:+.1f}; {s['alpha_net_ci'][1]:+.1f}] | "
        f"stress {s['net_stress_bps']:+6.1f} | Sharpe {s['sharpe_daily']:+.2f} | "
        f"DD {s['max_drawdown_usd']:+.0f}$ | net {s['net_usd']:+9.0f}$ | plis>0 {s['folds_positive']}/{s['n_folds']}"
    )


# ===================== 5. Walk-forward =====================
def scale_fit(tr):
    flat = D["X"][tr].reshape(-1, N_FEATURES)
    mean = flat.mean(axis=0).astype(np.float32)
    std = flat.std(axis=0)
    return mean, np.where(std > 1e-12, std, 1.0).astype(np.float32)


def walk_forward():
    results, curves = {}, {}
    hold_ids = [D["names"].index(s) for s in D["hold_names"]]
    all_mask = ~np.isin(np.arange(D["n_sym"]), hold_ids)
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
            zte_true = y[te] / sig[D["sym"][te]]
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
                pva = fn(Xva) * sig[D["sym"][va]]
                thr = max(float(np.quantile(pva, 1 - TOP_FRAC)), 0.0)
                zte = fn(Xte)
                folds[name].append(
                    {
                        "te": te,
                        "z": zte,
                        "zy": zte_true,
                        "pred": zte * sig[D["sym"][te]],  # rendement prédit (fraction)
                        "thr": thr,
                    }
                )
            print(f"    pli terminé en {time.time() - t_start:.0f}s")

        results[H], curves[H] = {}, {}
        print(
            f"\n--- Résultats horizon {H} ({ORDER_QTY} actions, plan {PLAN}, slippage {SLIPPAGE_BPS} bps/côté, "
            f"stress x{STRESS_MULT:g}, seuil t={T_CRIT:.2f}) ---"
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
            curves[H][name] = s_all["daily"] if s_all else None
            print(f"{name:>12} | titres d'entraînement : {fmt(s_all)}")
            if s_hold:
                print(
                    f"{'':>12} | titres jamais vus ({','.join(D['hold_names'])}) : {fmt(s_hold)}"
                )
            if s_tgt:
                print(f"{'':>12} | {TARGET_SYMBOL} seul : {fmt(s_tgt)}")
            print(
                f"{'':>12} | rendement moyen d'un trade au hasard : {s_all['uncond_bps']:+.1f} bps"
                f"  -> EDGE DÉMONTRÉ : {'OUI' if edge else 'NON'}"
            )
    return results, curves


def plot_curves(curves):
    """Courbe de capital chronologique : P&L journalier cumulé en dollars."""
    fig, axes = plt.subplots(
        1, max(len(curves), 1), figsize=(6 * max(len(curves), 1), 4), squeeze=False
    )
    for ax, (H, c) in zip(axes[0], curves.items()):
        for name, daily in c.items():
            if daily is not None and len(daily):
                ax.plot(daily.index.to_numpy(), daily.cumsum().to_numpy(), label=name)
        ax.axhline(0, color="gray", lw=0.5)
        ax.set_title(f"Horizon {H} barres — P&L net cumulé par jour ($)")
        ax.set_xlabel("jour de bourse (indice)")
        ax.legend()
    plt.tight_layout()
    plt.savefig("walk_forward.png", dpi=130)


def strip(d):
    return {k: v for k, v in d.items() if k not in DROP_KEYS}


# ===================== 6. Modèle final =====================
def train_final(H, wf):
    print(
        f"\n######## Entraînement final, horizon {H} barres ({len(D['names'])} symboles) ########"
    )
    tr, va, _, train_end = split(H, None, include_holdout=True)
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
            k: (strip(r[k]) if r[k] else None) for k in ("all", "holdout", "target")
        }
    meta = {
        "version": "basket-v2",
        "execution": "signal à la clôture de la barre e, entrée open[e+1], sortie open[e+1+H]",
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
        "edge_demonstrated": edge,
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
                            k: (strip(v) if isinstance(v, dict) else v)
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
