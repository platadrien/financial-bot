# financial-bot

Bot de trading intraday sur actions US via Interactive Brokers (IB Gateway), avec un modèle
Transformer entraîné en commun sur un panier d'actions.

> **Avertissement.** Ce projet est un banc d'essai. Rien ne garantit qu'il existe un edge exploitable.
> Le bot démarre en **dry-run** (trades simulés), sur un compte **paper**. Le modèle ne doit passer
> à l'argent réel que si `edge_demonstrated` vaut `true` dans `models/basket/meta.json`, après plusieurs
> semaines de paper trading cohérentes avec le walk-forward.

## Architecture

```
tools/            code partagé : features, coûts IBKR, univers, PositionalEncoding
model_training/   collecte des données + entraînement (laptop, pas dans Docker)
model_api/        API Flask (gunicorn) : barres -> rendement prédit sur H barres
bot/              un bot par symbole : exécute le signal, sortie à heure fixe
models/basket/    intraday_transformer.keras + meta.json (produits par l'entraînement)
```

## Stratégie

Toutes les 10 min, à la clôture d'une barre, le modèle prédit le rendement sur **H barres** (H=6 : 1 h).
Si le signal est BUY et que le bot est à plat : achat au marché. Sortie au marché H barres plus tard,
**avant 15:50 New York**. Long-only, une position à la fois, jamais de position la nuit.

## Utilisation

```bash
pip install -r model_training/requirements.txt

# 1. Collecter l'historique (IB Gateway paper doit tourner ; reprenable, ~1h30 pour 25 symboles)
python model_training/basket/collect_basket.py

# 2. Évaluer en walk-forward : LA question est « y a-t-il un edge ? »
MODE=eval HORIZONS=3,6,12 python model_training/basket/train_basket.py

# 3. Entraîner le modèle de production
MODE=final FINAL_HORIZON=6 python model_training/basket/train_basket.py   # ou MODE=all pour 2 + 3

# 4. Lancer (dry-run par défaut)
docker compose build
docker compose up -d model-api ib-gateway
curl localhost:5000/health
docker compose up -d bot-nvda && docker compose logs -f bot-nvda
```

Variables utiles de l'entraînement : `SYMBOLS`, `HOLDOUT` (titres jamais vus), `TARGET_SYMBOL`,
`HORIZONS`, `N_FOLDS`, `EPOCHS`, `TRAIN_STRIDE`, `ORDER_QTY`, `COMMISSION_PLAN` (`tiered`/`fixed`),
`SLIPPAGE_BPS`. Pour tester vite : peu de symboles et `EPOCHS=10`.

## Lire les résultats du walk-forward

Chaque modèle (ridge = baseline linéaire, transformer) est évalué sur des périodes jamais vues, avec :
IC (corrélation de rang prédiction/réalisé, t-stat par grappes de jours), trades simulés avec la vraie
structure de coûts (commission avec minimum par ordre + slippage), et verdict **EDGE DÉMONTRÉ** qui exige :
t > 2, net moyen par trade > 0, net positif dans au moins 75 % des plis, et net > 0 sur les titres jamais vus.
Si le ridge ne trouve rien, le transformer n'a probablement rien à trouver non plus.

## Passer en paper trading avec ordres

Dans `.env` : `ORDERS_ENABLED=true`. Le bot refuse de démarrer avec les ordres activés sur un compte
réel sauf si `LIVE_CONFIRM=yes`. Journal des trades et commissions réelles :
`docker compose exec bot-nvda cat /data/trades.csv`.
Un bot par symbole : copie le bloc commenté dans `docker-compose.yml` (symbole + `IB_CLIENT_ID` uniques).

## Coûts : à vérifier dans TA grille IBKR

Le modèle de coût (`tools/costs.py`) reprend les tarifs publics (Tiered 0,0035 $/action, minimum 0,35 $
par ordre ; Fixed 0,005 $/action, minimum 1 $). Il n'inclut ni les frais d'échange/réglementaires ni
l'abonnement de données. À 1 action, le minimum de commission représente des dizaines de points de base :
d'où `ORDER_QTY=100` par défaut.

## Limites connues

- Les features n'incluent pas l'heure de la journée.
- Les signaux SELL ne ferment rien (seule la sortie à heure fixe est backtestée).
- Les symboles du panier sont corrélés : le gain en données est inférieur au nombre de titres.
- `ib_insync` n'est plus maintenu.
