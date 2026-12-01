"""
Collecte l'historique 10 min (heures de marché) de plusieurs actions via IB Gateway.

  - un CSV par symbole : data/csv/<symbole en minuscules>/<SYMBOLE>_10min_2years.csv
    (même chemin que ton NVDA actuel, donc rien à déplacer)
  - reprise automatique : un symbole déjà collecté est sauté (FORCE=1 pour refaire),
    et un checkpoint par symbole permet de reprendre au milieu
  - gestion des erreurs de pacing d'IBKR (pause puis nouvel essai)

Variables d'environnement (toutes optionnelles) :
  IB_HOST=127.0.0.1  IB_PORT=4002 (paper)  IB_CLIENT_ID=1
  SYMBOLS=NVDA,AAPL,...  YEARS_BACK=2  PACING_SECONDS=2.0  FORCE=0

Durée : environ 104 requêtes par symbole. Avec 2 s de pause, compte ~4 min par
symbole, soit 1h30 pour 25 symboles. Lance-le une fois, il est relançable.
"""

import logging
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
from ib_insync import IB, Stock, util

ROOT_PATH = os.getenv("ROOT_PATH") or str(Path(__file__).resolve().parents[2])
sys.path.insert(0, ROOT_PATH)
from tools.universe import DEFAULT_SYMBOLS  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s — %(message)s")
log = logging.getLogger(__name__)

# ===================== Config =====================
HOST = os.getenv("IB_HOST", "127.0.0.1")
PORT = int(
    os.getenv("IB_PORT", "4002")
)  # 4002 = Gateway paper / 4001 = live / 7497 = TWS paper
CLIENT_ID = int(os.getenv("IB_CLIENT_ID", "1"))
SYMBOLS = [
    s.strip().upper()
    for s in os.getenv("SYMBOLS", ",".join(DEFAULT_SYMBOLS)).split(",")
    if s.strip()
]
YEARS_BACK = int(os.getenv("YEARS_BACK", "2"))
PACING_SECONDS = float(os.getenv("PACING_SECONDS", "2.0"))
FORCE = os.getenv("FORCE", "0") == "1"
USE_RTH = True  # heures de marché uniquement (même réglage que le bot)
MAX_RETRIES = 3


def output_paths(symbol: str):
    folder = Path(ROOT_PATH) / "data" / "csv" / symbol.lower()
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"{symbol}_10min_2years.csv", folder / f"{symbol}_checkpoint.csv"


def fetch_window(ib: IB, contract, end_dt: datetime, errors: list):
    """Une requête d'une semaine, avec pause et nouvel essai en cas de pacing."""
    for attempt in range(1, MAX_RETRIES + 1):
        errors.clear()
        bars = ib.reqHistoricalData(
            contract,
            endDateTime=end_dt,
            durationStr="1 W",
            barSizeSetting="10 mins",
            whatToShow="TRADES",
            useRTH=USE_RTH,
            formatDate=1,
        )
        pacing = [e for e in errors if "pacing" in e[1].lower()]
        if bars or not pacing:
            return bars
        log.warning(
            f"  pacing IBKR détecté (essai {attempt}/{MAX_RETRIES}) — pause 60 s"
        )
        ib.sleep(60)
    return []


def collect_symbol(ib: IB, symbol: str, errors: list) -> bool:
    csv_path, checkpoint = output_paths(symbol)
    if csv_path.exists() and not FORCE:
        log.info(
            f"[{symbol}] déjà collecté ({csv_path.name}) — ignoré (FORCE=1 pour refaire)"
        )
        return True

    contract = Stock(symbol, "SMART", "USD")
    qualified = ib.qualifyContracts(contract)
    if not qualified:
        log.error(f"[{symbol}] contrat introuvable — ignoré")
        return False

    end_date = datetime.now()
    start_date = end_date - timedelta(days=365 * YEARS_BACK)
    windows, current = [], end_date
    while current > start_date:
        windows.append(current)
        current -= timedelta(weeks=1)

    all_data = []
    if checkpoint.exists():
        existing = pd.read_csv(checkpoint, parse_dates=["date"])
        all_data.append(existing)
        windows = [w for w in windows if w > existing["date"].min().tz_localize(None)]
        log.info(
            f"[{symbol}] reprise depuis le checkpoint ({len(existing)} barres déjà là)"
        )

    log.info(f"[{symbol}] {len(windows)} requêtes à faire")
    for i, end_dt in enumerate(windows, 1):
        bars = fetch_window(ib, contract, end_dt, errors)
        if bars:
            all_data.append(util.df(bars))
        if i % 10 == 0 or i == len(windows):
            log.info(
                f"[{symbol}] {i}/{len(windows)} — {sum(len(d) for d in all_data)} barres"
            )
            if all_data:  # checkpoint régulier
                pd.concat(all_data).drop_duplicates(subset=["date"]).sort_values(
                    "date"
                ).to_csv(checkpoint, index=False)
        ib.sleep(PACING_SECONDS)

    if not all_data:
        log.error(f"[{symbol}] aucune donnée reçue (abonnement de données manquant ?)")
        return False

    df = (
        pd.concat(all_data)
        .drop_duplicates(subset=["date"])
        .sort_values("date")
        .reset_index(drop=True)
    )
    before = len(df)
    price_cols = ["open", "high", "low", "close", "average"]
    df = df[(df[price_cols] > 0).all(axis=1) & (df["volume"] > 0)].reset_index(
        drop=True
    )
    log.info(f"[{symbol}] {before - len(df)} barres invalides supprimées")
    log.info(
        f"[{symbol}] {len(df)} barres, du {df['date'].min()} au {df['date'].max()}"
    )

    df.to_csv(csv_path, index=False)
    if checkpoint.exists():
        checkpoint.unlink()
    return True


def main():
    ib = IB()
    ib.connect(HOST, PORT, clientId=CLIENT_ID)
    log.info(f"Connecté à IB Gateway ({HOST}:{PORT}) — {len(SYMBOLS)} symboles")

    errors: list = []  # (code, message) reçus pendant les requêtes
    ib.errorEvent += lambda reqId, code, msg, contract=None: errors.append(
        (code, str(msg))
    )

    done, failed = [], []
    try:
        for sym in SYMBOLS:
            try:
                (done if collect_symbol(ib, sym, errors) else failed).append(sym)
            except Exception as e:
                log.error(
                    f"[{sym}] erreur : {e} — le checkpoint est conservé, relance pour reprendre"
                )
                failed.append(sym)
    finally:
        ib.disconnect()

    log.info(f"Terminé — OK : {len(done)} | échecs : {failed or 'aucun'}")


if __name__ == "__main__":
    main()
