"""
Bot de trading intraday pour UN symbole (une instance du bot par symbole).

Stratégie (identique au backtest de train_basket.py) :
  - toutes les 10 min, à la clôture d'une barre : le modèle prédit le rendement sur H barres
  - signal BUY et aucune position -> achat au marché
  - sortie au marché exactement H barres plus tard (time stop), jamais plus tard que 15:50 New York
  - long-only, une seule position à la fois, à plat chaque soir
  - un signal SELL n'ouvre rien et ne ferme rien (ce n'est pas ce qui est backtesté)

L'état de la position est écrit sur disque (volume /data) : un redémarrage ne perd pas la position.
Le bot ne gère QUE les actions qu'il a lui-même achetées : si tu détiens déjà des actions du
même titre sur le compte, il n'y touche pas.
"""

import csv
import json
import logging
import os
import signal as os_signal
import sys
import time
from datetime import datetime, timedelta, timezone
from datetime import time as dtime
from pathlib import Path
from zoneinfo import ZoneInfo

import requests
from ib_insync import IB, MarketOrder, Stock, util

try:
    from tools.costs import round_trip_cost_bps
except ModuleNotFoundError:  # lancement local : python bot/bot.py depuis la racine du repo
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from tools.costs import round_trip_cost_bps

logging.basicConfig(level=logging.INFO, format="%(asctime)s — %(message)s")
log = logging.getLogger(__name__)

NY = ZoneInfo("America/New_York")


def env_bool(name: str, default: bool = False) -> bool:
    return os.getenv(name, str(default)).strip().lower() in ("1", "true", "yes", "on")


# ===================== Config (via variables d'environnement) =====================
IB_HOST = os.getenv("IB_HOST", "ib-gateway")
IB_PORT = int(os.getenv("IB_PORT", "4004"))  # 4004 = paper (port interne gnzsnz)
IB_CLIENT_ID = int(os.getenv("IB_CLIENT_ID", "10"))  # UNIQUE par instance du bot
MODEL_API_URL = os.getenv("MODEL_API_URL", "http://model-api:5000")
SYMBOL = os.getenv("SYMBOL", "NVDA").upper()

N_BARS = 33  # 32 barres de fenêtre + 1 barre précédente (pour calculer les rendements)
FEATURE_COLS = ["open", "high", "low", "close", "volume", "average", "barCount"]
BAR_SECONDS = 600  # barres de 10 min
BAR_DELAY = 5  # secondes d'attente après la clôture d'une barre
MAX_BAR_AGE = 900  # barre close plus vieille que 15 min => marché fermé / données figées
FLAT_TIME = dtime(15, 50)  # heure New York à laquelle toute position doit être sortie

# --- Sécurité des ordres ---
ORDERS_ENABLED = env_bool("ORDERS_ENABLED", False)  # False = dry-run : trades simulés, aucun ordre envoyé
ORDER_QTY = int(os.getenv("ORDER_QTY", "100"))
MAX_POSITION = int(os.getenv("MAX_POSITION", "100"))  # plafond de sécurité sur la quantité
LIVE_CONFIRM = os.getenv("LIVE_CONFIRM", "")  # doit valoir "yes" pour trader un compte réel

# --- Coûts (utilisés pour estimer le P&L en dry-run) ---
COMMISSION_PLAN = os.getenv("COMMISSION_PLAN", "tiered")
SLIPPAGE_BPS = float(os.getenv("SLIPPAGE_BPS", "2.0"))

# --- Persistance ---
STATE_DIR = os.getenv("STATE_DIR", "/data")
STATE_PATH = os.path.join(STATE_DIR, f"state_{SYMBOL}.json")
TRADES_LOG = os.path.join(STATE_DIR, "trades.csv")

STOP = False


def _handle_stop(signum, frame):
    global STOP
    STOP = True
    log.info("Signal d'arrêt reçu, fin de la boucle...")


os_signal.signal(os_signal.SIGTERM, _handle_stop)
os_signal.signal(os_signal.SIGINT, _handle_stop)


# ===================== Temps =====================
def bar_end_utc(bar_date) -> datetime:
    """Heure de fin (UTC) d'une barre IB dont `bar_date` est l'heure de début."""
    if bar_date.tzinfo is None:
        bar_date = bar_date.replace(tzinfo=NY)
    return bar_date.astimezone(timezone.utc) + timedelta(seconds=BAR_SECONDS)


def seconds_until_next_bar(now_ts: float | None = None) -> float:
    now_ts = time.time() if now_ts is None else now_ts
    next_boundary = (int(now_ts) // BAR_SECONDS + 1) * BAR_SECONDS
    return next_boundary + BAR_DELAY - now_ts


def can_trade_now() -> bool:
    """Ordres autorisés uniquement en séance régulière (lun-ven 9:30-15:55 New York)."""
    now = datetime.now(NY)
    if now.weekday() >= 5:
        return False
    minutes = now.hour * 60 + now.minute
    return 9 * 60 + 30 <= minutes < 15 * 60 + 55


def session_deadline(dt_utc: datetime) -> datetime:
    """15:50 New York du jour de `dt_utc`, en UTC : heure limite de sortie."""
    ny = dt_utc.astimezone(NY)
    return datetime.combine(ny.date(), FLAT_TIME, tzinfo=NY).astimezone(timezone.utc)


def wait_until_next_bar(ib: IB):
    """Dort jusqu'à la prochaine clôture de barre (par paliers pour réagir à l'arrêt)."""
    remaining = seconds_until_next_bar()
    log.info(f"Prochaine barre dans {remaining:.0f}s")
    while remaining > 0 and not STOP:
        ib.sleep(min(remaining, 30))
        remaining = seconds_until_next_bar() if remaining > 30 else 0


# ===================== Connexion IB =====================
def ensure_connected(ib: IB) -> bool:
    if ib.isConnected():
        return True
    for attempt in range(5):
        if STOP:
            return False
        try:
            ib.connect(IB_HOST, IB_PORT, clientId=IB_CLIENT_ID, timeout=20)
            log.info(f"Connecté à IB Gateway ({IB_HOST}:{IB_PORT})")
            return True
        except Exception as e:
            log.warning(f"Connexion {attempt + 1}/5 échouée : {e} — retry dans 10s")
            time.sleep(10)
    return False


def check_account_safety(ib: IB):
    """Refuse de passer des ordres sur un compte réel sans confirmation explicite."""
    accounts = ib.managedAccounts()
    is_paper = bool(accounts) and all(a.startswith("DU") for a in accounts)
    log.info(f"Compte(s) : {accounts} — {'PAPER' if is_paper else 'RÉEL'}")
    log.info(f"Ordres : {'ACTIVÉS' if ORDERS_ENABLED else 'désactivés (dry-run : trades simulés)'}")
    if ORDERS_ENABLED and not is_paper and LIVE_CONFIRM.lower() != "yes":
        log.error("Compte réel détecté : définis LIVE_CONFIRM=yes pour autoriser les ordres.")
        sys.exit(1)


# ===================== Données =====================
def fetch_closed_bars(ib: IB, contract):
    """
    Retourne (bars, last_bar_end) avec exactement N_BARS barres *closes*,
    ou None si les données sont indisponibles, incomplètes ou périmées.
    """
    bars = ib.reqHistoricalData(
        contract,
        endDateTime="",
        durationStr="2 D",  # assez pour avoir 33 barres même en début de séance
        barSizeSetting="10 mins",
        whatToShow="TRADES",
        useRTH=True,  # même réglage que l'entraînement
        formatDate=1,
    )
    if not bars:
        log.warning("Aucune barre reçue depuis IB")
        return None

    now = datetime.now(timezone.utc)
    closed = [b for b in bars if bar_end_utc(b.date) <= now]  # exclut la barre en cours
    if len(closed) < N_BARS:
        log.warning(f"Pas assez de barres closes : {len(closed)}/{N_BARS}")
        return None

    last_end = bar_end_utc(closed[-1].date)
    age = (now - last_end).total_seconds()
    if age > MAX_BAR_AGE:
        log.info(f"Dernière barre close vieille de {age / 60:.0f} min — marché fermé, on passe")
        return None

    df = util.df(closed)[FEATURE_COLS].tail(N_BARS)
    if not df.notna().all().all() or (df["volume"] <= 0).any():
        log.warning("Barres invalides (NaN ou volume nul), on passe")
        return None

    return df.to_numpy(dtype=float).tolist(), last_end


# ===================== API modèle =====================
def wait_for_model_api() -> dict | None:
    log.info("Attente de l'API modèle...")
    for _ in range(30):
        if STOP:
            return None
        try:
            r = requests.get(f"{MODEL_API_URL}/health", timeout=5)
            health = r.json()
            if health.get("status") == "ok":
                log.info("API modèle prête ✓")
                return health
        except Exception:
            pass
        time.sleep(5)
    return None


def get_prediction(bars: list) -> dict | None:
    try:
        response = requests.post(
            f"{MODEL_API_URL}/predict", json={"symbol": SYMBOL, "bars": bars}, timeout=30
        )
        response.raise_for_status()
        return response.json()
    except requests.exceptions.ConnectionError:
        log.error("Impossible de joindre l'API modèle")
    except Exception as e:
        log.error(f"Erreur appel API : {e}")
    return None


# ===================== État persistant =====================
def load_state() -> dict | None:
    """Position ouverte du bot, ou None si à plat."""
    try:
        with open(STATE_PATH) as f:
            return json.load(f).get("position")
    except FileNotFoundError:
        return None
    except Exception as e:
        log.error(f"État illisible ({e}) — traité comme à plat, vérifie {STATE_PATH}")
        return None


def save_state(position: dict | None):
    os.makedirs(STATE_DIR, exist_ok=True)
    tmp = STATE_PATH + ".tmp"
    with open(tmp, "w") as f:
        json.dump({"position": position}, f, indent=2)
    os.replace(tmp, STATE_PATH)  # écriture atomique


def log_trade_row(mode: str, action: str, qty: int, price: float, commission: float, note: str = ""):
    os.makedirs(STATE_DIR, exist_ok=True)
    new = not os.path.exists(TRADES_LOG)
    with open(TRADES_LOG, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["ts_utc", "symbol", "mode", "action", "qty", "price", "commission_usd", "note"])
        w.writerow([datetime.now(timezone.utc).isoformat(timespec="seconds"), SYMBOL, mode, action, qty,
                    round(price, 4), round(commission, 4), note])


# ===================== Ordres =====================
def get_position(ib: IB) -> int:
    return int(sum(p.position for p in ib.positions() if p.contract.symbol == SYMBOL))


def has_open_order(ib: IB) -> bool:
    return any(t.contract.symbol == SYMBOL and not t.isDone() for t in ib.openTrades())


def await_fill(ib: IB, trade, timeout: float = 20.0):
    """Attend l'exécution ; annule si elle traîne. Retourne (quantité, prix moyen, commission $)."""
    deadline = time.time() + timeout
    while not trade.isDone() and time.time() < deadline:
        ib.sleep(0.5)
    if not trade.isDone():
        log.warning("Ordre non exécuté dans le délai — annulation")
        ib.cancelOrder(trade.order)
        ib.sleep(2)
    ib.sleep(2)  # laisse arriver les rapports de commission
    filled = int(trade.orderStatus.filled)
    price = float(trade.orderStatus.avgFillPrice or 0.0)
    commission = 0.0
    for fill in trade.fills:
        c = getattr(getattr(fill, "commissionReport", None), "commission", 0.0) or 0.0
        commission += c if c < 1e6 else 0.0  # IB renvoie une valeur géante quand c'est « non défini »
    return filled, price, commission


def log_closed_trade(position: dict, exit_price: float, exit_commission: float):
    entry, qty = position["entry_price"], position["qty"]
    gross_bps = (exit_price / entry - 1) * 1e4
    if position["mode"] == "live":
        comm = position.get("entry_commission", 0.0) + exit_commission
        cost_bps = comm / (qty * entry) * 1e4
        cost_txt = f"commissions réelles ${comm:.2f} ({cost_bps:.1f} bps)"
    else:
        cost_bps = round_trip_cost_bps(qty, entry, COMMISSION_PLAN, SLIPPAGE_BPS)
        cost_txt = f"coût estimé {cost_bps:.1f} bps (commission {COMMISSION_PLAN} + slippage)"
    net_usd = (gross_bps - cost_bps) / 1e4 * qty * entry
    log.info(
        f"{'🟢' if net_usd > 0 else '🔴'} Trade clos [{position['mode']}] : {entry:.2f} -> {exit_price:.2f} | "
        f"brut {gross_bps:+.1f} bps | {cost_txt} | net {net_usd:+.2f} $"
    )


def exit_if_due(ib: IB, contract, position: dict, price_hint: float | None) -> dict | None:
    """Sortie à heure fixe (time stop). Retourne la position restante (None si clôturée)."""
    now = datetime.now(timezone.utc)
    if now < datetime.fromisoformat(position["planned_exit"]):
        return position
    if not can_trade_now():
        log.warning("Sortie due mais hors séance : elle sera exécutée à la prochaine séance")
        return position

    if position["mode"] == "dry":
        if price_hint is None:
            log.warning("Sortie simulée en attente d'un prix valide")
            return position
        log_closed_trade(position, price_hint, 0.0)
        log_trade_row("dry", "SELL", position["qty"], price_hint, 0.0, "time stop (simulé)")
        save_state(None)
        return None

    # --- position réelle ---
    if not ORDERS_ENABLED:
        log.error("Position RÉELLE ouverte mais ORDERS_ENABLED=false : sortie manuelle requise !")
        return position
    ib_pos = get_position(ib)
    qty = min(position["qty"], ib_pos)
    if qty <= 0:
        log.error("Position introuvable côté IB (clôturée à la main ?) — état effacé")
        save_state(None)
        return None
    if has_open_order(ib):
        log.info("Ordre déjà en attente, on n'en ajoute pas")
        return position

    trade = ib.placeOrder(contract, MarketOrder("SELL", qty))
    filled, price, commission = await_fill(ib, trade)
    log.info(f"Ordre SELL {qty} : exécuté {filled} @ {price:.2f}, commission ${commission:.2f}")
    share = min(filled / position["qty"], 1.0)  # part de la position réellement sortie
    entry_comm = position.get("entry_commission", 0.0)
    if filled > 0:
        log_trade_row("live", "SELL", filled, price, commission, "time stop")
        log_closed_trade({**position, "qty": filled, "entry_commission": entry_comm * share}, price, commission)
    if filled >= position["qty"]:
        save_state(None)
        return None
    # sortie partielle : le reste garde sa part de la commission d'entrée
    position = {**position, "qty": position["qty"] - filled, "entry_commission": entry_comm * (1 - share)}
    save_state(position)
    return position


def enter_if_signal(ib: IB, contract, prediction: dict, last_end: datetime, price: float) -> dict | None:
    """Ouvre une position sur signal BUY. Retourne la nouvelle position, ou None."""
    signal = prediction["signal"]
    bps = prediction["predicted_return_bps"]
    horizon = int(prediction["horizon_bars"])
    log.info(f"Prix ${price:.2f} | rendement prévu sur {horizon} barres : {bps:+.1f} bps | signal {signal}")
    if signal != "BUY":
        return None

    planned_exit = last_end + timedelta(seconds=horizon * BAR_SECONDS)
    if planned_exit > session_deadline(last_end):
        log.info("BUY ignoré : la sortie tomberait après 15:50 (pas de position la nuit)")
        return None
    if not can_trade_now():
        log.info("BUY ignoré : hors séance régulière")
        return None
    qty = min(ORDER_QTY, MAX_POSITION)
    if qty <= 0:
        return None

    position = {
        "mode": "live" if ORDERS_ENABLED else "dry",
        "qty": qty,
        "entry_price": price,
        "entry_time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "planned_exit": planned_exit.isoformat(),
        "horizon": horizon,
        "entry_commission": 0.0,
    }

    if not ORDERS_ENABLED:
        log.info(f"📈 [DRY-RUN] achat simulé {qty} {SYMBOL} @ {price:.2f}, sortie prévue {planned_exit.astimezone(NY):%H:%M} NY")
        log_trade_row("dry", "BUY", qty, price, 0.0, "simulé")
        save_state(position)
        return position

    if has_open_order(ib):
        log.info("Ordre déjà en attente, on n'en ajoute pas")
        return None
    trade = ib.placeOrder(contract, MarketOrder("BUY", qty))
    filled, fill_price, commission = await_fill(ib, trade)
    log.info(f"📈 Ordre BUY {qty} : exécuté {filled} @ {fill_price:.2f}, commission ${commission:.2f}")
    if filled <= 0:
        return None
    position.update(qty=filled, entry_price=fill_price, entry_commission=commission)
    log_trade_row("live", "BUY", filled, fill_price, commission, "")
    save_state(position)
    return position


# ===================== Boucle principale =====================
def main():
    health = wait_for_model_api()
    if health is None:
        raise RuntimeError("API modèle non disponible après 150s")
    if SYMBOL not in health.get("symbols", []):
        raise RuntimeError(f"{SYMBOL} n'est pas dans l'univers du modèle : {health.get('symbols')}")
    if health.get("edge_demonstrated") is not True:
        log.warning("⚠ Le modèle n'a PAS d'edge démontré en walk-forward : paper trading / dry-run uniquement.")
    log.info(f"Modèle : horizon {health.get('horizon_bars')} barres, version {health.get('model_version')}")

    ib = IB()
    if not ensure_connected(ib):
        raise ConnectionError("Impossible de se connecter à IB Gateway")
    contract = Stock(SYMBOL, "SMART", "USD")
    ib.qualifyContracts(contract)
    check_account_safety(ib)

    position = load_state()
    if position:
        if position["mode"] == "dry" and ORDERS_ENABLED:
            log.info("Position simulée d'une exécution précédente ignorée (mode live maintenant)")
            position = None
            save_state(None)
        elif position["mode"] == "live" and get_position(ib) < position["qty"]:
            log.error("Position de l'état introuvable côté IB — état effacé")
            position = None
            save_state(None)
        else:
            log.info(f"Position reprise : {position['qty']} {SYMBOL} @ {position['entry_price']:.2f}, "
                     f"sortie prévue {datetime.fromisoformat(position['planned_exit']).astimezone(NY):%d/%m %H:%M} NY")

    last_processed = None
    log.info(f"Démarrage — {SYMBOL}, quantité {ORDER_QTY}, une décision par barre de 10 min")

    while not STOP:
        wait_until_next_bar(ib)
        if STOP:
            break
        try:
            if not ensure_connected(ib):
                log.error("IB Gateway injoignable, nouvelle tentative à la prochaine barre")
                continue

            result = fetch_closed_bars(ib, contract)
            price = result[0][-1][3] if result else None

            # 1) Sortie : ne dépend que de l'horloge, même si les données sont indisponibles
            if position:
                position = exit_if_due(ib, contract, position, price)
            if result is None:
                continue
            bars, last_end = result

            # 2) Entrée : seulement si à plat et barre pas encore traitée
            if position:
                log.info(f"En position jusqu'à {datetime.fromisoformat(position['planned_exit']).astimezone(NY):%H:%M} NY")
                continue
            if last_end == last_processed:
                log.info("Barre déjà traitée, on passe")
                continue
            prediction = get_prediction(bars)
            if prediction is None:
                continue
            last_processed = last_end
            position = enter_if_signal(ib, contract, prediction, last_end, price)

        except Exception:
            log.exception("Erreur dans l'itération, on continue à la prochaine barre")

    ib.disconnect()
    log.info("Bot arrêté proprement")


if __name__ == "__main__":
    main()
