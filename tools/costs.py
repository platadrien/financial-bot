"""
Modèle de coût d'un aller-retour sur actions US chez Interactive Brokers (IBKR Pro).

Grille IBKR Pro US consultée le 19/12/2026 (page « Commissions Stocks », région Amériques) :

Commission (volume mensuel <= 300 000 actions) :
  - Tiered : 0,0035 $/action, minimum 0,35 $ par ordre, plafond 1 % de la valeur
  - Fixed  : 0,005 $/action,  minimum 1,00 $ par ordre, plafond 1 % de la valeur

Frais tiers (en plus de la commission) :
  - Tiered : frais d'échange (variables selon la plateforme, voir EXCHANGE_FEE_PER_SHARE),
             clearing NSCC/DTC 0,0002 $/action (plafond 0,5 % de la valeur),
             « pass-through » NYSE (commission x 0,000175) et FINRA (commission x 0,000565),
             frais réglementaires.
  - Fixed  : frais réglementaires seulement (la page liste « Regulatory Fees » comme frais
             tiers du plan Fixed, alors qu'ailleurs IBKR dit qu'ils sont inclus : on les
             compte par prudence).

Frais réglementaires (page IBKR) :
  - SEC : 0,0000206 x valeur des VENTES
  - FINRA CAT : 0,000003 x quantité
  - FINRA TAF : 0 $ jusqu'au 31/12/2026 (« fee holiday »), puis un tarif par action vendue.

À VÉRIFIER dans ta grille de compte :
  - EXCHANGE_FEE_PER_SHARE : non lu sur la page (il y a une page par plateforme). 0,003 $/action
    est une estimation de frais d'extraction de liquidité, à confirmer. Un ordre qui ajoute de la
    liquidité peut au contraire recevoir un rebate.
  - TAF_PER_SHARE_SOLD : valeur à partir de 2027 non lue sur la page, estimation à confirmer.
  - Les paliers de volume (0,0020 $ au-delà de 300 000 actions/mois, etc.) ne sont pas modélisés.
Mesure les coûts réels avec le log des commissions du bot en paper trading.
"""

from datetime import date

PLANS = {
    "tiered": {"per_share": 0.0035, "minimum": 0.35, "max_pct": 0.01},
    "fixed": {"per_share": 0.005, "minimum": 1.00, "max_pct": 0.01},
}

# --- frais tiers (voir l'en-tête) ---
SEC_FEE_RATE = 0.0000206  # x valeur des ventes
CAT_FEE_PER_SHARE = 0.000003  # par action, achats et ventes
CLEARING_PER_SHARE = 0.00020  # NSCC/DTC, plan Tiered uniquement
CLEARING_MAX_PCT = 0.005
PASS_THROUGH_RATE = 0.000175 + 0.000565  # x commission, plan Tiered uniquement
EXCHANGE_FEE_PER_SHARE = 0.0030  # ESTIMATION, plan Tiered uniquement (à confirmer)
TAF_PER_SHARE_SOLD = 0.000166  # ESTIMATION, applicable après le fee holiday
TAF_MAX_PER_TRADE = 8.30  # ESTIMATION
TAF_HOLIDAY_END = date(2026, 12, 31)


def commission(qty: int, price: float, plan: str = "tiered") -> float:
    """Commission IBKR d'UN ordre, en dollars (hors frais tiers)."""
    p = PLANS[plan]
    c = max(p["per_share"] * qty, p["minimum"])
    return min(c, p["max_pct"] * qty * price)


def third_party_fees(
    qty: int,
    price: float,
    plan: str = "tiered",
    side: str = "buy",
    on: date | None = None,
) -> float:
    """Frais tiers d'UN ordre (achat ou vente), en dollars."""
    on = on or date.today()
    fees = CAT_FEE_PER_SHARE * qty
    if side == "sell":
        fees += SEC_FEE_RATE * qty * price
        if on > TAF_HOLIDAY_END:
            fees += min(TAF_PER_SHARE_SOLD * qty, TAF_MAX_PER_TRADE)
    if plan == "tiered":
        fees += EXCHANGE_FEE_PER_SHARE * qty
        fees += min(CLEARING_PER_SHARE * qty, CLEARING_MAX_PCT * qty * price)
        fees += PASS_THROUGH_RATE * commission(qty, price, plan)
    return fees


def round_trip_cost(
    qty: int,
    price: float,
    plan: str = "tiered",
    slippage_bps: float = 2.0,
    include_third_party: bool = True,
    on: date | None = None,
) -> float:
    """
    Coût total d'un aller-retour en dollars :
    2 commissions + frais tiers (achat + vente) + slippage/spread (en bps du notionnel, par côté).
    """
    cost = 2 * commission(qty, price, plan) + 2 * slippage_bps * 1e-4 * qty * price
    if include_third_party:
        cost += third_party_fees(qty, price, plan, "buy", on) + third_party_fees(
            qty, price, plan, "sell", on
        )
    return cost


def round_trip_cost_bps(
    qty: int,
    price: float,
    plan: str = "tiered",
    slippage_bps: float = 2.0,
    include_third_party: bool = True,
    on: date | None = None,
) -> float:
    """Même chose, exprimé en points de base du notionnel."""
    return (
        round_trip_cost(qty, price, plan, slippage_bps, include_third_party, on)
        / (qty * price)
        * 1e4
    )
