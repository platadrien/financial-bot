"""
Modèle de coût d'un aller-retour sur actions US chez Interactive Brokers.

Tarifs publics IBKR Pro (US stocks) :
  - Tiered : 0,0035 $/action (palier le plus bas), minimum 0,35 $ par ordre
  - Fixed  : 0,005 $/action, minimum 1,00 $ par ordre
  - plafond : 1 % de la valeur du trade, dans les deux cas

NON inclus (à vérifier dans TA grille, elle dépend de l'entité IBKR du compte) :
frais d'échange / clearing / réglementaires (Tiered) et abonnement de données.
Les coûts réels seront donc un peu plus élevés : mesure-les avec le log des
commissions du bot sur le paper trading.
"""

PLANS = {
    "tiered": {"per_share": 0.0035, "minimum": 0.35, "max_pct": 0.01},
    "fixed": {"per_share": 0.005, "minimum": 1.00, "max_pct": 0.01},
}


def commission(qty: int, price: float, plan: str = "tiered") -> float:
    """Commission d'UN ordre, en dollars."""
    p = PLANS[plan]
    c = max(p["per_share"] * qty, p["minimum"])
    return min(c, p["max_pct"] * qty * price)


def round_trip_cost(
    qty: int, price: float, plan: str = "tiered", slippage_bps: float = 2.0
) -> float:
    """
    Coût total d'un aller-retour en dollars :
    2 commissions + slippage/spread (en bps du notionnel, par côté).
    """
    return 2 * commission(qty, price, plan) + 2 * slippage_bps * 1e-4 * qty * price


def round_trip_cost_bps(
    qty: int, price: float, plan: str = "tiered", slippage_bps: float = 2.0
) -> float:
    """Même chose, exprimé en points de base du notionnel."""
    return round_trip_cost(qty, price, plan, slippage_bps) / (qty * price) * 1e4
