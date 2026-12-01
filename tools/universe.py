"""
Univers d'actions pour l'entraînement commun.

Choix : grandes capitalisations US très liquides, secteurs variés, pas seulement
les « gagnantes » récentes (biais de survie). Modifie librement la liste ou
surcharge-la avec la variable d'environnement SYMBOLS.
"""

DEFAULT_SYMBOLS = [
    # Tech / semi-conducteurs
    "NVDA",
    "AAPL",
    "MSFT",
    "AMZN",
    "GOOGL",
    "META",
    "TSLA",
    "AMD",
    "AVGO",
    "INTC",
    "CSCO",
    # Finance
    "JPM",
    "BAC",
    "GS",
    # Santé
    "UNH",
    "JNJ",
    "PFE",
    # Énergie
    "XOM",
    "CVX",
    # Consommation / industrie
    "PG",
    "KO",
    "WMT",
    "HD",
    "DIS",
    "CAT",
]

# Titres JAMAIS utilisés pour entraîner pendant l'évaluation walk-forward :
# ils servent uniquement à mesurer si le modèle généralise à des actions inconnues.
DEFAULT_HOLDOUT = ["AMD", "JPM", "KO"]
