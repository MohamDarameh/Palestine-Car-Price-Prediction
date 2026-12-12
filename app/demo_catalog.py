"""Temporary UI examples, not categories or bounds derived from project data.

Replace these with approved reference data before connecting a trained model.
The temporary year range is 1980 through the current year in Palestine.
Raw category strings below are demo identifiers, not a trained model contract.
"""

from datetime import datetime
from zoneinfo import ZoneInfo


DEMO_MODELS = {
    "Toyota": ("Corolla", "Yaris"),
    "Hyundai": ("Elantra", "Tucson"),
    "Volkswagen": ("Golf", "Passat"),
}
MAKE_LABELS = {
    "Toyota": "تويوتا",
    "Hyundai": "هيونداي",
    "Volkswagen": "فولكس فاجن",
}
FUEL_LABELS = {
    "Petrol": "بنزين",
    "Diesel": "ديزل",
    "Hybrid": "هجين",
    "Electric": "كهرباء",
}
MIN_MODEL_YEAR = 1980
MAX_MODEL_YEAR = datetime.now(ZoneInfo("Asia/Hebron")).year
