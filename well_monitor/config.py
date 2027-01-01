"""Names and settings that several modules share."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
DATABASE_URL = f"sqlite:///{RESULTS_DIR / 'wells.db'}"

# Sensors of the 3W dataset that are used: pressures, temperatures, gas lift flow and choke openings.
SENSORS = ["P-PDG", "P-TPT", "T-TPT", "P-MON-CKP", "T-JUS-CKP", "T-MON-CKP", "P-JUS-CKP",
           "P-JUS-CKGL", "QGL", "P-ANULAR", "PT-P", "ABER-CKP", "ABER-CKGL"]
SENSOR_NAMES = {
    "P-PDG": "Pressure at the downhole gauge", "P-TPT": "Pressure at the wellhead sensor",
    "T-TPT": "Temperature at the wellhead sensor", "P-MON-CKP": "Pressure before the production choke",
    "T-JUS-CKP": "Temperature after the production choke", "T-MON-CKP": "Temperature before the production choke",
    "P-JUS-CKP": "Pressure after the production choke", "P-JUS-CKGL": "Pressure after the gas lift choke",
    "QGL": "Gas lift flow rate", "P-ANULAR": "Pressure in the annulus",
    "PT-P": "Pressure after the wing valve", "ABER-CKP": "Opening of the production choke",
    "ABER-CKGL": "Opening of the gas lift choke"}
EVENTS = {0: "Normal operation", 1: "Abrupt rise of water", 2: "Safety valve closes by itself",
          3: "Severe slugging", 4: "Flow instability", 5: "Rapid productivity loss",
          6: "Quick restriction in choke", 7: "Scaling in choke", 8: "Hydrate in production line",
          9: "Hydrate in service line"}

WINDOW_MIN = 60          # every judgement looks at the last hour
STEP_MIN = 30            # a new judgement every 30 minutes
LEARNING_WINDOWS = 48    # windows a new well is observed first, about one day
RELEARN_DAYS = 30        # age after which a well is learned again in the side experiment
RELEARN_WINDOWS = 24     # windows used each time a well is learned again
GROUPINGS = range(1, 6)  # random divisions of the wells into test groups
FOLDS = 10
SEED = 0
