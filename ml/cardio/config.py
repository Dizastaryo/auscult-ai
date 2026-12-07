"""Single source of truth for signal and label conventions ."""
SAMPLE_RATE = 2000          # enough for heart sounds; a common rate removes the sampling rate as a dataset cue
WINDOW_SEC = 5.0
HOP_SEC = 2.5
WINDOW = int(SAMPLE_RATE * WINDOW_SEC)
HOP = int(SAMPLE_RATE * HOP_SEC)
BAND_HZ = (25.0, 800.0)
BAG = 4                     # crops per patient in training: one per auscultation point when there are several

MURMUR_CLASSES = ("Absent", "Present", "Unknown")
ABSENT, PRESENT, UNKNOWN = 0, 1, 2
IGNORE = -1

TEST_FRACTION_FOLDS = 5     # 1/5 of the people of CirCor and ZCHSound are locked away
CV_FOLDS = 5
SPLIT_SEED = 20261203

# ---- children model: 3 months - 17 years
SHARE = {"circor": 0.55, "zchsound": 0.45}
DATASETS = tuple(SHARE)
TYPES = ("VSD", "ASD", "PDA")       # known for ZCHSound only
MIN_AGE_DAYS = 90                   # the youngest healthy child of ZCHSound is 74 days old
# 58% of the CirCor patients with an abnormal outcome have no audible murmur (repaired defects, arrhythmia, ...; AUROC 0.56 in our analysis).
# Their diagnosis does not enter the loss; they stay in every evaluation.
SILENT_WEIGHT, SILENT_SHARE = 0.0, 0.3
# Innocent murmurs: telling them from pathological ones is the actual question of a paediatric cardiologist.
INNOCENT_WEIGHT = 2.0
