"""Single source of truth for signal and label conventions (shared with the iOS app via model metadata)."""
SAMPLE_RATE = 2000          # PhysioNet 2016 is 2 kHz; a common rate removes the sampling rate as a dataset cue
WINDOW_SEC = 5.0
HOP_SEC = 2.5
WINDOW = int(SAMPLE_RATE * WINDOW_SEC)
HOP = int(SAMPLE_RATE * HOP_SEC)
BAND_HZ = (25.0, 800.0)

MURMUR_CLASSES = ("Absent", "Present", "Unknown")
ABSENT, PRESENT, UNKNOWN = 0, 1, 2
IGNORE = -1

TEST_FRACTION_FOLDS = 5     # 1/5 of the people are locked away as the test set
CV_FOLDS = 5
SPLIT_SEED = 20261203
