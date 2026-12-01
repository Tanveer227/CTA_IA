"""The 13 aneurysm locations and their numeric class ids.

This is the single source of truth for class numbering. Id 0 means "no
aneurysm" (negative patch); ids 1–13 follow the alphabetical order below.
The strings must match the `location` column of the annotation CSV exactly.
"""

LOCATIONS = [
    "Anterior Communicating Artery",               # 1
    "Basilar Tip",                                 # 2
    "Left Anterior Cerebral Artery",               # 3
    "Left Infraclinoid Internal Carotid Artery",   # 4
    "Left Middle Cerebral Artery",                 # 5
    "Left Posterior Communicating Artery",         # 6
    "Left Supraclinoid Internal Carotid Artery",   # 7
    "Other Posterior Circulation",                 # 8
    "Right Anterior Cerebral Artery",              # 9
    "Right Infraclinoid Internal Carotid Artery",  # 10
    "Right Middle Cerebral Artery",                # 11
    "Right Posterior Communicating Artery",        # 12
    "Right Supraclinoid Internal Carotid Artery",  # 13
]

NUM_CLASSES = len(LOCATIONS)
NEGATIVE_ID = 0

LOCATION_TO_ID = {name: i + 1 for i, name in enumerate(LOCATIONS)}
ID_TO_LOCATION = {i: name for name, i in LOCATION_TO_ID.items()}
ID_TO_LOCATION[NEGATIVE_ID] = "NEGATIVE"

# Column names used in the label / fold CSVs: class_1 … class_13
CLASS_COLUMNS = [f"class_{i}" for i in range(1, NUM_CLASSES + 1)]


def location_to_id(location: str) -> int:
    """Map a location string to its class id; unknown strings return 0."""
    return LOCATION_TO_ID.get(str(location).strip(), NEGATIVE_ID)
