


import re

# ----------------- Parts & Severity -----------------
PARTS = [
    "engine", "gearbox", "radiator", "battery", "suspension",
    "airbags", "brakes", "transmission", "fuel pump", "alternator",
    "clutch", "axle", "coolant", "steering", "piston", "valve"
]

NEGATIONS = ["not", "no", "without", "fine", "okay", "ok"]

# Map severity keywords to standard categories
SEVERITY_MAPPING = {
    "minor": ["minor", "small", "slight", "negligible", "low", "issue", "problem", "scratch"],
    "medium": ["medium", "moderate", "partial", "leakage", "leak"],
    "major": ["major", "big", "heavy", "important", "high", "failure", "fault", "damaged"],
    "severe": ["severe", "critical", "extreme", "total", "urgent", "serious", "totalled", "broken"]
}

SEVERITY_VARIANTS = [w.lower() for lst in SEVERITY_MAPPING.values() for w in lst]
SEVERITY_RANK = {"minor": 1, "medium": 2, "major": 3, "severe": 4, "none": 0}

# ----------------- Helper Functions -----------------
def preprocess_text(text):
    """Lowercase and split text into sentences."""
    text = text.lower()
    sentences = [s.strip() for s in re.split(r'[.!?]', text) if s.strip()]
    return sentences

def is_negated(sentence, part):
    """Return True if part is negated in the sentence."""
    sentence = sentence.lower()
    for neg in NEGATIONS:
        if f"{neg} {part}" in sentence or f"{part} {neg}" in sentence:
            return True
    return False

def normalize_severity(sev_word):
    """Map a keyword to standard severity."""
    if not sev_word:
        return "unspecified"
    sev_word = sev_word.lower()
    for key, variants in SEVERITY_MAPPING.items():
        if sev_word in variants:
            return key
    return "unspecified"

# ----------------- Main Extractor -----------------
def extract_internal_damage(text):
    sentences = preprocess_text(text)
    damage_dict = {}

    for sentence in sentences:
        for part in PARTS:
            if part in sentence:
                if is_negated(sentence, part):
                    damage_dict[part] = "none"
                    continue

                # Find closest severity
                part_index = sentence.find(part)
                closest_sev = None
                min_distance = float('inf')

                for sev in SEVERITY_VARIANTS:
                    sev_index = sentence.find(sev)
                    if sev_index != -1:
                        distance = abs(sev_index - part_index)
                        if distance < min_distance:
                            min_distance = distance
                            closest_sev = sev

                normalized_sev = normalize_severity(closest_sev)

                # Update with highest severity if multiple mentions
                if part in damage_dict:
                    if SEVERITY_RANK.get(normalized_sev, 0) > SEVERITY_RANK.get(damage_dict[part], 0):
                        damage_dict[part] = normalized_sev
                else:
                    damage_dict[part] = normalized_sev

    return damage_dict
