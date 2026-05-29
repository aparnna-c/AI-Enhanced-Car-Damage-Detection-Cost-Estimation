import re

# List of all external and internal parts
PARTS = [
    "bonnet", "bumper", "dickey", "door", "fender", "light", "windshield",
    "engine", "gearbox", "radiator", "battery", "suspension",
    "airbags", "brakes", "transmission", "fuel pump", "alternator",
    "clutch", "axle", "coolant", "steering", "piston", "valve"
]

def extract_history_issues(history_text):
    """
    Parses vehicle history text and extracts issues per part.
    Returns: dict {part_name: [list of issue sentences]}
    """
    history_text = history_text.lower()
    issues = {part: [] for part in PARTS}
    
    # Split into sentences more robustly
    sentences = re.split(r'(?<=[.!?])\s+', history_text)
    
    for sent in sentences:
        for part in PARTS:
            # Use word boundaries to avoid false matches
            if re.search(rf'\b{part}\b', sent):
                issues[part].append(sent.strip())
    
    # Remove parts with no issues
    issues = {part: sents for part, sents in issues.items() if sents}
    return issues

