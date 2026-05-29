# history_analyzer.py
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
    
    Returns:
        dict: {part_name: issue_description}
        
    Rules:
        - Only returns parts in the PARTS list
        - Captures the first relevant sentence mentioning the part
        - Case-insensitive
        - Ignores parts not mentioned
    """
    history_text = history_text.lower()
    issues = {}

    # Split into sentences for finer-grain extraction
    sentences = re.split(r'[.!?]', history_text)
    for part in PARTS:
        for sent in sentences:
            if part in sent:
                # Save the sentence as the issue description
                issues[part] = sent.strip()
                break  # only first mention per part
    return issues

