import re

# -------------------------------
# Number mappings
# -------------------------------
SIMPLE_NUMBERS = {
    'शून्य': 0, 'एक': 1, 'दो': 2, 'तीन': 3, 'चार': 4,
    'पांच': 5, 'छह': 6, 'सात': 7, 'आठ': 8, 'नौ': 9,
    'दस': 10, 'ग्यारह': 11, 'बारह': 12, 'तेरह': 13,
    'चौदह': 14, 'पंद्रह': 15, 'सोलह': 16, 'सत्रह': 17,
    'अठारह': 18, 'उन्नीस': 19, 'बीस': 20,
    'पच्चीस': 25, 'तीस': 30, 'चालीस': 40,
    'पचास': 50, 'साठ': 60, 'सत्तर': 70,
    'अस्सी': 80, 'नब्बे': 90,
    'चौवन': 54
}

SCALE = {
    'सौ': 100,
    'हज़ार': 1000,
    'हजार': 1000,
    'हज़ारों': 1000
}

# Idiomatic expressions (DO NOT convert)
IDIOMS = {
    "दो चार",
    "एक दो",
    "दो चार बातें",
    "एक दो दिन"
}

# English words (in Devanagari)
ENGLISH_WORDS = [
    'इंटरव्यू', 'जॉब', 'कंप्यूटर', 'कंप्यटू', 'प्रॉब्लम',
    'फोन', 'इंटरनेट', 'सिस्टम', 'मिटिंग',
    'प्रेजेंटेशन', 'फाइल', 'डाउनलोड', 'अपलोड', 'माइक्रोफोन'
]

# -------------------------------
# Convert phrase → number
# -------------------------------
def _phrase_to_number(tokens):
    total = 0
    current = 0

    for token in tokens:
        if token in SIMPLE_NUMBERS:
            value = SIMPLE_NUMBERS[token]

            if value >= 100:
                if current == 0:
                    current = 1
                current *= value
            else:
                current += value

        elif token in SCALE:
            scale_value = SCALE[token]
            if current == 0:
                current = 1
            current *= scale_value

        else:
            return None

    total += current
    return total if total != 0 else None


# -------------------------------
# Normalize Hindi numbers
# -------------------------------
def normalize_numbers(text: str) -> str:
    words = text.split()
    normalized = []
    buffer = []

    i = 0
    while i < len(words):
        w = words[i]
        cleaned = re.sub(r'[।,!?]$', '', w)

        # ---------------------------
        # Handle idioms (skip BOTH words)
        # ---------------------------
        if i < len(words) - 1:
            pair = f"{cleaned} {words[i+1]}"
            if pair in IDIOMS:
                normalized.append(cleaned)
                normalized.append(words[i+1])
                i += 2
                continue

        # ---------------------------
        # Collect number tokens
        # ---------------------------
        if cleaned in SIMPLE_NUMBERS or cleaned in SCALE:
            buffer.append(cleaned)
            i += 1
            continue

        # ---------------------------
        # Flush buffer
        # ---------------------------
        if buffer:
            converted = _phrase_to_number(buffer)

            # Fix: don't convert trailing "दो"
            if len(buffer) == 1 and buffer[0] == "दो" and i >= len(words):
                normalized.extend(buffer)

            elif converted is not None:
                normalized.append(str(converted))

            else:
                normalized.extend(buffer)

            buffer = []

        normalized.append(w)
        i += 1

    # ---------------------------
    # Flush remaining buffer
    # ---------------------------
    if buffer:
        converted = _phrase_to_number(buffer)

        # Handle last "दो"
        if len(buffer) == 1 and buffer[0] == "दो":
            normalized.extend(buffer)
        elif converted is not None:
            normalized.append(str(converted))
        else:
            normalized.extend(buffer)

    return " ".join(normalized)


# -------------------------------
# Detect English words
# -------------------------------
def detect_english_words(text: str) -> str:
    def replace_word(match):
        return f"[EN]{match.group(0)}[/EN]"

    for word in ENGLISH_WORDS:
        pattern = re.compile(
            rf'(?<!\w){re.escape(word)}(?!\w)',
            flags=re.IGNORECASE
        )
        text = pattern.sub(replace_word, text)

    return text


# -------------------------------
# Full cleaning pipeline
# -------------------------------
def clean_text(text: str) -> str:
    text = normalize_numbers(text)
    text = detect_english_words(text)
    return text