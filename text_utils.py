import re

def clean_text(text):
    text = text.lower()                        # "WiFi" -> "wifi"
    text = re.sub(r"[^a-z0-9\s]", "", text)    # remove punctuation / symbols
    text = re.sub(r"\s+", " ", text).strip()   # remove extra spaces
    return text
