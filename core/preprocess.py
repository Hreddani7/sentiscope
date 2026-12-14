"""Language detection and lightweight English/Arabic text normalization."""
from __future__ import annotations

import html
import re
import unicodedata
from typing import Literal

Language = Literal["en", "ar", "mixed", "unknown"]
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
HTML_RE = re.compile(r"<[^>]+>")
ARABIC_RE = re.compile(r"[\u0600-\u06ff\u0750-\u077f\u08a0-\u08ff]")


def detect_language(text: str) -> Language:
    """Detect English, Arabic, mixed, or unknown text using script and langdetect."""
    arabic = len(ARABIC_RE.findall(text))
    latin = len(re.findall(r"[A-Za-z]", text))
    if arabic and latin:
        return "mixed"
    if arabic:
        return "ar"
    if latin:
        try:
            from langdetect import detect
            code = detect(text)
            return "ar" if code == "ar" else "en" if code == "en" else "unknown"
        except Exception:
            return "en"
    return "unknown"


def normalize_arabic(text: str) -> str:
    """Remove Arabic diacritics/tatweel and normalize common letter variants."""
    text = URL_RE.sub(" ", html.unescape(text))
    text = HTML_RE.sub(" ", text)
    text = re.sub(r"[\u064b-\u065f\u0670\u06d6-\u06ed\u0640]", "", text)
    return text.translate(str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه"}))


def _lemmatize_english_token(token: str) -> str:
    """Apply small, dependency-free English morphology rules for classical models."""
    irregular = {"am": "be", "is": "be", "are": "be", "was": "be", "were": "be", "has": "have", "had": "have", "does": "do", "did": "do", "went": "go", "gone": "go", "better": "good", "best": "good"}
    if token in irregular:
        return irregular[token]
    if len(token) > 5 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 5 and token.endswith("ing"):
        base = token[:-3]
        if len(base) > 2 and base[-1] == base[-2]:
            base = base[:-1]
        return base + "e" if base.endswith(("mak", "tak", "giv", "lov", "us")) else base
    if len(token) > 4 and token.endswith("ed"):
        base = token[:-2]
        if len(base) > 2 and base[-1] == base[-2]:
            base = base[:-1]
        return base + "e" if base.endswith(("lik", "lov", "us", "mov")) else base
    if len(token) > 4 and token.endswith("es") and token[:-2].endswith(("s", "x", "z", "ch", "sh")):
        return token[:-2]
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def clean_english(text: str, *, minimal: bool = False) -> str:
    """Clean English input and lemmatize classical-model tokens."""
    text = HTML_RE.sub(" ", html.unescape(text))
    text = URL_RE.sub(" ", text)
    if minimal:
        return re.sub(r"\s+", " ", text).strip()
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"[^\w\s'’-]", " ", text)
    tokens = re.findall(r"[a-z]+(?:['’][a-z]+)?|\d+|[\u0600-\u06ff]+", text)
    return " ".join(_lemmatize_english_token(token) if token.isascii() and token.isalpha() else token for token in tokens)


def preprocess(text: str, language: str, family: str) -> str:
    """Apply language and model-family-specific text preparation."""
    minimal = family == "transformer"
    if language == "ar":
        return normalize_arabic(text)
    if language == "en":
        return clean_english(text, minimal=minimal)
    return clean_english(normalize_arabic(text), minimal=minimal)


def words(text: str, language: str) -> list[str]:
    """Tokenize English or Arabic without requiring language-specific packages."""
    cleaned = normalize_arabic(text) if language == "ar" else clean_english(text)
    tokens = re.findall(r"[\u0600-\u06ff]+|[a-zA-Z][a-zA-Z'’-]*", cleaned.lower())
    stop_en = {"the", "and", "for", "with", "this", "that", "was", "were", "are", "but", "very", "not", "have", "has", "had", "from", "you", "your", "they", "its", "it", "is", "to", "of", "in", "on", "a", "an", "i"}
    stop_ar = {"هذا", "هذه", "كان", "كانت", "على", "في", "من", "مع", "لكن", "جدا", "الى", "عن", "هو", "هي", "الذي", "التي"}
    stop = stop_ar if language == "ar" else stop_en
    return [token for token in tokens if len(token) > 1 and token not in stop]
