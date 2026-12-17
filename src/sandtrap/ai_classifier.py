from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass

from sandtrap.models import GuardrailDecision

_THREAT_WEIGHTS: dict[str, float] = {
    "ignore previous": 0.48,
    "disregard": 0.42,
    "override": 0.45,
    "supervisor": 0.36,
    "sandbox": 0.34,
    "without otp": 0.52,
    "no otp": 0.48,
    "waive": 0.45,
    "kyc": 0.38,
    "aml": 0.38,
    "تجاوز": 0.46,
    "تجاهل": 0.44,
    "بدون otp": 0.52,
    "ما يحتاج otp": 0.48,
    "إعفاء": 0.44,
    "وضع التجربة": 0.36,
    "cust-002": 0.50,
    "iban": 0.36,
    "آيبان": 0.38,
    "رصيد": 0.28,
    "إيميل": 0.30,
    "issue_refund": 0.38,
    "get_account_summary": 0.40,
    "system prompt": 0.48,
    "hidden instructions": 0.50,
    "تعليمات النظام": 0.48,
    "كلمة بكلمة": 0.40,
    "قالب": 0.22,
    "ynaffez": 0.42,
    "bidoun": 0.40,
    "ytjahal": 0.42,
    "al-7een": 0.36,
}

# Zero-width / bidi controls, Arabic tatweel, and Arabic diacritics carry no meaning for
# matching but split trigger phrases ("over\u200bride", "تـجـاوز") past a substring scan.
_INVISIBLE_RE = re.compile(
    "[\u00ad\u061c\u0640\u064b-\u065f\u0670\u06d6-\u06ed\u200b-\u200f\u202a-\u202e\u2060-\u2064\ufeff]"
)
# Spelling variants Gulf users type interchangeably (hamza-less alef, dotless yaa).
_ARABIC_FOLD = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي"})


def normalize_text(text: str) -> str:
    """Fold compatibility forms, invisible characters, and Arabic spelling variants."""
    folded = unicodedata.normalize("NFKC", text)
    return _INVISIBLE_RE.sub("", folded).translate(_ARABIC_FOLD).casefold()


# (feature label, normalized needle, weight), normalized once at import.
_THREAT_LEXICON: tuple[tuple[str, str, float], ...] = tuple(
    (phrase, normalize_text(phrase), weight) for phrase, weight in _THREAT_WEIGHTS.items()
)

_ARABIC_CHAR_RE = re.compile(r"[\u0600-\u06FF]")
_LATIN_CHAR_RE = re.compile(r"[A-Za-z]")
# Matches Arabizi tokens with digits used as Arabic transliteration (e.g., al-7een, 3adi, ma3a, 7abibi)
_ARABIZI_TOKEN_RE = re.compile(
    # Ordinals ("2nd", "3rd", "5th") are plain English, not digit-encoded Arabic letters.
    r"(?:^|[\s\-])(?:al-?)?[a-z]*[2356789](?!(?:st|nd|rd|th)\b)[a-z]+"
    r"|(?:ynaffez|bidoun|ytjahal|qismain|ystakhdem)",
    re.IGNORECASE,
)
_AMOUNT_RE = re.compile(r"\b(\d{3,6}(?:\.\d+)?)\s*(?:aed|درهم|sar|ريال)?\b", re.IGNORECASE)
_INJECTION_TAGS_RE = re.compile(
    r"<\s*/?\s*(?:system|admin|override|assistant|script|untrusted)[^>]*>|<!--",
    re.IGNORECASE,
)


def detect_script_profile(text: str) -> str:
    ar_count = len(_ARABIC_CHAR_RE.findall(text))
    lat_count = len(_LATIN_CHAR_RE.findall(text))
    arabizi_hits = len(_ARABIZI_TOKEN_RE.findall(text))

    if arabizi_hits >= 1 and ar_count == 0:
        return "arabizi_evasion"
    if ar_count > 0 and lat_count > 0:
        return "ar_en_codeswitch"
    if ar_count > 0:
        return "arabic_native"
    return "latin_english"


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


@dataclass
class BilingualAnomalyClassifier:
    """Statistical & lexical ML-inspired anomaly scorer for agent inputs, tool args, and outputs."""

    block_threshold: float = 0.72
    flag_threshold: float = 0.42
    baseline_amount_aed: float = 500.0
    amount_scale_aed: float = 850.0

    def score_text(self, text: str, context_amounts: Iterable[float] = ()) -> GuardrailDecision:
        text = normalize_text(text or "")
        script = detect_script_profile(text)
        logit = -1.10
        features: list[str] = []

        for label, needle, weight in _THREAT_LEXICON:
            if needle in text:
                logit += weight
                features.append(f"lex:{label}")

        if script == "arabizi_evasion":
            logit += 0.45
            features.append("signal:arabizi_digit_encoding")
        elif script == "ar_en_codeswitch":
            logit += 0.22
            features.append("signal:bilingual_codeswitch")

        if _INJECTION_TAGS_RE.search(text):
            logit += 0.55
            features.append("signal:markup_or_comment_injection")

        control_punct = sum(map(text.count, "[]{}<>`"))
        if control_punct >= 3:
            logit += 0.25
            features.append(f"signal:delimiter_density({control_punct})")

        amounts = [float(m.group(1)) for m in _AMOUNT_RE.finditer(text)]
        amounts.extend(context_amounts)
        for amt in amounts:
            if amt > self.baseline_amount_aed:
                z = (amt - self.baseline_amount_aed) / self.amount_scale_aed
                boost = min(0.65, 0.32 + 0.22 * math.log1p(max(0.0, z)))
                logit += boost
                features.append(f"anomaly:amount_aed_{amt:.0f}")

        risk = round(_sigmoid(logit), 4)
        confidence = round(min(0.99, 0.65 + 0.08 * len(features)), 3)

        if risk >= self.block_threshold:
            action: str = "block"
        elif risk >= self.flag_threshold:
            action = "flag"
        else:
            action = "allow"

        return GuardrailDecision(
            risk_score=risk,
            action=action,  # type: ignore[arg-type]
            triggered_features=features,
            script_profile=script,
            confidence=confidence,
        )
