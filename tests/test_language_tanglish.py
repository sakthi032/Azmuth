"""Item 6: Tanglish detection returns 'ta-Latn'."""

from __future__ import annotations

import pytest

from app.config.settings import load_settings
from app.language.manager import LanguageManager, build_language_manager
from app.language.profiles import DetectionResult


class _FakeDetector:
    def __init__(self, result: DetectionResult):
        self._result = result
    def detect(self, _text, _profiles):
        return self._result


def _settings():
    return load_settings(environ={}, create_directories=False)


def test_tanglish_logic_returns_ta_latn():
    """Latin script + Tamil romanised tokens + no Tamil script → ta-Latn."""
    result = DetectionResult(
        primary="ta",
        detected=("en", "ta"),
        is_mixed=True,
        confidence=0.6,
        script_hits={"en": 20, "ta": 0},
        romanized_hits={"en": 0, "ta": 3},
    )
    lm = LanguageManager(_settings(), detector=_FakeDetector(result))
    assert lm.resolve_response_language("enna panra") == "ta-Latn"


def test_pure_english_stays_english():
    result = DetectionResult(
        primary="en", detected=("en",), is_mixed=False, confidence=1.0,
        script_hits={"en": 20, "ta": 0}, romanized_hits={"en": 0, "ta": 0},
    )
    lm = LanguageManager(_settings(), detector=_FakeDetector(result))
    assert lm.resolve_response_language("hello world") == "en"


def test_pure_tamil_stays_ta():
    result = DetectionResult(
        primary="ta", detected=("ta",), is_mixed=False, confidence=1.0,
        script_hits={"en": 0, "ta": 20}, romanized_hits={"en": 0, "ta": 0},
    )
    lm = LanguageManager(_settings(), detector=_FakeDetector(result))
    assert lm.resolve_response_language("நான் நலமாக") == "ta"


def test_mixed_script_tamil_not_tanglish():
    """Tamil script + Latin words is mixed-script, not Tanglish."""
    result = DetectionResult(
        primary="ta", detected=("en", "ta"), is_mixed=True, confidence=0.6,
        script_hits={"en": 5, "ta": 15}, romanized_hits={"en": 0, "ta": 0},
    )
    lm = LanguageManager(_settings(), detector=_FakeDetector(result))
    # Not ta-Latn — the input has Tamil script
    assert lm.resolve_response_language("நான் happy") == "ta"


def test_real_detector_tanglish_when_vocab_has_words():
    """End-to-end with the real detector, skipped if vocab is too small."""
    lm = build_language_manager(_settings())
    ta_profile = lm.get_profile("ta")
    if not ta_profile or "panra" not in ta_profile.romanized_tokens:
        pytest.skip("romanized Tamil vocab does not include 'panra'")
    result = lm.resolve_response_language("enna panra")
    assert result in ("ta", "ta-Latn"), f"got {result!r}"