"""Normalize Quran Muaalem results and render learner-facing exact-span feedback.

Quran Muaalem/quran-transcript uses Python-style half-open Uthmani spans.  This
module keeps canonical Quran text unchanged and overlays feedback spans only.
"""

from __future__ import annotations

from dataclasses import dataclass
from html import escape
from typing import Any, Iterable
import unicodedata


ERROR_PRIORITY = {"normal": 3, "tashkeel": 2, "tajweed": 1, "unknown": 0}


@dataclass(frozen=True, slots=True)
class QuranPosition:
    sura_idx: int | None = None
    aya_idx: int | None = None
    uthmani_word_idx: int | None = None
    uthmani_char_idx: int | None = None
    phonemes_idx: int | None = None


@dataclass(frozen=True, slots=True)
class TajweedRule:
    display_name: str
    english_name: str | None = None
    golden_len: int | None = None
    correctness_type: str | None = None
    tag: str | None = None


@dataclass(frozen=True, slots=True)
class RecitationError:
    start: int
    end: int
    ph_start: int | None
    ph_end: int | None
    error_type: str
    speech_error_type: str
    expected_ph: str
    predicted_ph: str
    expected_len: int | None = None
    predicted_len: int | None = None
    rules: tuple[TajweedRule, ...] = ()


@dataclass(frozen=True, slots=True)
class AnalysisResult:
    uthmani_text: str
    predicted_phonemes: str
    reference_phonemes: str
    errors: tuple[RecitationError, ...]
    start: QuranPosition | None = None
    end: QuranPosition | None = None
    notice_ar: str | None = None
    is_demo: bool = False

    @property
    def error_count(self) -> int:
        return len(self.errors)


def _int_or_none(value: Any) -> int | None:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _position(value: Any) -> QuranPosition | None:
    if not isinstance(value, dict):
        return None
    return QuranPosition(
        sura_idx=_int_or_none(value.get("sura_idx")),
        aya_idx=_int_or_none(value.get("aya_idx")),
        uthmani_word_idx=_int_or_none(value.get("uthmani_word_idx")),
        uthmani_char_idx=_int_or_none(value.get("uthmani_char_idx")),
        phonemes_idx=_int_or_none(value.get("phonemes_idx")),
    )


def _parse_rule(value: Any) -> TajweedRule | None:
    if not isinstance(value, dict):
        return None
    name = value.get("name")
    if isinstance(name, dict):
        ar = str(name.get("ar") or "").strip()
        en = str(name.get("en") or "").strip() or None
    else:
        ar = str(name or "").strip()
        en = None
    if not ar:
        ar = str(value.get("tag") or "حكم تجويد").strip()
    return TajweedRule(
        display_name=ar,
        english_name=en,
        golden_len=_int_or_none(value.get("golden_len")),
        correctness_type=str(value.get("correctness_type") or "").strip() or None,
        tag=str(value.get("tag") or "").strip() or None,
    )


def _collect_rules(raw: dict[str, Any]) -> tuple[TajweedRule, ...]:
    collected: list[TajweedRule] = []
    seen: set[tuple[Any, ...]] = set()
    for field in (
        "ref_tajweed_rules",
        "inserted_tajweed_rules",
        "replaced_tajweed_rules",
        "missing_tajweed_rules",
    ):
        values = raw.get(field) or []
        if not isinstance(values, list):
            continue
        for item in values:
            rule = _parse_rule(item)
            if not rule:
                continue
            key = (rule.display_name, rule.english_name, rule.golden_len, rule.tag)
            if key not in seen:
                seen.add(key)
                collected.append(rule)
    return tuple(collected)


def _parse_span(value: Any, text_len: int) -> tuple[int, int]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return 0, 0
    start = _int_or_none(value[0]) or 0
    end = _int_or_none(value[1]) or 0
    start = max(0, min(start, text_len))
    end = max(start, min(end, text_len))
    return start, end


def _parse_ph_span(value: Any) -> tuple[int | None, int | None]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return None, None
    return _int_or_none(value[0]), _int_or_none(value[1])


def _overlap(a: RecitationError, b: RecitationError) -> bool:
    if a.start == a.end or b.start == b.end:
        return a.start == b.start
    return max(a.start, b.start) < min(a.end, b.end)


def _suppress_cascade(errors: Iterable[RecitationError]) -> tuple[RecitationError, ...]:
    """Avoid turning one wrong base letter into several derived Tajweed cards."""

    deduped: list[RecitationError] = []
    seen: set[tuple[Any, ...]] = set()
    for err in errors:
        key = (
            err.start,
            err.end,
            err.error_type,
            err.speech_error_type,
            err.expected_ph,
            err.predicted_ph,
        )
        if key not in seen:
            seen.add(key)
            deduped.append(err)

    base_letter_errors = [
        e
        for e in deduped
        if e.error_type == "normal" and e.speech_error_type in {"replace", "delete"}
    ]
    filtered = [
        e
        for e in deduped
        if not (
            e.error_type == "tajweed"
            and any(_overlap(e, base) for base in base_letter_errors)
        )
    ]
    return tuple(
        sorted(filtered, key=lambda e: (e.start, e.end, -ERROR_PRIORITY.get(e.error_type, 0)))
    )


def normalize_analysis(payload: dict[str, Any]) -> AnalysisResult:
    if not isinstance(payload, dict):
        raise TypeError("Quran Muaalem payload must be a JSON object.")
    uthmani = str(payload.get("uthmani_text") or "")
    text_len = len(uthmani)
    parsed: list[RecitationError] = []
    raw_errors = payload.get("errors") or []
    if not isinstance(raw_errors, list):
        raise ValueError("حقل الأخطاء في استجابة النموذج غير صالح.")

    for raw in raw_errors:
        if not isinstance(raw, dict):
            continue
        start, end = _parse_span(raw.get("uthmani_pos"), text_len)
        ph_start, ph_end = _parse_ph_span(raw.get("ph_pos"))
        error_type = str(raw.get("error_type") or "unknown").lower()
        if error_type not in {"normal", "tashkeel", "tajweed"}:
            error_type = "unknown"
        speech_type = str(raw.get("speech_error_type") or "replace").lower()
        if speech_type not in {"insert", "delete", "replace"}:
            speech_type = "replace"
        predicted = raw.get("predicted_ph")
        if predicted is None:
            predicted = raw.get("preditected_ph")
        if predicted is None:
            predicted = raw.get("preditected_ph")
        parsed.append(
            RecitationError(
                start=start,
                end=end,
                ph_start=ph_start,
                ph_end=ph_end,
                error_type=error_type,
                speech_error_type=speech_type,
                expected_ph=str(raw.get("expected_ph") or ""),
                predicted_ph=str(predicted or ""),
                expected_len=_int_or_none(raw.get("expected_len")),
                predicted_len=_int_or_none(raw.get("predicted_len")),
                rules=_collect_rules(raw),
            )
        )

    return AnalysisResult(
        uthmani_text=uthmani,
        predicted_phonemes=str(payload.get("predicted_phonemes") or ""),
        reference_phonemes=str(payload.get("reference_phonemes") or ""),
        errors=_suppress_cascade(parsed),
        start=_position(payload.get("start")),
        end=_position(payload.get("end")),
    )


def _is_mark(ch: str) -> bool:
    return bool(ch) and unicodedata.category(ch).startswith("M")


def display_span(error: RecitationError, text: str) -> tuple[int, int]:
    """Expand a non-empty half-open span to a complete visible Arabic grapheme."""

    start, end = error.start, error.end
    if start == end:
        return start, end
    while start > 0 and start < len(text) and _is_mark(text[start]):
        start -= 1
    while end < len(text) and _is_mark(text[end]):
        end += 1
    return start, end


def text_for_error(error: RecitationError, uthmani_text: str) -> str:
    start, end = display_span(error, uthmani_text)
    if start == end:
        return ""
    return uthmani_text[start:end]


def count_by_type(result: AnalysisResult) -> dict[str, int]:
    counts = {"normal": 0, "tashkeel": 0, "tajweed": 0, "unknown": 0}
    for error in result.errors:
        counts[error.error_type] = counts.get(error.error_type, 0) + 1
    return counts


def summarize_error(error: RecitationError, uthmani_text: str) -> str:
    visible = text_for_error(error, uthmani_text) or "هذا الموضع"
    expected = error.expected_ph or "—"
    predicted = error.predicted_ph or "—"

    if error.error_type == "tajweed":
        rule = error.rules[0].display_name if error.rules else "حكم التجويد"
        if error.expected_len is not None and error.predicted_len is not None:
            return (
                f"{rule} عند «{visible}»: المطلوب تقريبًا {error.expected_len} حركات، "
                f"بينما التقط النموذج {error.predicted_len}. استمع ثم أعد الموضع وحده."
            )
        return f"راجع {rule} عند «{visible}». المتوقع صوتيًا {expected} والمُلتقط {predicted}."

    if error.error_type == "tashkeel":
        if error.speech_error_type == "delete":
            return f"الحركة أو الصوت القصير في «{visible}» لم يظهر بوضوح. المتوقع {expected}."
        return f"راجع حركة «{visible}»: المتوقع {expected}، والمُلتقط {predicted}."

    if error.speech_error_type == "delete":
        return f"يبدو أن صوتًا من «{visible}» سقط من القراءة. المتوقع {expected}."
    if error.speech_error_type == "insert":
        return f"رُصد صوت زائد قرب هذا الموضع: {predicted}. أعد الوصل من غير زيادة."
    return (
        f"راجع نطق «{visible}». الصوت المتوقع {expected}، بينما كان المُلتقط أقرب إلى {predicted}. "
        "استمع للحرف في كلمة صحيحة ثم أعد القراءة ببطء."
    )


def _tooltip(error: RecitationError, text: str) -> str:
    return summarize_error(error, text)


def render_annotated_uthmani(result: AnalysisResult) -> str:
    text = result.uthmani_text
    if not text:
        return ""

    labels: list[RecitationError | None] = [None] * len(text)
    insertions: dict[int, list[RecitationError]] = {}

    for error in result.errors:
        start, end = display_span(error, text)
        if start == end:
            insertions.setdefault(start, []).append(error)
            continue
        for index in range(start, min(end, len(text))):
            current = labels[index]
            if current is None or ERROR_PRIORITY.get(error.error_type, 0) > ERROR_PRIORITY.get(
                current.error_type, 0
            ):
                labels[index] = error

    out: list[str] = []
    index = 0
    while index <= len(text):
        for inserted in insertions.get(index, []):
            out.append(
                '<span class="recitation-error recitation-error--anchor" '
                f'title="{escape(_tooltip(inserted, text), quote=True)}" '
                'aria-label="صوت زائد هنا"></span>'
            )
        if index == len(text):
            break

        error = labels[index]
        if error is None:
            out.append(escape(text[index]))
            index += 1
            continue

        end = index + 1
        while end < len(text) and labels[end] is error:
            end += 1
        category = error.error_type if error.error_type in ERROR_PRIORITY else "unknown"
        out.append(
            f'<span class="recitation-error recitation-error--{category}" '
            f'title="{escape(_tooltip(error, text), quote=True)}">'
            f'{escape(text[index:end])}</span>'
        )
        index = end

    return "".join(out)


def demo_result(uthmani_text: str) -> AnalysisResult:
    """Static visual demo. It never claims to have analysed uploaded audio."""

    if not uthmani_text:
        return AnalysisResult("", "", "", (), notice_ar="لا يوجد نص للمعاينة.", is_demo=True)

    # Pick visible spans without assuming a particular ayah.
    first = next((i for i, ch in enumerate(uthmani_text) if ch.isalpha()), 0)
    second = min(len(uthmani_text), first + 1)
    taj_start = max(0, len(uthmani_text) - 2)
    errors = (
        RecitationError(
            start=first,
            end=second,
            ph_start=None,
            ph_end=None,
            error_type="normal",
            speech_error_type="replace",
            expected_ph="صوت الحرف الصحيح",
            predicted_ph="صوت قريب",
        ),
        RecitationError(
            start=taj_start,
            end=min(len(uthmani_text), taj_start + 1),
            ph_start=None,
            ph_end=None,
            error_type="tajweed",
            speech_error_type="replace",
            expected_ph="مد",
            predicted_ph="مد أقصر",
            expected_len=4,
            predicted_len=2,
            rules=(TajweedRule("مثال مد"),),
        ),
    )
    return AnalysisResult(
        uthmani_text=uthmani_text,
        predicted_phonemes="مثال واجهة",
        reference_phonemes="مثال واجهة",
        errors=errors,
        notice_ar="هذا مثال بصري ثابت فقط؛ لم يُحلَّل أي صوت.",
        is_demo=True,
    )
