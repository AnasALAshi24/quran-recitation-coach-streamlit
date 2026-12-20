"""Arabic-first Mushaf reader and Quran Muaalem feedback client."""

from __future__ import annotations

from html import escape
from pathlib import Path

import streamlit as st

from audio_quality import AudioQuality, inspect_audio
from multi_ayah import MultiAyahError, segment_audio
from muaalem_client import (
    MoshafConfig,
    MuaalemClientError,
)
from cloud_model import analyze_recitation
from quran_coach import (
    AnalysisResult,
    count_by_type,
    demo_result,
    normalize_analysis,
    render_annotated_uthmani,
    summarize_error,
    text_for_error,
)
from quran_reader import (
    AYAH_COUNTS,
    QuranTextUnavailable,
    SURAH_NAMES,
    load_surah,
    source_available,
    surah_label,
)


APP_DIR = Path(__file__).resolve().parent
DEFAULT_ERROR_RATIO = 0.30


st.set_page_config(
    page_title="معلّم التلاوة",
    page_icon="۞",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.html(APP_DIR / "styles.css")


def initialize_state() -> None:
    st.session_state.setdefault("selected_surah", 1)
    st.session_state.setdefault("selected_ayah", 1)
    st.session_state.setdefault("analysis", None)
    st.session_state.setdefault("analysis_selection", None)
    st.session_state.setdefault("audio_source", "تسجيل مباشر")
    st.session_state.setdefault("multi_analysis", [])


def arabic_number(value: int) -> str:
    digits = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")
    return str(value).translate(digits)


def reset_ayah() -> None:
    st.session_state["selected_ayah"] = 1


def previous_ayah() -> None:
    surah = int(st.session_state["selected_surah"])
    ayah = int(st.session_state["selected_ayah"])
    if ayah > 1:
        st.session_state["selected_ayah"] = ayah - 1
    elif surah > 1:
        st.session_state["selected_surah"] = surah - 1
        st.session_state["selected_ayah"] = AYAH_COUNTS[surah - 2]


def next_ayah() -> None:
    surah = int(st.session_state["selected_surah"])
    ayah = int(st.session_state["selected_ayah"])
    if ayah < AYAH_COUNTS[surah - 1]:
        st.session_state["selected_ayah"] = ayah + 1
    elif surah < 114:
        st.session_state["selected_surah"] = surah + 1
        st.session_state["selected_ayah"] = 1


@st.cache_data(max_entries=8, show_spinner=False)
def cached_surah(surah: int):
    return load_surah(surah)


def visible_context(ayat, selected_ayah: int, radius: int = 2):
    """Keep long surahs readable while short surahs retain a full-page feel."""

    if len(ayat) <= 12:
        return ayat, False, False
    start = max(0, selected_ayah - 1 - radius)
    end = min(len(ayat), selected_ayah + radius)
    return ayat[start:end], start > 0, end < len(ayat)


def render_mushaf(ayat, selected_ayah: int) -> None:
    visible, omitted_before, omitted_after = visible_context(ayat, selected_ayah)
    fragments: list[str] = []
    if omitted_before:
        fragments.append('<span aria-hidden="true">…</span> ')
    for item in visible:
        selected_class = " is-selected" if item.ayah == selected_ayah else ""
        fragments.append(
            f'<span class="ayah{selected_class}" '
            f'data-verse-key="{item.surah}:{item.ayah}">'
            f'{escape(item.uthmani)} '
            f'<span class="ayah-marker" aria-label="الآية {item.ayah}">'
            f'﴿{arabic_number(item.ayah)}﴾</span></span> '
        )
    if omitted_after:
        fragments.append('<span aria-hidden="true">…</span>')

    surah_name = escape(SURAH_NAMES[ayat[0].surah - 1])
    st.html(
        '<main class="mushaf-wrap" dir="rtl" lang="ar" '
        'aria-label="صفحة المصحف">'
        '<article class="mushaf-page">'
        f'<header class="surah-cartouche">سورة {surah_name}</header>'
        f'<div class="mushaf-text">{"".join(fragments)}</div>'
        '<footer class="page-foot">رواية حفص عن عاصم · عرض قراءة متدفّق</footer>'
        '</article></main>'
    )


def format_bytes(size: int) -> str:
    if size < 1024:
        return f"{size} B"
    if size < 1024 * 1024:
        return f"{size / 1024:.0f} KB"
    return f"{size / (1024 * 1024):.1f} MB"


def render_audio_quality(quality: AudioQuality) -> None:
    with st.container(horizontal=True, horizontal_alignment="distribute"):
        st.metric(
            "المدة",
            f"{quality.duration_seconds:.1f} ث" if quality.duration_seconds is not None else "—",
            border=True,
        )
        st.metric(
            "العينة",
            f"{quality.sample_rate / 1000:g} kHz" if quality.sample_rate else "—",
            border=True,
        )
        st.metric("الحجم", format_bytes(quality.size_bytes), border=True)
    for message in quality.messages:
        if quality.blocking:
            st.warning(message, icon=":material/warning:")
        else:
            st.caption(f":material/graphic_eq: {message}")


CATEGORY_LABELS = {
    "normal": ("نطق / مخرج", "red"),
    "tashkeel": ("حركة", "violet"),
    "tajweed": ("تجويد", "orange"),
}

OPERATION_LABELS = {
    "replace": "استبدال",
    "delete": "صوت مفقود",
    "insert": "صوت زائد",
}


def render_feedback(result: AnalysisResult) -> None:
    if result.notice_ar:
        if result.is_demo:
            st.warning(result.notice_ar, icon=":material/science:")
        else:
            st.caption(result.notice_ar)

    if result.start and result.start.sura_idx and result.start.aya_idx:
        verse_key = f"{result.start.sura_idx}:{result.start.aya_idx}"
        st.caption(f":material/location_on: الموضع الذي تعرّف عليه النموذج: {verse_key}")

    if not result.uthmani_text:
        st.error("لم يُرجع الخادم نصًا عثمانيًا يمكن ربط الملاحظات به.")
        return

    demo_badge = '<span class="demo-ribbon">مثال واجهة — ليس تحليلًا للصوت</span>' if result.is_demo else ""
    annotated = render_annotated_uthmani(result)
    st.html(
        '<section class="feedback-sheet" dir="rtl" lang="ar" '
        'aria-label="مواضع مراجعة التلاوة">'
        f'{demo_badge}<div class="annotated-uthmani">{annotated}</div>'
        '<div class="feedback-legend" aria-label="دليل العلامات">'
        '<span><i class="legend-swatch legend-normal"></i>نطق أو مخرج</span>'
        '<span><i class="legend-swatch legend-tashkeel"></i>حركة</span>'
        '<span><i class="legend-swatch legend-tajweed"></i>حكم تجويد</span>'
        '</div></section>'
    )

    counts = count_by_type(result)
    with st.container(horizontal=True, horizontal_alignment="distribute"):
        st.metric("مواضع للمراجعة", result.error_count, border=True)
        st.metric("النطق والحروف", counts.get("normal", 0), border=True)
        st.metric("الحركات", counts.get("tashkeel", 0), border=True)
        st.metric("التجويد", counts.get("tajweed", 0), border=True)

    if not result.errors:
        st.success(
            "لم يرصد النموذج اختلافًا في هذا المقطع. النتيجة آلية؛ راجع معلّمًا متقنًا عند الشك.",
            icon=":material/check_circle:",
        )
        return

    st.subheader("الملاحظات التفصيلية")
    for index, error in enumerate(result.errors, start=1):
        label, badge_color = CATEGORY_LABELS.get(error.error_type, ("يحتاج مراجعة", "gray"))
        visible = text_for_error(error, result.uthmani_text) or "موضع بين الحروف"
        with st.container(border=True):
            with st.container(horizontal=True, vertical_alignment="center"):
                st.badge(label, color=badge_color)
                operation = OPERATION_LABELS.get(error.speech_error_type)
                if operation:
                    st.badge(operation, color="gray")
                st.markdown(f"**{index}. {escape(visible)}**")
            st.write(summarize_error(error, result.uthmani_text))
            if error.expected_ph or error.predicted_ph:
                expected = error.expected_ph or "—"
                predicted = error.predicted_ph or "—"
                with st.container(horizontal=True, horizontal_alignment="distribute"):
                    st.markdown(f"**المتوقّع:** <bdi>{escape(expected)}</bdi>", unsafe_allow_html=True)
                    st.markdown(f"**المُلتقط:** <bdi>{escape(predicted)}</bdi>", unsafe_allow_html=True)
            if error.rules:
                st.caption("الحكم: " + "، ".join(rule.display_name for rule in error.rules))
            st.caption("موضع الحرف في النص: " + f"{error.start}–{error.end}")

    with st.expander("الدليل الصوتي والفونيمات", icon=":material/hearing:"):
        st.caption(
            "الخادم الحالي يعيد موضع الحرف والفونيم، لكنه لا يعيد زمن بداية/نهاية الخطأ في التسجيل. "
            "لن يقدّر التطبيق توقيتًا وهميًا؛ يجب إضافة إطار CTC الزمني في الخادم."
        )
        st.code(
            "المتوقّع: " + (result.reference_phonemes or "غير متاح") + "\n"
            "المُلتقط: " + (result.predicted_phonemes or "غير متاح"),
            language=None,
        )


initialize_state()

st.html(
    '<section class="app-intro" dir="rtl" lang="ar">'
    '<h1>معلّم التلاوة</h1>'
    '<p>اختر آية البداية، ثم اقرأ آية واحدة أو عدة آيات متتالية، وسيُقسّم التسجيل تلقائيًا.</p>'
    '</section>'
)

with st.sidebar:
    st.subheader("موضع القراءة")
    selected_surah = st.selectbox(
        "السورة",
        options=range(1, 115),
        format_func=surah_label,
        key="selected_surah",
        on_change=reset_ayah,
    )
    max_ayah = AYAH_COUNTS[selected_surah - 1]
    if int(st.session_state.get("selected_ayah", 1)) > max_ayah:
        st.session_state["selected_ayah"] = 1
    selected_ayah = st.selectbox(
        "الآية",
        options=range(1, max_ayah + 1),
        format_func=lambda value: f"الآية {arabic_number(value)}",
        key="selected_ayah",
    )
    st.badge("حفص عن عاصم", icon=":material/menu_book:", color="green")
    st.caption("المصحف: نص عثماني من quran-transcript")

    with st.expander("إعداد خادم التحليل", icon=":material/settings:"):
        error_ratio = DEFAULT_ERROR_RATIO
        st.caption("مطابقة الموضع القرآني تعمل تلقائيًا في الخلفية.")
        recitation_speed = st.selectbox(
            "سرعة التلاوة المرجعية",
            options=["murattal", "above_murattal", "mujawad", "hadr"],
            format_func=lambda value: {
                "murattal": "مرتل",
                "above_murattal": "فويق المرتل",
                "mujawad": "مجود",
                "hadr": "حدر",
            }[value],
            index=0,
        )
        madd_monfasel_len = st.selectbox("المد المنفصل", [2, 3, 4, 5], index=2)
        madd_mottasel_len = st.selectbox("المد المتصل", [4, 5, 6], index=0)
        madd_aared_len = st.selectbox("المد العارض للسكون", [2, 4, 6], index=1)
        moshaf = MoshafConfig(recitation_speed=recitation_speed,
                              madd_monfasel_len=madd_monfasel_len,
                              madd_mottasel_len=madd_mottasel_len,
                              madd_aared_len=madd_aared_len)

    st.caption(
        "تنبيه: التقييم آلي وتعليمي، وقد يخطئ بسبب اللهجة أو الميكروفون أو الضوضاء. "
        "لا يغني عن التلقي من معلّم متقن."
    )

try:
    ayat = cached_surah(selected_surah)
except QuranTextUnavailable as exc:
    st.error(str(exc))
    st.stop()

render_mushaf(ayat, selected_ayah)

with st.container(horizontal=True, horizontal_alignment="distribute"):
    st.button(
        "الآية السابقة",
        icon=":material/arrow_forward:",
        on_click=previous_ayah,
        disabled=selected_surah == 1 and selected_ayah == 1,
    )
    st.caption(f"سورة {SURAH_NAMES[selected_surah - 1]} · {selected_surah}:{selected_ayah}")
    st.button(
        "الآية التالية",
        icon=":material/arrow_back:",
        on_click=next_ayah,
        disabled=selected_surah == 114 and selected_ayah == AYAH_COUNTS[-1],
    )

selected_text = ayat[selected_ayah - 1].uthmani

st.subheader("سجّل تلاوتك")
multi_mode = st.toggle(
    "قراءة عدة آيات متتالية",
    value=True,
    help="ابدأ من الآية المحددة، ثم تابع القراءة. سيكتشف التطبيق مواضع الوقف ويحلل المقاطع بالترتيب.",
)
st.caption(
    "ابدأ من الآية المحددة. يمكنك قراءة آية واحدة أو متابعة عدة آيات متتالية، "
    "ويُفضّل الوقف الطبيعي عند رؤوس الآيات أو مواضع الوقف."
)
st.caption(
    "اقرأ الآية المحددة فقط، في مكان هادئ، ومن غير مؤثرات أو تغيير سرعة. "
    "للتلاوة الطويلة استخدم مقسّم الوقف الاختياري المبني على بيانات obadx/recitation-segmentation قبل إرسال المقاطع للنموذج."
)
audio_source = st.segmented_control(
    "مصدر الصوت",
    ["تسجيل مباشر", "رفع ملف"],
    key="audio_source",
    selection_mode="single",
)

if audio_source == "رفع ملف":
    audio_file = st.file_uploader(
        "ارفع تسجيل تلاوة",
        type=["wav", "flac", "mp3", "m4a", "ogg", "opus", "aac"],
        help="يمكن أن يحتوي التسجيل على عدة آيات. WAV أو FLAC أفضل للتشخيص الدقيق.",
    )
else:
    audio_file = st.audio_input(
        "اضغط الميكروفون ثم ابدأ من الآية المحددة",
        sample_rate=16_000,
        key="recitation_audio",
        help="يُسجل الصوت عند 16 kHz المناسب للتعرف على الكلام.",
    )

audio_bytes: bytes | None = None
audio_quality: AudioQuality | None = None
if audio_file is not None:
    audio_bytes = audio_file.getvalue()
    content_type = getattr(audio_file, "type", None) or "audio/wav"
    st.audio(audio_bytes, format=content_type)
    audio_quality = inspect_audio(audio_bytes, content_type)
    render_audio_quality(audio_quality)

with st.container(horizontal=True, horizontal_alignment="right"):
    run_demo = st.button(
        "عرض مثال للنتيجة",
        icon=":material/science:",
        help="ينشئ ملاحظات ثابتة لا تعتمد على الصوت، لاختبار شكل الواجهة.",
    )
    run_analysis = st.button(
        "حلّل التلاوة",
        type="primary",
        icon=":material/graphic_eq:",
        disabled=audio_bytes is None,
    )

if run_demo:
    st.session_state["analysis"] = demo_result(selected_text)
    st.session_state["analysis_selection"] = (selected_surah, selected_ayah)

if run_analysis and audio_bytes is not None:
    duration = audio_quality.duration_seconds if audio_quality else None
    if audio_quality and audio_quality.blocking:
        st.error("أعد التسجيل بعد معالجة ملاحظات جودة الصوت أولًا.")
    elif not multi_mode and duration is not None and duration > 15:
        st.error("في وضع الآية الواحدة اجعل التسجيل 15 ثانية أو أقل، أو فعّل قراءة عدة آيات.")
    else:
        result_slot = st.container()
        if multi_mode:
            try:
                with result_slot, st.spinner("يكتشف الوقفات ويقسّم التلاوة الطويلة…"):
                    segments = segment_audio(
                        audio_bytes,
                        filename=getattr(audio_file, "name", "recitation.wav"),
                    )
            except MultiAyahError as exc:
                result_slot.error(str(exc), icon=":material/error:")
            else:
                analyses = []
                progress = st.progress(0.0)
                for position, segment in enumerate(segments, start=1):
                    try:
                        payload = analyze_recitation(
                            moshaf=moshaf,
                            filename=f"segment_{segment.index:03d}.wav",
                            audio_bytes=segment.audio_bytes,
                            content_type="audio/wav",
                            error_ratio=DEFAULT_ERROR_RATIO,
                        )
                        result = normalize_analysis(payload)
                        analyses.append(
                            {
                                "result": result,
                                "error": None,
                                "index": segment.index,
                                "start": segment.start,
                                "end": segment.end,
                            }
                        )
                    except (MuaalemClientError, ValueError, TypeError) as exc:
                        analyses.append(
                            {
                                "result": None,
                                "error": str(exc),
                                "index": segment.index,
                                "start": segment.start,
                                "end": segment.end,
                            }
                        )
                    progress.progress(position / len(segments))
                progress.empty()
                st.session_state["multi_analysis"] = analyses
                st.session_state["analysis"] = None
                st.session_state["analysis_selection"] = (selected_surah, selected_ayah)
        else:
            try:
                with result_slot, st.spinner("يحلّل الحروف والحركات وأحكام التجويد…"):
                    payload = analyze_recitation(
                        moshaf=moshaf,
                        filename=getattr(audio_file, "name", "recitation.wav"),
                        audio_bytes=audio_bytes,
                        content_type=getattr(audio_file, "type", "audio/wav") or "audio/wav",
                        error_ratio=DEFAULT_ERROR_RATIO,
                    )
                    result = normalize_analysis(payload)
            except (MuaalemClientError, ValueError, TypeError) as exc:
                result_slot.error(str(exc), icon=":material/error:")
            else:
                st.session_state["analysis"] = result
                st.session_state["multi_analysis"] = []
                st.session_state["analysis_selection"] = (selected_surah, selected_ayah)

multi_analysis = st.session_state.get("multi_analysis") or []
if multi_analysis:
    st.subheader("مراجعة التلاوة المتعددة")
    st.caption(
        f"بدأت القراءة من {selected_surah}:{selected_ayah}. "
        f"تم اكتشاف {len(multi_analysis)} مقطع/موضع وقف في التسجيل."
    )
    valid_results = [item for item in multi_analysis if item.get("result") is not None]
    if valid_results:
        first_result = valid_results[0]["result"]
        if (
            first_result.start
            and first_result.start.sura_idx
            and first_result.start.aya_idx
            and (first_result.start.sura_idx, first_result.start.aya_idx)
            != (selected_surah, selected_ayah)
        ):
            st.warning(
                "أول موضع تعرّف عليه النموذج لا يطابق آية البداية المختارة. "
                "راجع بداية التسجيل أو أعد القراءة بوضوح.",
                icon=":material/warning:",
            )

    for item in multi_analysis:
        result = item.get("result")
        label = (
            f"المقطع {item['index']} · "
            f"{item['start']:.1f}–{item['end']:.1f} ث"
        )
        if result and result.start and result.start.sura_idx and result.start.aya_idx:
            label += f" · {result.start.sura_idx}:{result.start.aya_idx}"
        with st.expander(label, expanded=True):
            if item.get("error"):
                st.error(item["error"], icon=":material/error:")
            elif result is not None:
                render_feedback(result)

analysis = st.session_state.get("analysis")
analysis_selection = st.session_state.get("analysis_selection")
if isinstance(analysis, AnalysisResult):
    st.subheader("مراجعة التلاوة")
    if analysis_selection != (selected_surah, selected_ayah):
        old_surah, old_ayah = analysis_selection
        st.info(
            f"هذه النتيجة تخص {old_surah}:{old_ayah}. ارجع إلى تلك الآية أو سجّل الآية الحالية.",
            icon=":material/info:",
        )
    else:
        if (
            not analysis.is_demo
            and analysis.start
            and analysis.start.sura_idx
            and analysis.start.aya_idx
            and (analysis.start.sura_idx, analysis.start.aya_idx)
            != (selected_surah, selected_ayah)
        ):
            st.warning(
                "الموضع الذي تعرّف عليه النموذج لا يطابق الآية المختارة. "
                "لا تُعامل العلامات التالية كأخطاء مؤكدة؛ أعد المقطع بوضوح.",
                icon=":material/warning:",
            )
        render_feedback(analysis)

st.caption(
    "يُعرض النص القرآني كما هو؛ العلامات خطوط توضيحية منفصلة. "
    "النسخة الإنتاجية تحتاج مراجعة علماء وبيانات أخطاء حقيقية أوسع قبل الاعتماد."
)

