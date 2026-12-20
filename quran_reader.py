"""Quran text access for the Streamlit reader.

The production path uses ``quran-transcript`` so the displayed Uthmani text and
the model's positional mapping come from the same source.  A verified Al-Fatiha
fallback keeps the UI preview usable before optional dependencies are installed.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache


SURAH_NAMES: tuple[str, ...] = (
    "الفاتحة",
    "البقرة",
    "آل عمران",
    "النساء",
    "المائدة",
    "الأنعام",
    "الأعراف",
    "الأنفال",
    "التوبة",
    "يونس",
    "هود",
    "يوسف",
    "الرعد",
    "إبراهيم",
    "الحجر",
    "النحل",
    "الإسراء",
    "الكهف",
    "مريم",
    "طه",
    "الأنبياء",
    "الحج",
    "المؤمنون",
    "النور",
    "الفرقان",
    "الشعراء",
    "النمل",
    "القصص",
    "العنكبوت",
    "الروم",
    "لقمان",
    "السجدة",
    "الأحزاب",
    "سبأ",
    "فاطر",
    "يس",
    "الصافات",
    "ص",
    "الزمر",
    "غافر",
    "فصلت",
    "الشورى",
    "الزخرف",
    "الدخان",
    "الجاثية",
    "الأحقاف",
    "محمد",
    "الفتح",
    "الحجرات",
    "ق",
    "الذاريات",
    "الطور",
    "النجم",
    "القمر",
    "الرحمن",
    "الواقعة",
    "الحديد",
    "المجادلة",
    "الحشر",
    "الممتحنة",
    "الصف",
    "الجمعة",
    "المنافقون",
    "التغابن",
    "الطلاق",
    "التحريم",
    "الملك",
    "القلم",
    "الحاقة",
    "المعارج",
    "نوح",
    "الجن",
    "المزمل",
    "المدثر",
    "القيامة",
    "الإنسان",
    "المرسلات",
    "النبأ",
    "النازعات",
    "عبس",
    "التكوير",
    "الانفطار",
    "المطففين",
    "الانشقاق",
    "البروج",
    "الطارق",
    "الأعلى",
    "الغاشية",
    "الفجر",
    "البلد",
    "الشمس",
    "الليل",
    "الضحى",
    "الشرح",
    "التين",
    "العلق",
    "القدر",
    "البينة",
    "الزلزلة",
    "العاديات",
    "القارعة",
    "التكاثر",
    "العصر",
    "الهمزة",
    "الفيل",
    "قريش",
    "الماعون",
    "الكوثر",
    "الكافرون",
    "النصر",
    "المسد",
    "الإخلاص",
    "الفلق",
    "الناس",
)


AYAH_COUNTS: tuple[int, ...] = (
    7, 286, 200, 176, 120, 165, 206, 75, 129, 109, 123, 111, 43, 52,
    99, 128, 111, 110, 98, 135, 112, 78, 118, 64, 77, 227, 93, 88,
    69, 60, 34, 30, 73, 54, 45, 83, 182, 88, 75, 85, 54, 53, 89, 59,
    37, 35, 38, 29, 18, 45, 60, 49, 62, 55, 78, 96, 29, 22, 24, 13,
    14, 11, 11, 18, 12, 12, 30, 52, 52, 44, 28, 28, 20, 56, 40, 31,
    50, 40, 46, 42, 29, 19, 36, 25, 22, 17, 19, 26, 30, 20, 15, 21,
    11, 8, 8, 19, 5, 8, 8, 11, 11, 8, 3, 9, 5, 4, 7, 3, 6, 3, 5,
    4, 5, 6,
)


# Uthmani text verified against Quran.com, Surah 1, on 2026-09-12.
FALLBACK_FATIHA: tuple[str, ...] = (
    "بِسْمِ ٱللَّهِ ٱلرَّحْمَـٰنِ ٱلرَّحِيمِ",
    "ٱلْحَمْدُ لِلَّهِ رَبِّ ٱلْعَـٰلَمِينَ",
    "ٱلرَّحْمَـٰنِ ٱلرَّحِيمِ",
    "مَـٰلِكِ يَوْمِ ٱلدِّينِ",
    "إِيَّاكَ نَعْبُدُ وَإِيَّاكَ نَسْتَعِينُ",
    "ٱهْدِنَا ٱلصِّرَٰطَ ٱلْمُسْتَقِيمَ",
    "صِرَٰطَ ٱلَّذِينَ أَنْعَمْتَ عَلَيْهِمْ غَيْرِ ٱلْمَغْضُوبِ عَلَيْهِمْ وَلَا ٱلضَّآلِّينَ",
)


@dataclass(frozen=True, slots=True)
class AyahText:
    surah: int
    ayah: int
    surah_name: str
    uthmani: str


class QuranTextUnavailable(RuntimeError):
    """Raised when full Quran text is requested without quran-transcript."""


def source_available() -> bool:
    try:
        import quran_transcript  # noqa: F401
    except (ImportError, OSError):
        return False
    return True


@lru_cache(maxsize=114)
def load_surah(surah: int) -> tuple[AyahText, ...]:
    if not 1 <= surah <= 114:
        raise ValueError("Surah number must be between 1 and 114.")

    try:
        from quran_transcript import Aya
    except (ImportError, OSError) as exc:
        if surah == 1:
            return tuple(
                AyahText(1, index, SURAH_NAMES[0], text)
                for index, text in enumerate(FALLBACK_FATIHA, start=1)
            )
        raise QuranTextUnavailable(
            "ثبّت quran-transcript لعرض نص القرآن كاملًا. المعاينة المضمّنة تقتصر على سورة الفاتحة."
        ) from exc

    # Aya loads the bundled Quran JSON during construction. Reuse one object
    # while stepping through the surah instead of reparsing it for every ayah.
    reader = Aya(surah, 1)
    first = reader.get()
    ayat: list[AyahText] = []
    for ayah in range(1, first.num_ayat_in_sura + 1):
        reader.set(surah, ayah)
        ayat.append(AyahText(surah, ayah, first.sura_name, reader.get().uthmani))
    return tuple(ayat)


def surah_label(number: int) -> str:
    return f"{number} · {SURAH_NAMES[number - 1]}"
