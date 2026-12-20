"""HTTP client for the open-source Quran Muaalem application server."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from urllib.parse import urljoin

import requests


MAX_AUDIO_BYTES = 10 * 1024 * 1024


class MuaalemClientError(RuntimeError):
    """Raised when the upstream Quran Muaalem API cannot serve the request."""


@dataclass(frozen=True, slots=True)
class HealthStatus:
    reachable: bool
    detail: str


@dataclass(frozen=True, slots=True)
class MoshafConfig:
    """Hafs settings exposed by Quran Muaalem's /correct-recitation endpoint."""

    rewaya: str = "hafs"
    recitation_speed: str = "murattal"
    madd_monfasel_len: int = 4
    madd_mottasel_len: int = 4
    madd_mottasel_waqf: int = 4
    madd_aared_len: int = 4

    def as_form(self) -> dict[str, str]:
        return {
            "rewaya": self.rewaya,
            "recitation_speed": self.recitation_speed,
            "madd_monfasel_len": str(self.madd_monfasel_len),
            "madd_mottasel_len": str(self.madd_mottasel_len),
            "madd_mottasel_waqf": str(self.madd_mottasel_waqf),
            "madd_aared_len": str(self.madd_aared_len),
        }


def _endpoint(base_url: str, path: str) -> str:
    cleaned = base_url.strip()

    if not cleaned:
        raise MuaalemClientError(
            "عنوان خادم التحليل غير محدد."
        )

    return urljoin(
        cleaned.rstrip("/") + "/",
        path.lstrip("/"),
    )


def check_health(
    base_url: str,
    timeout: float = 5.0,
) -> HealthStatus:
    try:
        response = requests.get(
            _endpoint(base_url, "health"),
            timeout=timeout,
        )

        response.raise_for_status()

    except (requests.RequestException, MuaalemClientError) as exc:
        return HealthStatus(
            False,
            str(exc),
        )

    try:
        payload: Any = response.json()
    except ValueError:
        payload = response.text.strip() or "تم الاتصال"

    return HealthStatus(
        True,
        str(payload),
    )


def analyze_recitation(
    base_url: str,
    *,
    filename: str,
    audio_bytes: bytes,
    content_type: str = "audio/wav",
    error_ratio: float = 0.1,
    moshaf: MoshafConfig | None = None,
    timeout: float | None = None,
) -> dict[str, Any]:

    if not audio_bytes:
        raise MuaalemClientError(
            "التسجيل فارغ."
        )

    if len(audio_bytes) > MAX_AUDIO_BYTES:
        raise MuaalemClientError(
            "حجم التسجيل أكبر من 10 ميغابايت. "
            "سجّل آية واحدة قصيرة."
        )

    if not 0 <= error_ratio <= 1:
        raise MuaalemClientError(
            "نسبة الخطأ يجب أن تكون بين 0 و1."
        )

    files = {
        "file": (
            filename or "recitation.wav",
            audio_bytes,
            content_type,
        )
    }

    data = {
        "error_ratio": f"{error_ratio:.3f}"
    }

    data.update(
        (moshaf or MoshafConfig()).as_form()
    )

    try:
        response = requests.post(
            _endpoint(
                base_url,
                "correct-recitation",
            ),
            data=data,
            files=files,

            # 5 seconds to establish connection.
            # No read timeout for CPU inference.
            timeout=(5.0, timeout),
        )

        if response.status_code == 404:

            try:
                payload = response.json()
            except ValueError:
                payload = {}

            message = (
                payload.get("message")
                if isinstance(payload, dict)
                else None
            )

            raise MuaalemClientError(
                "لم يستطع النموذج مطابقة التسجيل "
                "بموضع قرآني واضح. "
                +
                (
                    str(message)
                    if message
                    else
                    "أعد القراءة بهدوء أو زد مرونة المطابقة قليلًا."
                )
            )

        response.raise_for_status()

    except requests.ConnectTimeout as exc:
        raise MuaalemClientError(
            "تعذر الاتصال بخادم التحليل."
        ) from exc

    except requests.ReadTimeout as exc:
        raise MuaalemClientError(
            "انتهت مهلة قراءة النتيجة."
        ) from exc

    except MuaalemClientError:
        raise

    except requests.RequestException as exc:

        detail = ""

        if exc.response is not None:
            detail = exc.response.text.strip()[:1000]

        raise MuaalemClientError(
            "تعذر الوصول إلى خادم التحليل"
            +
            (
                f": {detail}"
                if detail
                else "."
            )
        ) from exc

    try:
        payload = response.json()

    except ValueError as exc:
        raise MuaalemClientError(
            "أعاد الخادم استجابة غير صالحة."
        ) from exc

    if not isinstance(payload, dict):
        raise MuaalemClientError(
            "أعاد الخادم بنية بيانات غير متوقعة."
        )

    return payload


