"""Single-process CPU inference for the Streamlit deployment."""
from io import BytesIO
from dataclasses import asdict
import os
from threading import Lock

import streamlit as st

from muaalem_client import MuaalemClientError


@st.cache_resource(max_entries=1, show_spinner=False)
def load_model():
    import torch
    from quran_muaalem.engine.serve import QuranMuaalemAPI

    torch.set_num_threads(2)
    model = QuranMuaalemAPI(
        model_name_or_path=os.getenv("MODEL_NAME_OR_PATH", "obadx/muaalem-model-v3_2"),
        dtype=torch.float32,
        max_audio_seconds=15,
    )
    model.setup("cpu")
    return model, Lock()


def analyze_recitation(*, audio_bytes, filename, content_type, error_ratio, moshaf):
    from fastapi import HTTPException, UploadFile
    from quran_muaalem.app.serve import run_phonetic_search, run_phonetization_and_error
    from quran_transcript.phonetics.moshaf_attributes import MoshafAttributes
    import torch

    model, lock = load_model()
    with lock, torch.inference_mode(), BytesIO(audio_bytes) as audio:
        try:
            decoded = model.decode_request(UploadFile(file=audio, filename=filename))
        except HTTPException as error:
            raise MuaalemClientError(str(error.detail)) from error
        output = model.unbatch(model.predict(model.batch([decoded])))[0]
        heard = model.encode_response(output)["phonemes"]
        matches, _ = run_phonetic_search(heard, error_ratio)
        if not matches:
            raise MuaalemClientError("تعذّرت مطابقة التلاوة بآية. أعد التسجيل بصوت واضح.")
        best = matches[0]
        attrs = MoshafAttributes(**asdict(moshaf))
        reference, errors = run_phonetization_and_error(best.uthmani_text, attrs, heard)
        return dict(start=best.start.model_dump(), end=best.end.model_dump(),
                    predicted_phonemes=heard, reference_phonemes=reference,
                    uthmani_text=best.uthmani_text, errors=[e.model_dump() for e in errors])
