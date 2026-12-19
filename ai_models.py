"""
Модуль 4 видов ИИ-моделей, встроенных непосредственно в продукт «Тренажёр за 15 минут»:

1. ВИД 1 — Компьютерное зрение / Мультимодальная VLM (Image → Text):
   Qwen3.5-9B-Vision (ViT + mmproj-BF16) локально или облачная VLM.
   Распознаёт фотографии рукописных/печатных конспектов (.png, .jpg, .webp) и сканы PDF без текстового слоя.

2. ВИД 2 — Речевые нейросети / Audio AI (Speech ↔ Text):
   - ASR (Speech → Text): Faster-Whisper (base, int8 CTranslate2) — локальная расшифровка записей уроков и диктовки с микрофона.
   - Neural TTS (Text → Speech): Piper VITS (ru_RU-irina-medium.onnx) — локальная нейросетевая озвучка карточек и автогенерация «Аудио-конспекта темы».

3. ВИД 3 — Векторная трансформер-модель эмбеддингов (Text → 384-D Vector):
   paraphrase-multilingual-MiniLM-L12-v2 (12-слойный Bi-Encoder в ONNX Runtime / FastEmbed).
   Строит векторный RAG-индекс по длинным конспектам, автоматически находит дословные опорные цитаты и вычисляет индекс опоры на источник (Grounding Score %) для детекции галлюцинаций.

4. ВИД 4 — Авторегрессионная генеративная языковая модель (Text → Structured JSON):
   Qwen 3.5-9B (CUDA GPU) или выбранная облачная LLM (OpenRouter / OpenAI-compatible).
   Генерирует структурированный конспект, флеш-карточки, тестовые и расчётные задания с дистракторами и разбором.
"""

from __future__ import annotations

import base64
import hashlib
import io
import os
import re
import threading
import time
import wave
from pathlib import Path
from typing import Any, Callable

# Отключаем XET-протокол HuggingFace Hub для стабильной работы в любых сетях Windows
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import av
import fitz  # PyMuPDF
import numpy as np
from PIL import Image, ImageOps

from studio_support import DATA_DIR, provider_request

BASE_DIR = Path(__file__).resolve().parent
PIPELINE_DIR = BASE_DIR / "pipeline"
MODELS_DIR = PIPELINE_DIR / "models"
TTS_CACHE_DIR = DATA_DIR / "tts_cache"

EMBEDDING_MODEL_ID = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
WHISPER_MODEL_ID = "Systran/faster-whisper-base"
PIPER_REPO_ID = "rhasspy/piper-voices"
PIPER_ONNX_REL = "ru/ru_RU/irina/medium/ru_RU-irina-medium.onnx"
PIPER_CFG_REL = "ru/ru_RU/irina/medium/ru_RU-irina-medium.onnx.json"

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".gif")
AUDIO_EXTENSIONS = (".mp3", ".wav", ".ogg", ".webm", ".m4a", ".flac", ".aac")

_embed_lock = threading.Lock()
_embed_model: Any = None

_whisper_lock = threading.Lock()
_whisper_model: Any = None

_piper_lock = threading.Lock()
_piper_voice: Any = None


# ---------------------------------------------------------------------------
# Каталог 4 видов ИИ-моделей для UI и телеметрии
# ---------------------------------------------------------------------------

def describe_four_ai_models(
    *,
    llm_model_name: str,
    llm_provider: str,
    vision_available: bool,
) -> list[dict[str, Any]]:
    piper_ready = (MODELS_DIR / PIPER_ONNX_REL).exists()
    return [
        {
            "id": "vision",
            "slot": 1,
            "kind": "Компьютерное зрение (VLM)",
            "modality": "Image → Text",
            "architecture": "ViT Vision Encoder + Multimodal Projector",
            "model": (
                "Qwen3.5-9B-Vision (mmproj-BF16)"
                if llm_provider == "local"
                else f"{llm_model_name} (Multimodal Vision)"
            ),
            "role": "Оптическое распознавание фото тетрадных конспектов, формул и сканов PDF без текстового слоя",
            "ready": vision_available,
            "local": llm_provider == "local",
        },
        {
            "id": "audio",
            "slot": 2,
            "kind": "Речевые нейросети (ASR + Neural TTS)",
            "modality": "Speech ↔ Text",
            "architecture": "Whisper Transformer (CTranslate2) + VITS Neural Vocoder (ONNX)",
            "model": "Faster-Whisper (base int8) + Piper VITS (ru_RU-irina)",
            "role": "Расшифровка аудиозаписей уроков / диктовки с микрофона и нейросетевая озвучка конспекта и карточек",
            "ready": True,
            "weightsCached": piper_ready,
            "local": True,
        },
        {
            "id": "embeddings",
            "slot": 3,
            "kind": "Векторная модель эмбеддингов (RAG & Верификатор)",
            "modality": "Text → 384-D Dense Vector",
            "architecture": "12-слойный трансформер Bi-Encoder (ONNX Runtime)",
            "model": "paraphrase-multilingual-MiniLM-L12-v2",
            "role": "Семантический RAG-отбор фрагментов конспекта, поиск дословных цитат и оценка риска галлюцинаций (Grounding %)",
            "ready": True,
            "local": True,
        },
        {
            "id": "llm",
            "slot": 4,
            "kind": "Генеративная языковая модель (Causal LLM)",
            "modality": "Text → Structured JSON",
            "architecture": "Авторегрессионный декодер-трансформер",
            "model": (
                "Qwen 3.5-9B (Q4_K_M • CUDA GPU)"
                if llm_provider == "local"
                else f"{llm_model_name} ({llm_provider})"
            ),
            "role": "Педагогический синтез опорных правил, флеш-карточек, дистракторов, расчётных задач и разборов",
            "ready": True,
            "local": llm_provider == "local",
        },
    ]


# ---------------------------------------------------------------------------
# ВИД 1: Компьютерное зрение / Мультимодальная VLM (Image → Text)
# ---------------------------------------------------------------------------

VISION_OCR_PROMPT = (
    "Ты — точная система оптического распознавания учебных конспектов и формул. "
    "Извлеки ВЕСЬ учебный текст, заголовки, определения, числовые данные и формулы с изображения на русском языке. "
    "Сохраняй физические и математические формулы, индексы, степени и единицы измерения СИ максимально точно. "
    "Не придумывай текст, которого нет на изображении, и не добавляй вступительных фраз — верни только распознанный конспект."
)


def preprocess_image_to_png_b64(raw_bytes: bytes, max_side: int = 1360) -> tuple[str, tuple[int, int]]:
    with Image.open(io.BytesIO(raw_bytes)) as img:
        oriented = ImageOps.exif_transpose(img)
        rgb = oriented.convert("RGB")
        w, h = rgb.size
        if max(w, h) > max_side:
            scale = max_side / float(max(w, h))
            rgb = rgb.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.LANCZOS)
        out = io.BytesIO()
        rgb.save(out, format="PNG", optimize=True)
        return base64.b64encode(out.getvalue()).decode("ascii"), rgb.size


def render_scanned_pdf_pages_to_png_bytes(pdf_bytes: bytes, max_pages: int = 4) -> tuple[list[bytes], int]:
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    total_pages = len(doc)
    rendered: list[bytes] = []
    try:
        for page_idx in range(min(total_pages, max_pages)):
            page = doc[page_idx]
            pix = page.get_pixmap(dpi=165, alpha=False)
            rendered.append(pix.tobytes("png"))
    finally:
        doc.close()
    return rendered, total_pages


def _clean_vlm_output(raw_text: str) -> str:
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text or "", flags=re.DOTALL).strip()
    cleaned = re.sub(r"^```(?:markdown|text|md)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def recognize_visual_conspect(
    *,
    raw_bytes: bytes,
    filename: str,
    config: dict[str, Any],
    ensure_local_vision_fn: Callable[[], tuple[bool, str]],
    llama_base_url: str,
    local_http: Any,
    max_pdf_pages: int = 8,
) -> dict[str, Any]:
    """
    Распознаёт текст и формулы с изображения (.png/.jpg/.webp) или сканированного PDF без текстового слоя
    с помощью Вида 1 ИИ — мультимодальной модели компьютерного зрения (VLM).
    """
    t0 = time.perf_counter()
    lower = filename.lower()
    if lower.endswith(".pdf"):
        page_images, total_pages = render_scanned_pdf_pages_to_png_bytes(raw_bytes, max_pages=max_pdf_pages)
    else:
        page_images = [raw_bytes]
        total_pages = 1

    if not page_images:
        raise ValueError("Не удалось извлечь изображение для визуального распознавания.")

    use_local = config.get("provider") == "local" and config.get("baseUrl") == f"{llama_base_url}/v1"
    if use_local:
        ok, status_msg = ensure_local_vision_fn()
        if not ok:
            raise ValueError(status_msg)
        active_model_label = "Qwen3.5-9B-Vision (ViT + mmproj-BF16)"
    else:
        active_model_label = f"{config.get('model', 'VLM')} (Vision)"

    recognized_pages: list[str] = []
    dimensions: list[str] = []

    for idx, img_bytes in enumerate(page_images, start=1):
        img_b64, (w, h) = preprocess_image_to_png_b64(img_bytes)
        dimensions.append(f"{w}x{h}")
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": VISION_OCR_PROMPT},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}},
                ],
            }
        ]
        payload = {
            "model": config.get("model") or "qwen3.5-9b",
            "temperature": 0.1,
            "max_tokens": 1400,
            "messages": messages,
        }
        if use_local:
            resp = local_http.post(f"{llama_base_url}/v1/chat/completions", json=payload, timeout=180)
            if resp.status_code >= 400:
                raise ValueError(f"Локальная VLM-модель вернула ошибку ({resp.status_code}): {resp.text[:220]}")
            data = resp.json()
        else:
            data = provider_request(config, "/chat/completions", payload)

        page_text = _clean_vlm_output(
            (data.get("choices") or [{}])[0].get("message", {}).get("content") or ""
        )
        if page_text:
            prefix = f"--- Страница {idx} ---\n" if len(page_images) > 1 else ""
            recognized_pages.append(prefix + page_text)

    combined = "\n\n".join(recognized_pages).strip()
    if not combined:
        raise ValueError("Визуальная модель не обнаружила читаемого учебного текста на изображении.")

    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "text": combined,
        "pagesProcessed": len(page_images),
        "totalPages": total_pages,
        "dimensions": dimensions,
        "telemetry": {
            "id": "vision",
            "kind": "Компьютерное зрение (VLM)",
            "modality": "Image → Text",
            "model": active_model_label,
            "elapsedSeconds": elapsed,
            "details": f"Распознано страниц/снимков: {len(page_images)} ({', '.join(dimensions)}), извлечено {len(combined)} симв.",
        },
    }


# ---------------------------------------------------------------------------
# ВИД 2: Речевые нейросети — Faster-Whisper ASR и Piper VITS Neural TTS
# ---------------------------------------------------------------------------

def _get_whisper_model():
    global _whisper_model
    if _whisper_model is None:
        with _whisper_lock:
            if _whisper_model is None:
                from faster_whisper import WhisperModel
                _whisper_model = WhisperModel("base", device="cpu", compute_type="int8")
    return _whisper_model


def decode_audio_to_16k_mono(raw_bytes: bytes) -> np.ndarray:
    """Декодирует любой аудиоконтейнер (.mp3, .wav, .webm, .ogg, .m4a, .flac) в 16 кГц mono float32."""
    with av.open(io.BytesIO(raw_bytes), mode="r") as container:
        stream = next((s for s in container.streams if s.type == "audio"), None)
        if stream is None:
            raise ValueError("В загруженном файле не найдена аудиодорожка.")
        resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
        chunks: list[np.ndarray] = []
        for frame in container.decode(stream):
            frame.pts = None
            for rframe in resampler.resample(frame):
                chunks.append(rframe.to_ndarray().reshape(-1))
        for rframe in resampler.resample(None):
            chunks.append(rframe.to_ndarray().reshape(-1))
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks).astype(np.float32) / 32768.0


def transcribe_lecture_audio(raw_bytes: bytes, filename: str = "audio.webm") -> dict[str, Any]:
    """
    Вид 2А ИИ (Speech → Text): распознаёт аудиозапись урока или голосовую диктовку с микрофона
    с помощью локальной нейросети Faster-Whisper (base, int8).
    """
    t0 = time.perf_counter()
    pcm = decode_audio_to_16k_mono(raw_bytes)
    duration_sec = round(len(pcm) / 16000.0, 1)
    if duration_sec < 0.6:
        raise ValueError("Аудиозапись слишком короткая (менее 1 секунды). Запишите или выберите более длинный фрагмент.")

    # Ограничиваем до 15 минут аудио за один раз для быстрой локальной обработки на CPU
    max_samples = 15 * 60 * 16000
    truncated = False
    if len(pcm) > max_samples:
        pcm = pcm[:max_samples]
        duration_sec = round(len(pcm) / 16000.0, 1)
        truncated = True

    asr = _get_whisper_model()
    domain_hint = (
        "Конспект школьного урока на русском языке: определения, законы, физические и математические формулы, "
        "Закон Ома, закон Джоуля — Ленца, молекулярно-кинетическая теория, законы Ньютона, единицы измерения СИ."
    )
    segments_iter, info = asr.transcribe(
        pcm,
        language="ru",
        beam_size=3,
        vad_filter=duration_sec > 6.0,
        initial_prompt=domain_hint,
    )
    segment_texts = [seg.text.strip() for seg in segments_iter if seg.text and seg.text.strip()]
    if not segment_texts and duration_sec <= 20.0:
        # Повтор без VAD, если запись тихая
        segments_iter, info = asr.transcribe(pcm, language="ru", beam_size=3, vad_filter=False, initial_prompt=domain_hint)
        segment_texts = [seg.text.strip() for seg in segments_iter if seg.text and seg.text.strip()]

    transcript = " ".join(segment_texts).strip()
    if not transcript:
        raise ValueError("Речевая модель не обнаружила разборчивой речи в аудиозаписи.")

    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "text": transcript,
        "audioDurationSeconds": duration_sec,
        "truncated": truncated,
        "language": getattr(info, "language", "ru") or "ru",
        "telemetry": {
            "id": "audio_asr",
            "kind": "Речевая нейросеть (ASR)",
            "modality": "Speech → Text",
            "model": "Faster-Whisper (base • int8 CTranslate2)",
            "elapsedSeconds": elapsed,
            "details": f"Расшифровано {duration_sec} с аудио «{filename}» → {len(transcript)} симв. текста",
        },
    }


def _get_piper_voice():
    global _piper_voice
    if _piper_voice is None:
        with _piper_lock:
            if _piper_voice is None:
                from huggingface_hub import hf_hub_download
                try:
                    from piper_tts import PiperVoice
                except ImportError:
                    from piper import PiperVoice  # type: ignore
                MODELS_DIR.mkdir(parents=True, exist_ok=True)
                local_onnx = MODELS_DIR / PIPER_ONNX_REL
                local_cfg = MODELS_DIR / PIPER_CFG_REL
                onnx_path = (
                    str(local_onnx)
                    if local_onnx.exists()
                    else hf_hub_download(repo_id=PIPER_REPO_ID, filename=PIPER_ONNX_REL, local_dir=str(MODELS_DIR))
                )
                cfg_path = (
                    str(local_cfg)
                    if local_cfg.exists()
                    else hf_hub_download(repo_id=PIPER_REPO_ID, filename=PIPER_CFG_REL, local_dir=str(MODELS_DIR))
                )
                _piper_voice = PiperVoice.load(onnx_path, config_path=cfg_path)
    return _piper_voice


_SPOKEN_REPLACEMENTS: list[tuple[str, str]] = [
    ("мм²", " квадратных миллиметров "),
    ("см²", " квадратных сантиметров "),
    ("м²", " квадратных метров "),
    ("м³", " кубических метров "),
    ("10⁻⁶", " десять в минус шестой степени "),
    ("10⁻³", " десять в минус третьей степени "),
    ("10⁻¹⁰", " десять в минус десятой степени "),
    ("²", " в квадрате "),
    ("³", " в кубе "),
    ("₀", " нулевое "),
    ("₁", " один "),
    ("₂", " два "),
    ("η", " КПД эта "),
    ("ρ", " ро "),
    ("ε", " ЭДС "),
    ("Δ", " дельта "),
    ("≈", " примерно равно "),
    ("≥", " больше либо равно "),
    ("≤", " меньше либо равно "),
    ("→", " переходит в "),
    ("·", " умножить на "),
    ("×", " умножить на "),
]


def verbalize_formulas_for_tts(text: str) -> str:
    spoken = str(text or "").strip()
    for src, dst in _SPOKEN_REPLACEMENTS:
        spoken = spoken.replace(src, dst)
    spoken = re.sub(r"\s+", " ", spoken).strip()
    return spoken


def _wav_bytes_to_mp3_bytes(wav_bytes: bytes, bit_rate: int = 32000) -> bytes:
    out_buf = io.BytesIO()
    with av.open(io.BytesIO(wav_bytes), mode="r") as inp, av.open(out_buf, mode="w", format="mp3") as out:
        in_stream = inp.streams.audio[0]
        out_stream = out.add_stream("libmp3lame", rate=22050)
        out_stream.codec_context.bit_rate = bit_rate
        resampler = av.AudioResampler(format="s16p", layout="mono", rate=22050)
        for frame in inp.decode(in_stream):
            frame.pts = None
            for rf in resampler.resample(frame):
                for pkt in out_stream.encode(rf):
                    out.mux(pkt)
        for rf in resampler.resample(None):
            for pkt in out_stream.encode(rf):
                out.mux(pkt)
        for pkt in out_stream.encode(None):
            out.mux(pkt)
    return out_buf.getvalue()


def synthesize_speech_mp3(text: str) -> tuple[bytes, dict[str, Any]]:
    """
    Вид 2Б ИИ (Text → Speech): синтезирует живую русскую речь локальной нейросетью Piper VITS (ONNX).
    Возвращает MP3-байты и телеметрию модели.
    """
    t0 = time.perf_counter()
    clean_input = verbalize_formulas_for_tts(text)[:1400]
    if not clean_input:
        raise ValueError("Пустой текст для озвучивания.")

    TTS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_key = hashlib.sha256(clean_input.encode("utf-8")).hexdigest()[:24]
    cache_file = TTS_CACHE_DIR / f"{cache_key}.mp3"

    cached = False
    if cache_file.exists() and cache_file.stat().st_size > 200:
        mp3_bytes = cache_file.read_bytes()
        cached = True
    else:
        voice = _get_piper_voice()
        wav_buf = io.BytesIO()
        with _piper_lock:
            with wave.open(wav_buf, "wb") as wf:
                voice.synthesize_wav(clean_input, wf)
        mp3_bytes = _wav_bytes_to_mp3_bytes(wav_buf.getvalue(), bit_rate=32000)
        cache_file.write_bytes(mp3_bytes)

    elapsed = round(time.perf_counter() - t0, 2)
    return mp3_bytes, {
        "id": "audio_tts",
        "kind": "Речевая нейросеть (Neural TTS)",
        "modality": "Text → Speech",
        "model": "Piper VITS (ru_RU-irina-medium • ONNX)",
        "elapsedSeconds": elapsed,
        "cached": cached,
        "audioBytes": len(mp3_bytes),
        "details": f"Синтезирован голосовой обзор ({round(len(mp3_bytes) / 1024, 1)} КБ MP3, локально офлайн)",
    }


def build_trainer_audio_overview(trainer: dict[str, Any]) -> tuple[str, str, dict[str, Any]]:
    """
    Формирует текст краткой голосовой шпаргалки по теме тренажёра и озвучивает её локальной VITS-моделью.
    Возвращает (data_url_mp3, script_text, telemetry).
    """
    title = str(trainer.get("meta", {}).get("title") or "Учебная тема").strip()
    summary_items = [s for s in (trainer.get("summary") or []) if isinstance(s, dict)][:4]
    parts = [f"Аудиоконспект темы: {title}."]
    for idx, item in enumerate(summary_items, start=1):
        s_title = str(item.get("title") or "").strip().rstrip(".")
        s_note = str(item.get("note") or item.get("formula") or "").strip().rstrip(".")
        if s_title and s_note:
            parts.append(f"Пункт {idx}. {s_title}: {s_note}.")
        elif s_title:
            parts.append(f"Пункт {idx}. {s_title}.")
    script_text = " ".join(parts)[:880]
    mp3_bytes, telemetry = synthesize_speech_mp3(script_text)
    b64 = base64.b64encode(mp3_bytes).decode("ascii")
    return f"data:audio/mpeg;base64,{b64}", script_text, telemetry


# ---------------------------------------------------------------------------
# ВИД 3: Векторная трансформер-модель эмбеддингов (RAG + Детектор галлюцинаций)
# ---------------------------------------------------------------------------

def _get_embedding_model():
    global _embed_model
    if _embed_model is None:
        with _embed_lock:
            if _embed_model is None:
                from fastembed import TextEmbedding
                _embed_model = TextEmbedding(model_name=EMBEDDING_MODEL_ID)
    return _embed_model


def _embed_normalized(texts: list[str]) -> np.ndarray:
    if not texts:
        return np.zeros((0, 384), dtype=np.float32)
    model = _get_embedding_model()
    with _embed_lock:
        raw = np.asarray(list(model.embed(texts)), dtype=np.float32)
    norms = np.linalg.norm(raw, axis=1, keepdims=True)
    norms = np.where(norms > 1e-9, norms, 1.0)
    return raw / norms


def _split_into_chunks(text: str, target_size: int = 460) -> list[str]:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n+", text) if p.strip()]
    if len(paragraphs) <= 1:
        paragraphs = [p.strip() for p in text.splitlines() if p.strip()]

    chunks: list[str] = []
    current = ""
    for para in paragraphs:
        if len(para) > target_size * 1.6:
            sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", para) if s.strip()]
        else:
            sentences = [para]

        for piece in sentences:
            if not current:
                current = piece
            elif len(current) + 1 + len(piece) <= target_size:
                current = f"{current}\n{piece}"
            else:
                chunks.append(current)
                current = piece
    if current:
        chunks.append(current)
    return chunks or [text[:target_size]]


def _extract_verbatim_sentences(text: str) -> list[str]:
    """Извлекает дословные фрагменты из исходного конспекта (35..200 симв.) для точного цитирования."""
    candidates: list[str] = []
    for line in text.splitlines():
        clean_line = line.strip()
        if not clean_line:
            continue
        if 35 <= len(clean_line) <= 200 and clean_line in text:
            candidates.append(clean_line)
        else:
            for sent in re.split(r"(?<=[.!?])\s+", clean_line):
                s = sent.strip()
                if 35 <= len(s) <= 200 and s in text:
                    candidates.append(s)
    # Убираем дубликаты с сохранением порядка
    seen: set[str] = set()
    unique: list[str] = []
    for c in candidates:
        if c not in seen:
            seen.add(c)
            unique.append(c)
    return unique[:160]


def build_semantic_rag_index(clean_text: str, max_context_chars: int = 9500) -> dict[str, Any]:
    """
    Вид 3А ИИ (Text → 384-D Vector): разбивает конспект на смысловые блоки, строит 384-мерный
    векторный индекс и отбирает наиболее релевантные и разнообразные блоки по MMR (Maximal Marginal Relevance).
    """
    t0 = time.perf_counter()
    chunks = _split_into_chunks(clean_text, target_size=480)
    chunk_vecs = _embed_normalized(chunks)

    sentences = _extract_verbatim_sentences(clean_text)
    sentence_vecs = _embed_normalized(sentences) if sentences else np.zeros((0, chunk_vecs.shape[1] if len(chunk_vecs) else 384), dtype=np.float32)

    if len(clean_text) <= max_context_chars or len(chunks) <= 2:
        selected_indices = list(range(len(chunks)))
        rag_text = clean_text[:max_context_chars]
    else:
        # MMR-отбор разнообразных смысловых узлов вокруг центроида темы документа
        centroid = np.mean(chunk_vecs, axis=0)
        c_norm = float(np.linalg.norm(centroid))
        if c_norm > 1e-9:
            centroid = centroid / c_norm
        sim_to_topic = chunk_vecs @ centroid

        selected: list[int] = [0]  # Всегда сохраняем вводный блок темы
        char_budget = len(chunks[0])
        remaining = set(range(1, len(chunks)))

        while remaining and char_budget < max_context_chars:
            best_idx = None
            best_mmr = -1e9
            sel_matrix = chunk_vecs[selected]
            for idx in remaining:
                if char_budget + len(chunks[idx]) + 2 > max_context_chars and len(selected) >= 4:
                    continue
                redundancy = float(np.max(sel_matrix @ chunk_vecs[idx]))
                mmr_score = 0.68 * float(sim_to_topic[idx]) - 0.32 * redundancy
                if mmr_score > best_mmr:
                    best_mmr = mmr_score
                    best_idx = idx
            if best_idx is None:
                break
            selected.append(best_idx)
            remaining.remove(best_idx)
            char_budget += len(chunks[best_idx]) + 2

        selected_indices = sorted(selected)
        rag_text = "\n\n".join(chunks[i] for i in selected_indices)[:max_context_chars]

    dim = int(chunk_vecs.shape[1]) if len(chunk_vecs) else 384
    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "ragText": rag_text,
        "chunks": chunks,
        "chunkVecs": chunk_vecs,
        "sentences": sentences,
        "sentenceVecs": sentence_vecs,
        "selectedChunkCount": len(selected_indices),
        "totalChunkCount": len(chunks),
        "embeddingDim": dim,
        "elapsedSeconds": elapsed,
    }


def _tokenize_content_words(text: str) -> set[str]:
    words = re.findall(r"[а-яёa-z0-9]{4,}", text.lower())
    return set(words)


def _calibrate_grounding_pct(cosine_sim: float, lexical_recall: float) -> int:
    """
    Переводит косинусную близость мультиязычного MiniLM Bi-Encoder + долю опорных терминов
    в понятную шкалу опоры на конспект (0..100%).
    Для paraphrase-multilingual-MiniLM-L12-v2:
      cos <= 0.10 -> несвязанные темы, cos ~ 0.35..0.55 -> уверенный парафраз, cos >= 0.65 -> прямое совпадение.
    """
    cos_norm = max(0.0, min(1.0, (cosine_sim - 0.08) / 0.58))
    blended = 0.78 * cos_norm + 0.22 * min(1.0, lexical_recall * 1.5)
    return int(round(max(5.0, min(99.0, blended * 100.0))))


def verify_grounding_and_attach_quotes(
    *,
    trainer: dict[str, Any],
    rag_index: dict[str, Any],
    full_clean_text: str,
) -> dict[str, Any]:
    """
    Вид 3Б ИИ: проверяет каждое задание и карточку по векторному индексу исходного конспекта:
    - считает индекс опоры на источник (groundingScore, 0..100%),
    - помечает вопросы с риском галлюцинаций (< 58%),
    - автоматически находит реальную дословную цитату из конспекта, если LLM её не привела или исказила.
    """
    t0 = time.perf_counter()
    chunks: list[str] = rag_index["chunks"]
    chunk_vecs: np.ndarray = rag_index["chunkVecs"]
    sentences: list[str] = rag_index["sentences"]
    sentence_vecs: np.ndarray = rag_index["sentenceVecs"]
    source_words = _tokenize_content_words(full_clean_text)

    questions = trainer.get("questions") or []
    q_texts: list[str] = []
    for q in questions:
        ans_text = (
            f"{q.get('correctNumber')} {q.get('unit') or ''}"
            if q.get("type") == "numeric"
            else str((q.get("options") or [""])[q.get("correctIndex") or 0] if q.get("options") else "")
        )
        q_texts.append(f"{q.get('topic', '')}. {q.get('prompt', '')} Ответ: {ans_text}. {q.get('explanation', '')}")

    q_scores: list[int] = []
    auto_quotes_matched = 0

    if q_texts and len(chunk_vecs) > 0:
        q_vecs = _embed_normalized(q_texts)
        sim_matrix = q_vecs @ chunk_vecs.T
        sent_sim_matrix = (q_vecs @ sentence_vecs.T) if len(sentence_vecs) > 0 else None

        for idx, q in enumerate(questions):
            best_chunk_idx = int(np.argmax(sim_matrix[idx]))
            best_cos = float(sim_matrix[idx, best_chunk_idx])
            q_words = _tokenize_content_words(q_texts[idx])
            lex_recall = (len(q_words & source_words) / len(q_words)) if q_words else 0.5

            score = _calibrate_grounding_pct(best_cos, lex_recall)
            level = "high" if score >= 72 else ("medium" if score >= 55 else "low")
            q["groundingScore"] = score
            q["groundingLevel"] = level
            q["groundingCosine"] = round(best_cos, 3)
            q_scores.append(score)

            # Проверяем дословную цитату LLM; если она не совпадает с текстом — подбираем реальное предложение по эмбеддингам
            existing_quote = str(q.get("sourceQuote") or "").strip()
            if existing_quote and existing_quote in full_clean_text:
                q["sourceQuote"] = existing_quote
            elif score >= 55 and sent_sim_matrix is not None and len(sentences) > 0:
                best_sent_idx = int(np.argmax(sent_sim_matrix[idx]))
                best_sent_cos = float(sent_sim_matrix[idx, best_sent_idx])
                candidate = sentences[best_sent_idx]
                if best_sent_cos >= 0.48 and candidate in full_clean_text:
                    q["sourceQuote"] = candidate
                    auto_quotes_matched += 1
                else:
                    q["sourceQuote"] = ""
            else:
                q["sourceQuote"] = ""

    cards = trainer.get("flashcards") or []
    if cards and len(chunk_vecs) > 0:
        c_texts = [f"{c.get('tag', '')}. {c.get('front', '')} {c.get('back', '')}" for c in cards]
        c_vecs = _embed_normalized(c_texts)
        c_sims = c_vecs @ chunk_vecs.T
        for idx, c in enumerate(cards):
            best_cos = float(np.max(c_sims[idx]))
            c_words = _tokenize_content_words(c_texts[idx])
            lex_recall = (len(c_words & source_words) / len(c_words)) if c_words else 0.5
            c["groundingScore"] = _calibrate_grounding_pct(best_cos, lex_recall)

    avg_score = int(round(sum(q_scores) / len(q_scores))) if q_scores else 0
    low_count = sum(1 for s in q_scores if s < 55)
    total_elapsed = round(float(rag_index.get("elapsedSeconds", 0.0)) + (time.perf_counter() - t0), 2)

    return {
        "avgGroundingScore": avg_score,
        "lowGroundingCount": low_count,
        "autoQuotesMatched": auto_quotes_matched,
        "totalChunks": rag_index["totalChunkCount"],
        "selectedChunks": rag_index["selectedChunkCount"],
        "embeddingDim": rag_index["embeddingDim"],
        "telemetry": {
            "id": "embeddings",
            "kind": "Векторная модель эмбеддингов (RAG & Верификатор)",
            "modality": "Text → 384-D Dense Vector",
            "model": "paraphrase-multilingual-MiniLM-L12-v2 (ONNX)",
            "elapsedSeconds": total_elapsed,
            "avgGroundingScore": avg_score,
            "lowGroundingCount": low_count,
            "details": (
                f"Индексировано {rag_index['totalChunkCount']} блоков (384-D), "
                f"средняя опора заданий на источник: {avg_score}%, "
                f"точных цитат привязано: {sum(1 for q in questions if q.get('sourceQuote'))}/{len(questions)}"
            ),
        },
    }
