"""
Единый локальный ИИ-сервис «Тренажёр за 15 минут» (на базе локальной модели Qwen 3.5-9B CUDA).
Запуск: python studio_server.py  (или двойной клик по start_studio.bat)
Адрес:  http://127.0.0.1:8765

Как работает:
1. При старте автоматически проверяет локальный GPU-сервер llama-server (порт 8090) с моделью
   Qwen3.5-9B-Q4_K_M.gguf из LM Studio и при необходимости сам поднимает его на NVIDIA CUDA 12.
2. Пользователь в ОДНОМ окне нажимает «📄 Загрузить тему», выбирает ЛЮБОЙ файл (.docx, .pdf, .md, .txt)
   или вставляет текст из NotebookLM.
3. Локальная нейросеть Qwen 3.5-9B в реальном времени генерирует по тексту:
   - опорный конспект (summary),
   - 10 флеш-карточек (flashcards),
   - 10 заданий теста с ответами и подробным разбором (questions),
   стримя живой прогресс на экран, и сразу открывает готовый тест в этом же окне.
4. Прямо на странице можно включить «✎ Проверку человеком» (все исправления автоматически пишутся
   в лог Паспорта ИИ-конвейера) и в 1 клик скачать автономный HTML-файл тренажёра для сдачи.
"""

from __future__ import annotations

import asyncio
import io
import json
import os
import re
import subprocess
import time
import threading
import xml.etree.ElementTree as ET
import zipfile
import html as html_module
from pathlib import Path
from typing import Any, AsyncIterator

import requests
import uvicorn
from pypdf import PdfReader
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Route
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.middleware.base import BaseHTTPMiddleware
from urllib.parse import urlparse
from studio_support import settings, public_settings, save_settings, provider_request, validate_trainer, record, new_run, baseline_path, write_json, now, DATA_DIR, LOCK
from ai_models import (
    AUDIO_EXTENSIONS,
    IMAGE_EXTENSIONS,
    build_semantic_rag_index,
    build_trainer_audio_overview,
    describe_four_ai_models,
    recognize_visual_conspect,
    synthesize_speech_mp3,
    transcribe_lecture_audio,
    verify_grounding_and_attach_quotes,
)

BASE_DIR = Path(__file__).resolve().parent
PIPELINE_DIR = BASE_DIR / "pipeline"
PIPELINE_DIR.mkdir(exist_ok=True)
LATEST_JSON_PATH = PIPELINE_DIR / "latest_generated_trainer.json"
DEMO_SHOWCASE_JSON_PATH = PIPELINE_DIR / "demo_showcase_cases.json"
SAMPLE_PHOTO_PATH = PIPELINE_DIR / "sample_conspect_photo.png"
SAMPLE_AUDIO_PATH = PIPELINE_DIR / "sample_lecture_audio.mp3"

# Пути к найденной на ПК локальной модели Qwen3.5-9B (+ Vision mmproj) и CUDA 12 движку из LM Studio
USER_HOME = Path(os.path.expanduser("~"))
LMSTUDIO_DIR = USER_HOME / ".lmstudio"
LOCAL_GGUF_MODEL = LMSTUDIO_DIR / "models" / "lmstudio-community" / "Qwen3.5-9B-GGUF" / "Qwen3.5-9B-Q4_K_M.gguf"
LOCAL_MMPROJ_MODEL = LMSTUDIO_DIR / "models" / "lmstudio-community" / "Qwen3.5-9B-GGUF" / "mmproj-Qwen3.5-9B-BF16.gguf"
CUDA12_SERVER_EXE = (
    LMSTUDIO_DIR
    / "extensions"
    / "backends"
    / "llama.cpp-win-x86_64-nvidia-cuda12-avx2-2.73.0"
    / "llama-server.exe"
)
CUDA12_VENDOR_DLLS = LMSTUDIO_DIR / "extensions" / "backends" / "vendor" / "win-llama-cuda12-vendor-v2"
VULKAN_SERVER_EXE = (
    LMSTUDIO_DIR
    / "extensions"
    / "backends"
    / "llama.cpp-win-x86_64-vulkan-avx2-2.70.0"
    / "llama-server.exe"
)

LLAMA_PORT = 8090
LLAMA_BASE_URL = f"http://127.0.0.1:{LLAMA_PORT}"

# Сессия без системного Windows-прокси для мгновенных вызовов 127.0.0.1:8090
LOCAL_HTTP = requests.Session()
LOCAL_HTTP.trust_env = False

_llama_proc: subprocess.Popen[bytes] | None = None
_llama_start_lock = threading.Lock()


# ---------------------------------------------------------------------------
# Автозапуск локальной модели Qwen 3.5-9B на видеокарте
# ---------------------------------------------------------------------------

def is_local_qwen_alive() -> bool:
    try:
        r = LOCAL_HTTP.get(f"{LLAMA_BASE_URL}/health", timeout=1.2)
        return r.status_code == 200
    except Exception:
        return False


def is_local_vision_active() -> bool:
    try:
        r = LOCAL_HTTP.get(f"{LLAMA_BASE_URL}/v1/models", timeout=1.5)
        if r.status_code != 200:
            return False
        data = r.json().get("data") or []
        if not data:
            return False
        modalities = data[0].get("architecture", {}).get("input_modalities") or []
        return "image" in modalities
    except Exception:
        return False


def _stop_existing_llama_on_port() -> None:
    global _llama_proc
    if _llama_proc is not None and _llama_proc.poll() is None:
        _llama_proc.terminate()
        try:
            _llama_proc.wait(timeout=5)
        except Exception:
            _llama_proc.kill()
    _llama_proc = None
    if os.name == "nt" and is_local_qwen_alive():
        subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                f"Get-NetTCPConnection -LocalPort {LLAMA_PORT} -ErrorAction SilentlyContinue | "
                "Select-Object -ExpandProperty OwningProcess -Unique | "
                "ForEach-Object { Stop-Process -Id $_ -Force -ErrorAction SilentlyContinue }",
            ],
            capture_output=True,
            timeout=8,
        )
        time.sleep(0.8)


def ensure_local_qwen_running(require_vision: bool = False) -> tuple[bool, str]:
    with _llama_start_lock:
        return start_local_qwen_if_needed(require_vision=require_vision)


def ensure_local_vision_running() -> tuple[bool, str]:
    return ensure_local_qwen_running(require_vision=True)


def start_local_qwen_if_needed(require_vision: bool = False) -> tuple[bool, str]:
    global _llama_proc
    if is_local_qwen_alive():
        if not require_vision or is_local_vision_active():
            label = "Qwen 3.5-9B + Vision (CUDA • 127.0.0.1:8090)" if is_local_vision_active() else "Qwen 3.5-9B (CUDA GPU • 127.0.0.1:8090)"
            return True, label
        if not LOCAL_MMPROJ_MODEL.exists():
            return False, f"Не найден визуальный проектор VLM: {LOCAL_MMPROJ_MODEL}"
        _stop_existing_llama_on_port()

    if not LOCAL_GGUF_MODEL.exists():
        return False, f"Файл модели не найден: {LOCAL_GGUF_MODEL}"
    if require_vision and not LOCAL_MMPROJ_MODEL.exists():
        return False, f"Файл визуального модуля mmproj не найден: {LOCAL_MMPROJ_MODEL}"

    server_exe = CUDA12_SERVER_EXE if CUDA12_SERVER_EXE.exists() else VULKAN_SERVER_EXE
    if not server_exe.exists():
        return False, "Не найден исполняемый файл llama-server.exe"

    env = os.environ.copy()
    if CUDA12_VENDOR_DLLS.exists():
        env["PATH"] = f"{CUDA12_VENDOR_DLLS};{env.get('PATH', '')}"

    cmd = [
        str(server_exe),
        "-m",
        str(LOCAL_GGUF_MODEL),
        "--host",
        "127.0.0.1",
        "--port",
        str(LLAMA_PORT),
        "-np",
        "1",
        "--cache-ram",
        "0",
        "-c",
        "10240",
        "-ngl",
        "99",
        "--reasoning",
        "off",
        "--reasoning-budget",
        "0",
    ]
    if LOCAL_MMPROJ_MODEL.exists():
        cmd.extend(["--mmproj", str(LOCAL_MMPROJ_MODEL), "--no-mmproj-offload", "--image-max-tokens", "1024"])

    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with (DATA_DIR / "local_model.log").open("ab") as model_log:
        _llama_proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=model_log,
            stderr=model_log,
            creationflags=creationflags,
        )

    for _ in range(95):
        if _llama_proc.poll() is not None:
            return False, "Локальная модель завершилась при запуске. Подробности сохранены в журнале локальной модели."
        if is_local_qwen_alive():
            return True, "Qwen 3.5-9B + Vision (CUDA GPU • автозапущен)"
        time.sleep(0.5)

    return False, "Не удалось дождаться загрузки Qwen 3.5-9B на порт 8090"


# ---------------------------------------------------------------------------
# Чтение файлов любых форматов (.docx, .pdf, .md, .txt) + авто-очистка чужих ПДн
# ---------------------------------------------------------------------------

def extract_text_from_docx(raw_bytes: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
        xml_bytes = zf.read("word/document.xml")
    root = ET.fromstring(xml_bytes)
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    paragraphs: list[str] = []
    for p in root.findall(".//w:p", ns):
        runs = [t.text for t in p.findall(".//w:t", ns) if t.text]
        line = "".join(runs).strip()
        if line:
            paragraphs.append(line)
    return "\n".join(paragraphs)


def sanitize_third_party_pii(text: str) -> tuple[str, list[str]]:
    """
    Удаляет строки-шапки со сторонними ФИО учителей и номерами школ (например,
    'Автор Фоминова Е.В., учитель... МБОУ СОШ № 23...'), чтобы автоматически защитить
    проект от обнуления за ПДн третьих лиц по правилам ВШЭ.
    """
    removed: list[str] = []
    cleaned_lines: list[str] = []
    pii_pattern = re.compile(
        r"(автор\s+[а-яё]+\s+[а-яё]\.\s*[а-яё]\.|мбоу\s+сош\s*№|маоу\s+сош\s*№|гбоу\s+школа\s*№)",
        flags=re.IGNORECASE,
    )
    for line in text.splitlines():
        if pii_pattern.search(line):
            removed.append(line.strip())
            continue
        cleaned_lines.append(line)
    return "\n".join(cleaned_lines).strip(), removed


# ---------------------------------------------------------------------------
# Вызов локальной модели Qwen 3.5-9B со строгим парсингом JSON
# ---------------------------------------------------------------------------

def parse_json_safely(raw_text: str) -> dict[str, Any]:
    cleaned = raw_text.strip()
    cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.DOTALL).strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    return json.loads(cleaned)


def call_local_qwen_json(system_prompt: str, user_prompt: str, max_tokens: int = 2200) -> dict[str, Any]:
    for attempt in range(2):
        ok, status_msg = ensure_local_qwen_running()
        if not ok:
            raise RuntimeError(status_msg)
        try:
            resp = LOCAL_HTTP.post(
                f"{LLAMA_BASE_URL}/v1/chat/completions",
                json={
                    "model": "qwen3.5-9b",
                    "temperature": 0.25,
                    "max_tokens": max_tokens,
                    "response_format": {"type": "json_object"},
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                },
                timeout=180,
            )
            if resp.status_code >= 400:
                if attempt == 0:
                    time.sleep(1.0)
                    continue
                raise RuntimeError(f"Ошибка локальной модели Qwen ({resp.status_code}): {resp.text[:250]}")
            content = resp.json()["choices"][0]["message"]["content"]
            return parse_json_safely(content)
        except requests.RequestException as exc:
            if attempt == 0:
                time.sleep(1.0)
                continue
            raise RuntimeError(f"Потеряна связь с локальной моделью Qwen: {exc}") from exc
    raise RuntimeError("Не удалось получить ответ от Qwen 3.5-9B")


# ---------------------------------------------------------------------------
# Нормализация данных тренажёра, чтобы UI никогда не падал
# ---------------------------------------------------------------------------

def normalize_trainer_package(
    meta_part: dict[str, Any],
    cards_part: dict[str, Any],
    questions_part: dict[str, Any],
) -> dict[str, Any]:
    meta_raw = meta_part.get("meta") if isinstance(meta_part.get("meta"), dict) else meta_part
    title = str(meta_raw.get("title") or "Учебный мини-тренажёр").strip()
    subject = str(meta_raw.get("subject") or "Учебная тема").strip()

    summary_list = []
    for item in (meta_part.get("summary") or [])[:6]:
        if isinstance(item, dict) and (item.get("title") or item.get("note")):
            summary_list.append(
                {
                    "title": str(item.get("title") or "Ключевой тезис").strip(),
                    "formula": str(item.get("formula") or "Опорное правило").strip(),
                    "note": str(item.get("note") or "").strip(),
                }
            )

    flashcards = []
    for idx, c in enumerate((cards_part.get("flashcards") or [])[:10], start=1):
        if not isinstance(c, dict):
            continue
        front = str(c.get("front") or "").strip()
        back = str(c.get("back") or "").strip()
        if front and back:
            flashcards.append(
                {
                    "id": idx,
                    "tag": str(c.get("tag") or f"Карточка {idx}").strip(),
                    "front": front,
                    "back": back,
                }
            )

    questions = []
    for idx, q in enumerate((questions_part.get("questions") or [])[:10], start=1):
        if not isinstance(q, dict):
            continue
        q_type = str(q.get("type") or "single").strip().lower()
        prompt = str(q.get("prompt") or "").strip()
        explanation = str(q.get("explanation") or "Сверьтесь с опорным конспектом.").strip()
        topic = str(q.get("topic") or "Проверка знаний").strip()
        if not prompt:
            continue

        if q_type == "numeric" and q.get("correctNumber") is not None:
            try:
                num_str = str(q.get("correctNumber")).replace(",", ".").strip()
                num_val = float(num_str)
                if num_val.is_integer():
                    num_val = int(num_val)
                questions.append(
                    {
                        "id": idx,
                        "type": "numeric",
                        "topic": topic,
                        "prompt": prompt,
                        "options": [],
                        "correctIndex": None,
                        "correctNumber": num_val,
                        "unit": str(q.get("unit") or "").strip(),
                        "explanation": explanation,
                    }
                )
                continue
            except Exception:
                pass

        # Иначе оформляем как тестовый вопрос с выбором ответа
        opts = [str(o).strip() for o in (q.get("options") or []) if str(o).strip()]
        while len(opts) < 4:
            opts.append(f"Вариант {len(opts) + 1}")
        opts = opts[:4]
        try:
            c_idx = int(q.get("correctIndex", 0))
        except Exception:
            c_idx = 0
        if c_idx < 0 or c_idx >= len(opts):
            c_idx = 0

        questions.append(
            {
                "id": idx,
                "type": "single",
                "topic": topic,
                "prompt": prompt,
                "options": opts,
                "correctIndex": c_idx,
                "correctNumber": None,
                "unit": "",
                "explanation": explanation,
            }
        )

    return {
        "meta": {
            "title": title,
            "subject": subject,
            "timeMinutes": 15,
            "source": "Сгенерировано локальной моделью Qwen 3.5-9B",
            "aiNotice": "Создано с помощью ИИ (Qwen 3.5-9B) • Проверено человеком",
        },
        "summary": summary_list,
        "flashcards": flashcards,
        "questions": questions,
    }


# ---------------------------------------------------------------------------
# 3-шаговый потоковый генератор на локальной нейросети Qwen 3.5-9B
# ---------------------------------------------------------------------------

PROMPT_STAGE1_SUMMARY = """Ты — методист. Проанализируй учебный конспект и верни ТОЛЬКО валидный JSON на русском языке следующей структуры:
{
  "meta": {
    "title": "Точное название темы урока",
    "subject": "Предмет • класс (если понятен из текста)"
  },
  "summary": [
    {
      "title": "Название понятия или закона",
      "formula": "Краткая формула, закон или главное правило (1 строка)",
      "note": "Понятное объяснение сути и важной детали из конспекта (1-2 предложения)"
    }
  ]
}
Сделай ровно 5 элементов в массиве summary строго по фактам текста."""

PROMPT_STAGE2_CARDS = """Ты — автор учебных флеш-карточек. По данному конспекту составь ровно 10 флеш-карточек для самопроверки школьника.
Верни ТОЛЬКО валидный JSON на русском языке:
{
  "flashcards": [
    {
      "id": 1,
      "tag": "Короткая подтема",
      "front": "Чёткий вопрос на понимание факта, опыта или правила из конспекта?",
      "back": "Точный и полный ответ простыми словами по конспекту."
    }
  ]
}
Сделай ровно 10 карточек (id от 1 до 10). Никаких фактов вне текста конспекта!"""

PROMPT_STAGE3_QUIZ = """Ты — автор школьных проверочных тренажёров. По данному конспекту составь ровно 10 проверочных заданий с подробным разбором:
- 8 заданий типа "single" (выбор одного правильного ответа из 4 вариантов в массиве options, correctIndex от 0 до 3);
- 2 задания типа "numeric" (где ответом является конкретное точное число из конспекта или простой расчёт по числам из конспекта: options пустой [], correctIndex равен null, correctNumber — число, unit — единица измерения).

Верни ТОЛЬКО валидный JSON на русском языке:
{
  "questions": [
    {
      "id": 1,
      "type": "single",
      "topic": "Подтема",
      "prompt": "Текст вопроса или задачи",
      "options": ["Вариант 1", "Вариант 2", "Вариант 3", "Вариант 4"],
      "correctIndex": 0,
      "correctNumber": null,
      "unit": "",
      "explanation": "Подробный разбор, почему этот ответ верный, с опорой на конспект."
    },
    {
      "id": 2,
      "type": "numeric",
      "topic": "Опыт / числовой факт",
      "prompt": "Вопрос, требующий точного числового ответа",
      "options": [],
      "correctIndex": null,
      "unit": "мл",
      "explanation": "Пошаговое объяснение числового ответа."
    }
  ]
}
Сделай ровно 10 оригинальных заданий (id от 1 до 10). Не используй имена авторов конспекта."""


def load_default_dataset() -> dict[str, Any]:
    if LATEST_JSON_PATH.exists():
        try:
            return json.loads(LATEST_JSON_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    mkt_json = PIPELINE_DIR / "06_mkt_8class_tasks_fixed.json"
    if mkt_json.exists():
        return json.loads(mkt_json.read_text(encoding="utf-8"))
    phys_json = PIPELINE_DIR / "03_stage2_llm_tasks_fixed.json"
    if phys_json.exists():
        return json.loads(phys_json.read_text(encoding="utf-8"))
    return {"meta": {"title": "Загрузите конспект темы", "subject": "ИИ-тренажёр"}, "summary": [], "flashcards": [], "questions": []}


def compile_standalone_html(trainer_data: dict[str, Any]) -> str:
    """
    Собирает полностью автономный одностраничный HTML-файл ученика (без серверных кнопок генерации,
    готовый к открытию двойным кликом или публикации на GitHub Pages для сдачи проекта).
    """
    template_path = BASE_DIR / "standalone_template.html"
    source_path = template_path if template_path.exists() else (BASE_DIR / "index.html")
    html = source_path.read_text(encoding="utf-8")

    payload_js = json.dumps(trainer_data, ensure_ascii=False, indent=2).replace("<", "\\u003c").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    pattern = re.compile(
        r"/\*__DATASET_START__\*/.*?/\*__DATASET_END__\*/",
        flags=re.DOTALL,
    )
    if pattern.search(html):
        replacement = f"/*__DATASET_START__*/{payload_js}/*__DATASET_END__*/"
        html = pattern.sub(lambda _: replacement, html, count=1)

    # В автономной ученической копии скрываем кнопку локального серверного загрузчика
    html = html.replace("const IS_STANDALONE_EXPORT = false;", "const IS_STANDALONE_EXPORT = true;")
    title = str(trainer_data.get("meta", {}).get("title") or "Мини-тренажёр")
    html = re.sub(r"<title>.*?</title>", lambda _: f"<title>{html_module.escape(title)} — Мини-тренажёр</title>", html, count=1)
    return html


def load_demo_showcase_cases() -> list[dict[str, Any]]:
    if DEMO_SHOWCASE_JSON_PATH.exists():
        data = json.loads(DEMO_SHOWCASE_JSON_PATH.read_text(encoding="utf-8"))
        if isinstance(data, list) and data:
            return data
    return []


def compile_demo_showcase_html() -> str:
    """
    Собирает автономный интерактивный Демо-стенд для проверяющих (3 реальных кейса: 3 фото тетради,
    аудиолекция ТРИЗ.mp3 и текстовый конспект Магнетизм): видно ЧТО загружали, ЧТО распознали 4 модели ИИ,
    ЧТО исправил человек в Редакторе и полный рабочий тренажёр с офлайн-озвучкой по каждому кейсу.
    """
    cases = load_demo_showcase_cases()
    if not cases:
        raise ValueError("Файл demo_showcase_cases.json не найден.")

    html = (BASE_DIR / "index.html").read_text(encoding="utf-8")
    first_trainer = cases[0]["trainer"]
    first_js = json.dumps(first_trainer, ensure_ascii=False).replace("<", "\\u003c").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    cases_js = json.dumps(cases, ensure_ascii=False).replace("<", "\\u003c").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")

    ds_pattern = re.compile(r"/\*__DATASET_START__\*/.*?/\*__DATASET_END__\*/", flags=re.DOTALL)
    if ds_pattern.search(html):
        html = ds_pattern.sub(lambda _: f"/*__DATASET_START__*/{first_js}/*__DATASET_END__*/", html, count=1)

    sc_pattern = re.compile(r"/\*__SHOWCASE_START__\*/.*?/\*__SHOWCASE_END__\*/", flags=re.DOTALL)
    if sc_pattern.search(html):
        html = sc_pattern.sub(lambda _: f"/*__SHOWCASE_START__*/{cases_js}/*__SHOWCASE_END__*/", html, count=1)

    html = html.replace("const IS_STANDALONE_EXPORT = false;", "const IS_STANDALONE_EXPORT = true;")
    html = html.replace("const IS_DEMO_SHOWCASE = false;", "const IS_DEMO_SHOWCASE = true;")
    html = re.sub(
        r"<title>.*?</title>",
        lambda _: "<title>Учусь! — Интерактивный демо-стенд (3 вида конспектов → 4 модели ИИ)</title>",
        html,
        count=1,
    )
    return html


# ---------------------------------------------------------------------------
# HTTP Endpoints
# ---------------------------------------------------------------------------

async def homepage(request: Request) -> Response:
    return FileResponse(BASE_DIR / "index.html")


async def api_state(request: Request) -> JSONResponse:
    alive = is_local_qwen_alive()
    conn = public_settings()
    vision_ok = LOCAL_MMPROJ_MODEL.exists() if conn.get("provider") == "local" else True
    return JSONResponse(
        {
            "qwenAlive": alive,
            "visionActive": is_local_vision_active() if alive else False,
            "modelName": "Qwen 3.5-9B + Vision (RTX 4060 Ti • Локально)",
            "modelFileFound": LOCAL_GGUF_MODEL.exists(),
            "mmprojFound": LOCAL_MMPROJ_MODEL.exists(),
            "hasSamplePhoto": SAMPLE_PHOTO_PATH.exists(),
            "hasSampleAudio": SAMPLE_AUDIO_PATH.exists(),
            "aiModels": describe_four_ai_models(
                llm_model_name=str(conn.get("model") or "qwen3.5-9b"),
                llm_provider=str(conn.get("provider") or "local"),
                vision_available=vision_ok,
            ),
            "currentTrainer": load_default_dataset(),
            "connection": conn,
        }
    )


async def _extract_multimodal_bytes(raw_bytes: bytes, filename: str) -> tuple[str, dict[str, Any] | None]:
    lower_name = filename.lower()
    config = settings()

    if lower_name.endswith(IMAGE_EXTENSIONS):
        vis = await asyncio.to_thread(
            recognize_visual_conspect,
            raw_bytes=raw_bytes,
            filename=filename,
            config=config,
            ensure_local_vision_fn=ensure_local_vision_running,
            llama_base_url=LLAMA_BASE_URL,
            local_http=LOCAL_HTTP,
        )
        record("ai_model_invoked", slot=1, filename=filename, **vis["telemetry"])
        return vis["text"], vis["telemetry"]

    if lower_name.endswith(AUDIO_EXTENSIONS):
        asr = await asyncio.to_thread(transcribe_lecture_audio, raw_bytes, filename)
        record("ai_model_invoked", slot=2, filename=filename, **asr["telemetry"])
        return asr["text"], asr["telemetry"]

    if lower_name.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(raw_bytes))
        pages = [page.extract_text() or "" for page in reader.pages]
        extracted = "\n\n".join(p.strip() for p in pages if p.strip())
        if len(extracted.strip()) >= 35:
            return extracted, None
        # Скан-PDF без текстового слоя — автоматически подключаем Вид 1 ИИ (Компьютерное зрение / VLM)!
        vis = await asyncio.to_thread(
            recognize_visual_conspect,
            raw_bytes=raw_bytes,
            filename=filename,
            config=config,
            ensure_local_vision_fn=ensure_local_vision_running,
            llama_base_url=LLAMA_BASE_URL,
            local_http=LOCAL_HTTP,
        )
        record("ai_model_invoked", slot=1, filename=filename, scannedPdf=True, **vis["telemetry"])
        return vis["text"], vis["telemetry"]

    if lower_name.endswith(".docx"):
        return extract_text_from_docx(raw_bytes), None

    return raw_bytes.decode("utf-8", errors="replace"), None


MAX_UPLOAD_FILES = 12


async def api_parse_file(request: Request) -> JSONResponse:
    form = await request.form()
    raw_uploads = list(form.getlist("files")) + list(form.getlist("file"))
    uploads = [u for u in raw_uploads if u is not None and hasattr(u, "read")]
    if not uploads:
        return JSONResponse({"error": "Файл не выбран."}, status_code=400)
    if len(uploads) > MAX_UPLOAD_FILES:
        return JSONResponse(
            {"error": f"Можно загрузить не более {MAX_UPLOAD_FILES} файлов за один раз (выбрано: {len(uploads)})."},
            status_code=400,
        )

    extracted_blocks: list[str] = []
    filenames: list[str] = []
    telemetries: list[dict[str, Any]] = []

    try:
        for idx, upload in enumerate(uploads, start=1):
            fname = getattr(upload, "filename", f"conspect_{idx}.txt") or f"conspect_{idx}.txt"
            filenames.append(fname)
            raw_bytes = await upload.read()
            part_text, part_tel = await _extract_multimodal_bytes(raw_bytes, fname)
            if part_tel:
                telemetries.append(part_tel)
            if part_text.strip():
                header = f"--- Страница / файл {idx}: {fname} ---\n" if len(uploads) > 1 else ""
                extracted_blocks.append(header + part_text.strip())
    except Exception as exc:
        return JSONResponse({"error": f"Ошибка обработки файла: {exc}"}, status_code=422)

    combined_extracted = "\n\n".join(extracted_blocks)
    cleaned_text, removed_pii = sanitize_third_party_pii(combined_extracted)

    intake_telemetry: dict[str, Any] | None = None
    if len(telemetries) == 1:
        intake_telemetry = telemetries[0]
    elif len(telemetries) > 1:
        total_sec = round(sum(float(t.get("elapsedSeconds") or 0.0) for t in telemetries), 2)
        first = telemetries[0]
        intake_telemetry = {
            "id": first.get("id", "vision"),
            "kind": first.get("kind", "Компьютерное зрение (VLM)"),
            "modality": first.get("modality", "Image → Text"),
            "model": first.get("model", ""),
            "elapsedSeconds": total_sec,
            "details": f"Обработано файлов/снимков: {len(telemetries)} ({', '.join(filenames[:4])}{'…' if len(filenames) > 4 else ''}), извлечено {len(cleaned_text)} симв.",
        }

    display_name = filenames[0] if len(filenames) == 1 else f"{len(filenames)} файлов ({', '.join(filenames[:3])}{'…' if len(filenames) > 3 else ''})"
    return JSONResponse(
        {
            "filename": display_name,
            "filenames": filenames,
            "filesCount": len(filenames),
            "charCount": len(cleaned_text),
            "piiRemovedCount": len(removed_pii),
            "piiRemovedSamples": removed_pii[:2],
            "inputTelemetry": intake_telemetry,
            "text": cleaned_text[:55000],
        }
    )


async def api_parse_sample(request: Request) -> JSONResponse:
    body = await request.json()
    kind = str(body.get("kind") or "").strip().lower()
    if kind == "photo":
        if not SAMPLE_PHOTO_PATH.exists():
            return JSONResponse({"error": "Демо-фото конспекта не найдено."}, status_code=404)
        sample_path = SAMPLE_PHOTO_PATH
    elif kind == "audio":
        if not SAMPLE_AUDIO_PATH.exists():
            return JSONResponse({"error": "Демо-аудиозапись урока не найдена."}, status_code=404)
        sample_path = SAMPLE_AUDIO_PATH
    else:
        return JSONResponse({"error": "Укажите kind: 'photo' или 'audio'."}, status_code=400)

    try:
        extracted, intake_telemetry = await _extract_multimodal_bytes(sample_path.read_bytes(), sample_path.name)
    except Exception as exc:
        return JSONResponse({"error": f"Ошибка ИИ-распознавания образца: {exc}"}, status_code=422)

    cleaned_text, removed_pii = sanitize_third_party_pii(extracted)
    return JSONResponse(
        {
            "filename": sample_path.name,
            "charCount": len(cleaned_text),
            "piiRemovedCount": len(removed_pii),
            "inputTelemetry": intake_telemetry,
            "previewUrl": f"/api/sample-preview/{kind}",
            "text": cleaned_text[:45000],
        }
    )


async def api_sample_preview(request: Request) -> Response:
    kind = str(request.path_params.get("kind") or "").lower()
    if kind == "photo" and SAMPLE_PHOTO_PATH.exists():
        return FileResponse(SAMPLE_PHOTO_PATH, media_type="image/png")
    if kind == "audio" and SAMPLE_AUDIO_PATH.exists():
        return FileResponse(SAMPLE_AUDIO_PATH, media_type="audio/mpeg")
    return JSONResponse({"error": "Образец не найден."}, status_code=404)


async def api_tts(request: Request) -> Response:
    body = await request.json()
    text = str(body.get("text") or "").strip()
    if len(text) < 2:
        return JSONResponse({"error": "Передайте текст для озвучивания."}, status_code=400)
    try:
        mp3_bytes, telemetry = await asyncio.to_thread(synthesize_speech_mp3, text[:1400])
        record("ai_model_invoked", slot=2, **telemetry)
        return Response(mp3_bytes, media_type="audio/mpeg")
    except Exception as exc:
        return JSONResponse({"error": f"Ошибка синтеза речи (VITS TTS): {exc}"}, status_code=500)


async def api_generate_stream(request: Request) -> Response:
    body = await request.json()
    try:
        count = int(body.get("count", 10))
        difficulty = body.get("difficulty", "standard")
        question_types = body.get("questionTypes", "mixed")
        enable_audio_summary = body.get("enableAudioSummary", True) is not False
        intake_telemetry = body.get("inputTelemetry") if isinstance(body.get("inputTelemetry"), dict) else None
        if not 5 <= count <= 20 or difficulty not in ("basic", "standard", "advanced") or question_types not in ("single", "mixed"):
            raise ValueError("Проверьте количество (5–20), сложность и типы вопросов.")
        config = settings()
    except (ValueError, TypeError) as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    raw_text = str(body.get("sourceText") or "").strip()
    if len(raw_text) < 40:
        return JSONResponse({"error": "Текст конспекта слишком короткий (нужно хотя бы 40 символов)."}, status_code=400)

    clean_text, removed_pii = sanitize_third_party_pii(raw_text)
    run_id = new_run()
    type_rule = (
        'Все задания должны иметь "type": "single" (4 варианта в options и обязательное целое число "correctIndex" от 0 до 3).'
        if question_types == "single"
        else 'Сделай преимущественно задания "type": "single" (с 4 вариантами options и целым "correctIndex" от 0 до 3), а при наличии точных чисел/формул в конспекте добавь 1–2 расчётных задания "type": "numeric" (где "options": [], "correctIndex": null, а в "correctNumber" записан точный числовой ответ).'
    )
    question_prompt = f"""Ты — автор школьного учебного тренажёра. Сложность: {difficulty}. {type_rule}
Верни ТОЛЬКО валидный JSON строго по этому образцу (ОБЯЗАТЕЛЬНО включай поле "correctIndex" для каждого single и "correctNumber" для каждого numeric!):
{{
  "questions": [
    {{
      "id": 1,
      "type": "single",
      "topic": "Короткая подтема",
      "prompt": "Самостоятельный вопрос по фактам конспекта?",
      "options": ["Вариант А", "Вариант Б", "Вариант В", "Вариант Г"],
      "correctIndex": 1,
      "correctNumber": null,
      "unit": "",
      "explanation": "Краткий и точный разбор правильного ответа.",
      "sourceQuote": "Дословная цитата из конспекта до 180 символов"
    }},
    {{
      "id": 2,
      "type": "numeric",
      "topic": "Расчёт по формуле",
      "prompt": "Задача с числовым ответом по данным конспекта?",
      "options": [],
      "correctIndex": null,
      "correctNumber": 11,
      "unit": "Ом",
      "explanation": "Пошаговый расчёт ответа.",
      "sourceQuote": "Дословная цитата или формула из конспекта"
    }}
  ]
}}
Не используй задачи, зависящие от невидимых рисунков. Не включай имена авторов и персональные данные."""

    def generate_stage(prompt: str, user_context: str, tokens: int) -> dict[str, Any]:
        if config["provider"] == "local" and config["baseUrl"] == LLAMA_BASE_URL + "/v1":
            ok, message = ensure_local_qwen_running()
            if not ok:
                raise ValueError(message)
        for attempt in range(2):
            payload = {
                "model": config["model"],
                "temperature": 0.25 if attempt == 0 else 0,
                "max_tokens": tokens,
                "messages": [{"role": "system", "content": prompt}, {"role": "user", "content": user_context}],
            }
            if config["provider"] == "local":
                payload["response_format"] = {"type": "json_object"}
            response = provider_request(config, "/chat/completions", payload)
            choice = response.get("choices", [{}])[0]
            content = choice.get("message", {}).get("content") or ""
            try:
                if choice.get("finish_reason") == "length":
                    raise ValueError("Ответ модели оборвался по лимиту длины.")
                result = parse_json_safely(content)
                if not isinstance(result, dict):
                    raise ValueError("Модель вернула неверную структуру.")
            except (json.JSONDecodeError, ValueError):
                record(
                    "generation_response_invalid",
                    runId=run_id,
                    attempt=attempt + 1,
                    finishReason=choice.get("finish_reason"),
                    usage=response.get("usage"),
                )
                if attempt == 0:
                    continue
                raise ValueError("Модель дважды вернула неполный или некорректный ответ. Попробуйте сократить конспект или выбрать другую модель.") from None
            record("generation_stage", runId=run_id, slot=4, model=config["model"], prompt=prompt, result=result, usage=response.get("usage"))
            return result
        raise ValueError("Не удалось получить ответ от генеративной модели.")

    async def event_generator() -> AsyncIterator[bytes]:
        def pack(obj: dict[str, Any]) -> bytes:
            return (json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8")

        t0 = time.perf_counter()
        pipeline_steps: list[dict[str, Any]] = []
        if intake_telemetry:
            pipeline_steps.append(intake_telemetry)

        try:
            # --- ВИД 3 ИИ (Часть А): Векторная модель эмбеддингов (RAG-индексация) ---
            yield pack({
                "step": "embeddings_rag",
                "activeSlot": 3,
                "progress": 10,
                "message": "Модель №3 (Embeddings Bi-Encoder): строим 384-D векторный RAG-индекс конспекта…",
                "piiRemovedCount": len(removed_pii),
            })
            rag_index = await asyncio.to_thread(build_semantic_rag_index, clean_text, 9500)
            rag_text = rag_index["ragText"]
            source_prompt = f"КОНСПЕКТ УРОКА:\n\n{rag_text}"
            record(
                "generation_started",
                runId=run_id,
                provider=config["provider"],
                model=config["model"],
                source=rag_text,
                totalChars=len(clean_text),
                ragChunksSelected=rag_index["selectedChunkCount"],
                ragChunksTotal=rag_index["totalChunkCount"],
                intakeModel=intake_telemetry,
                count=count,
                difficulty=difficulty,
            )

            # --- ВИД 4 ИИ: Генеративная языковая модель (Causal LLM) ---
            t_llm_start = time.perf_counter()
            yield pack({
                "step": "summary",
                "activeSlot": 4,
                "progress": 24,
                "message": f"Модель №4 (LLM {config['model']}): выделяем опорные правила и формулы…",
            })
            meta_part = await asyncio.to_thread(
                generate_stage,
                PROMPT_STAGE1_SUMMARY,
                source_prompt,
                1100,
            )

            yield pack({
                "step": "cards",
                "activeSlot": 4,
                "progress": 45,
                "message": f"Модель №4 (LLM {config['model']}): создаём 10 флеш-карточек…",
            })
            cards_part = await asyncio.to_thread(
                generate_stage,
                PROMPT_STAGE2_CARDS,
                source_prompt,
                1800,
            )

            yield pack({
                "step": "questions",
                "activeSlot": 4,
                "progress": 58,
                "message": f"Модель №4 (LLM {config['model']}): генерируем {count} проверочных заданий…",
            })
            questions_part: dict[str, Any] = {"questions": []}
            total_batches = (count + 2) // 3
            rag_lines = [ln for ln in rag_text.splitlines() if ln.strip()]
            for batch_idx, start in enumerate(range(0, count, 3)):
                batch_count = min(3, count - start)
                previous_prompts = [question["prompt"] for question in questions_part["questions"]]
                previous_topics = [question.get("topic", "") for question in questions_part["questions"]]
                # Направляем каждый батч на свой смысловой срез конспекта, чтобы 9B-модель не повторяла одни и те же вопросы
                slice_start = int(len(rag_lines) * batch_idx / max(1, total_batches))
                slice_end = int(len(rag_lines) * (batch_idx + 1) / max(1, total_batches))
                focus_hint = "\n".join(rag_lines[max(0, slice_start - 2) : min(len(rag_lines), slice_end + 3)])[:1600]
                batch_prompt = (
                    question_prompt
                    + f"\nСоставь ровно {batch_count} НОВЫХ заданий с id от {start + 1} до {start + batch_count}."
                    + f"\nВ первую очередь опирайся на этот раздел конспекта:\n{focus_hint}"
                )
                if previous_prompts:
                    batch_prompt += (
                        "\nКАТЕГОРИЧЕСКИ ЗАПРЕЩЕНО повторять уже использованные вопросы, расчёты и подтемы! "
                        "Уже использованы подтемы: " + json.dumps(previous_topics, ensure_ascii=False)
                        + " и вопросы: " + json.dumps(previous_prompts, ensure_ascii=False)
                    )
                yield pack({
                    "step": "questions",
                    "activeSlot": 4,
                    "progress": 58 + round(22 * start / count),
                    "message": f"Модель №4 (LLM): создаём задания {start + 1}–{start + batch_count} из {count}…",
                })
                batch_questions: list[dict[str, Any]] = []
                for batch_attempt in range(2):
                    batch = await asyncio.to_thread(generate_stage, batch_prompt, source_prompt, 2000)
                    raw_bq = batch.get("questions", [])
                    batch_questions = raw_bq if isinstance(raw_bq, list) else []
                    for offset, question in enumerate(batch_questions):
                        if isinstance(question, dict):
                            question["id"] = start + offset + 1
                            if question.get("type") == "single" and isinstance(question.get("correctIndex"), str) and question["correctIndex"].strip().isdigit():
                                question["correctIndex"] = int(question["correctIndex"].strip())
                            elif question.get("type") == "numeric" and isinstance(question.get("correctNumber"), str):
                                try:
                                    num_f = float(question["correctNumber"].replace(",", ".").strip())
                                    question["correctNumber"] = int(num_f) if num_f.is_integer() else num_f
                                except ValueError:
                                    pass
                    try:
                        validate_trainer({"meta": {}, "summary": [], "flashcards": [], "questions": batch_questions}, batch_count)
                        break
                    except ValueError as validation_error:
                        record(
                            "generation_validation_failed",
                            runId=run_id,
                            batchStart=start + 1,
                            attempt=batch_attempt + 1,
                            error=str(validation_error),
                        )
                        if batch_attempt == 1:
                            raise ValueError("Модель не смогла заполнить все обязательные поля заданий после повторной попытки. Попробуйте другую модель или упростите материал.") from None
                        batch_prompt += (
                            "\nПредыдущий ответ не прошёл проверку: "
                            + str(validation_error)
                            + " Верни полный исправленный пакет. Для КАЖДОГО single обязательно укажи correctIndex целым числом 0–3. Верный вариант должен быть ровно один."
                        )
                        yield pack({
                            "step": "questions",
                            "activeSlot": 4,
                            "progress": 58 + round(22 * start / count),
                            "message": f"Модель №4 (LLM): уточняем структуру заданий {start + 1}–{start + batch_count}…",
                        })
                questions_part["questions"].extend(batch_questions)

            llm_elapsed = round(time.perf_counter() - t_llm_start, 2)
            trainer = normalize_trainer_package(meta_part, cards_part, questions_part)
            trainer["questions"] = questions_part.get("questions", [])
            validate_trainer(trainer, count)

            # --- ВИД 3 ИИ (Часть Б): Верификация галлюцинаций и поиск дословных цитат ---
            yield pack({
                "step": "embeddings_verify",
                "activeSlot": 3,
                "progress": 85,
                "message": "Модель №3 (Embeddings): проверяем опору вопросов на источник (Grounding %) и цитаты…",
            })
            grounding_report = await asyncio.to_thread(
                verify_grounding_and_attach_quotes,
                trainer=trainer,
                rag_index=rag_index,
                full_clean_text=clean_text,
            )
            pipeline_steps.append(grounding_report["telemetry"])
            record("ai_model_invoked", runId=run_id, slot=3, **grounding_report["telemetry"])

            pipeline_steps.append({
                "id": "llm",
                "kind": "Генеративная языковая модель (Causal LLM)",
                "modality": "Text → Structured JSON",
                "model": (
                    "Qwen 3.5-9B (Q4_K_M • CUDA GPU)"
                    if config["provider"] == "local"
                    else f"{config['model']} ({config['provider']})"
                ),
                "elapsedSeconds": llm_elapsed,
                "details": f"Синтезировано {len(trainer['summary'])} правил, {len(trainer['flashcards'])} карточек и {len(trainer['questions'])} заданий",
            })

            # --- ВИД 2 ИИ: Речевая нейросеть (Piper VITS Neural TTS) — голосовой обзор темы ---
            audio_data_url = ""
            audio_script = ""
            if enable_audio_summary:
                yield pack({
                    "step": "audio_tts",
                    "activeSlot": 2,
                    "progress": 93,
                    "message": "Модель №2 (Piper VITS Neural TTS): синтезируем голосовой аудиоконспект темы…",
                })
                try:
                    audio_data_url, audio_script, tts_telemetry = await asyncio.to_thread(
                        build_trainer_audio_overview,
                        trainer,
                    )
                    pipeline_steps.append(tts_telemetry)
                    record("ai_model_invoked", runId=run_id, slot=2, **tts_telemetry)
                except Exception as tts_exc:
                    record("tts_overview_skipped", runId=run_id, error=str(tts_exc))

            trainer["meta"].update({
                "runId": run_id,
                "provider": config["provider"],
                "model": config["model"],
                "difficulty": difficulty,
                "source": (
                    f"Конспект пользователя ({intake_telemetry['kind']})"
                    if intake_telemetry
                    else "Конспект пользователя"
                ),
                "aiNotice": "Создано конвейером из 4 видов ИИ • Требует проверки человеком",
                "reviewed": False,
                "generatedAt": now(),
                "avgGroundingScore": grounding_report["avgGroundingScore"],
                "lowGroundingCount": grounding_report["lowGroundingCount"],
                "audioSummary": audio_data_url,
                "audioSummaryScript": audio_script,
                "aiPipeline": pipeline_steps,
            })
            write_json(baseline_path(run_id), trainer)
            write_json(LATEST_JSON_PATH, trainer)
            record(
                "generation_completed",
                runId=run_id,
                questions=len(trainer["questions"]),
                avgGroundingScore=grounding_report["avgGroundingScore"],
                modelsUsed=[s.get("id") for s in pipeline_steps],
            )

            elapsed = round(time.perf_counter() - t0, 1)
            yield pack({
                "step": "done",
                "progress": 100,
                "elapsedSeconds": elapsed,
                "piiRemovedCount": len(removed_pii),
                "message": (
                    f"Готово за {elapsed} с! Задействовано моделей ИИ: {len(pipeline_steps)} • "
                    f"Опора на источник: {grounding_report['avgGroundingScore']}%"
                ),
                "trainer": trainer,
            })
        except Exception as exc:
            message = str(exc) if isinstance(exc, ValueError) and not isinstance(exc, json.JSONDecodeError) else "Модель вернула некорректный ответ. Попробуйте повторить генерацию."
            if config.get("apiKey"):
                message = message.replace(config["apiKey"], "[скрыто]")
            record("generation_failed", runId=run_id, error=message)
            yield pack({"step": "error", "error": message})

    return StreamingResponse(event_generator(), media_type="application/x-ndjson")


async def api_save_edits(request: Request) -> JSONResponse:
    body = await request.json()
    trainer = body.get("trainerData")
    if not isinstance(trainer, dict):
        return JSONResponse({"error": "Неверные данные."}, status_code=400)
    try:
        validate_trainer(trainer)
        previous = load_default_dataset()
        if previous.get("meta", {}).get("runId") != trainer["meta"].get("runId"):
            return JSONResponse({"error": "В студии открыт другой тренажёр. Обновите страницу перед сохранением."}, status_code=409)
        reviewed = body.get("confirmReview") is True
        trainer["meta"]["reviewed"] = reviewed
        trainer["meta"]["aiNotice"] = ("Демонстрационный пример" if trainer["meta"].get("demo") else "Создано с помощью ИИ") + (" • Проверка подтверждена пользователем" if reviewed else " • Требует проверки")
        if previous.get("meta", {}).get("runId") == trainer["meta"].get("runId"):
            changes = []
            for section in ("questions", "flashcards", "summary"):
                before = previous.get(section, [])
                for index, item in enumerate(trainer.get(section, [])):
                    original = before[index] if index < len(before) else {}
                    for field in set(original) | set(item):
                        if original.get(field) != item.get(field):
                            changes.append({"section": section, "item": index + 1, "field": field, "before": original.get(field), "after": item.get(field)})
            if changes or reviewed:
                record("review_confirmed" if reviewed else "human_edit", runId=trainer["meta"].get("runId"), demo=bool(trainer["meta"].get("demo")), changes=changes)
        write_json(LATEST_JSON_PATH, trainer)
        return JSONResponse({"ok": True, "meta": trainer["meta"]})
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


async def api_export_html(request: Request) -> Response:
    body = await request.json()
    trainer = body.get("trainerData")
    if not isinstance(trainer, dict):
        return JSONResponse({"error": "Неверные данные тренажёра."}, status_code=400)
    try:
        validate_trainer(trainer)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    compiled = compile_standalone_html(trainer)
    export_file = BASE_DIR / "готовый_тренажёр_для_сдачи.html"
    export_file.write_text(compiled, encoding="utf-8")
    return HTMLResponse(
        compiled,
        headers={"Content-Disposition": 'attachment; filename="student_trainer.html"'},
    )


async def api_connection(request: Request) -> Response:
    try:
        if request.method == "POST":
            return JSONResponse(await asyncio.to_thread(save_settings, await request.json()))
        return JSONResponse(public_settings())
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


async def api_models(request: Request) -> Response:
    try:
        config = settings()
        result = await asyncio.to_thread(provider_request, config, "/models")
        return JSONResponse({"models": [item["id"] for item in result.get("data", []) if isinstance(item.get("id"), str)]})
    except (ValueError, KeyError) as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


async def api_demo_showcase(request: Request) -> JSONResponse:
    cases = load_demo_showcase_cases()
    if not cases:
        return JSONResponse({"error": "Демо-кейсы ещё не собраны."}, status_code=404)
    record("demo_showcase_opened", casesCount=len(cases))
    return JSONResponse({"cases": cases})


async def api_export_showcase(request: Request) -> Response:
    try:
        compiled = await asyncio.to_thread(compile_demo_showcase_html)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=404)
    showcase_file = BASE_DIR / "демо_стенд_для_проверяющих.html"
    showcase_file.write_text(compiled, encoding="utf-8")
    return HTMLResponse(
        compiled,
        headers={"Content-Disposition": 'attachment; filename="demo_showcase_uchus.html"'},
    )


async def api_demo(request: Request) -> Response:
    cases = load_demo_showcase_cases()
    if cases:
        first_trainer = json.loads(json.dumps(cases[0]["trainer"]))
        record("demo_opened", demo=True, showcase=True, caseId=cases[0].get("id"))
        return JSONResponse({"trainer": first_trainer, "cases": cases})
    source = json.loads((PIPELINE_DIR / "06_mkt_8class_tasks_fixed.json").read_text(encoding="utf-8"))
    trainer = normalize_trainer_package(source, source, source)
    run_id = new_run()
    trainer["meta"].update({"runId": run_id, "demo": True, "model": "Готовый пример", "reviewed": False,
        "aiNotice": "Демонстрационный пример • Требует проверки", "source": "Готовый пример МКТ; новый запрос к ИИ не выполнялся"})
    write_json(baseline_path(run_id), trainer)
    write_json(LATEST_JSON_PATH, trainer)
    record("demo_opened", runId=run_id, demo=True)
    return JSONResponse(trainer)


async def api_baseline(request: Request) -> Response:
    try:
        path = baseline_path(request.path_params["run_id"])
        return JSONResponse(json.loads(path.read_text(encoding="utf-8")))
    except (ValueError, OSError):
        return JSONResponse({"error": "Исходный снимок отсутствует."}, status_code=404)


async def api_journal(request: Request) -> Response:
    path = DATA_DIR / "events.jsonl"
    return Response(path.read_text(encoding="utf-8") if path.exists() else "", media_type="application/x-ndjson",
                    headers={"Content-Disposition": 'attachment; filename="generation_journal.jsonl"'})


class LocalOriginMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        origin = request.headers.get("origin")
        if request.url.path.startswith("/api/"):
            if request.headers.get("sec-fetch-site") == "cross-site" or origin and origin != str(request.base_url).rstrip("/"):
                return JSONResponse({"error": "Откройте студию на локальном адресе сервера."}, status_code=403)
            if request.method == "POST" and request.url.path != "/api/parse-file" and not request.headers.get("content-type", "").startswith("application/json"):
                return JSONResponse({"error": "Ожидается JSON."}, status_code=415)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Cache-Control"] = "no-store"
        return response


from contextlib import asynccontextmanager

@asynccontextmanager
async def lifespan(app: Starlette):
    yield


app = Starlette(
    debug=False,
    lifespan=lifespan,
    routes=[
        Route("/", homepage, methods=["GET"]),
        Route("/trainer", homepage, methods=["GET"]),
        Route("/index.html", homepage, methods=["GET"]),
        Route("/api/state", api_state, methods=["GET"]),
        Route("/api/parse-file", api_parse_file, methods=["POST"]),
        Route("/api/parse-sample", api_parse_sample, methods=["POST"]),
        Route("/api/sample-preview/{kind}", api_sample_preview, methods=["GET"]),
        Route("/api/tts", api_tts, methods=["POST"]),
        Route("/api/generate-stream", api_generate_stream, methods=["POST"]),
        Route("/api/save-edits", api_save_edits, methods=["POST"]),
        Route("/api/export-html", api_export_html, methods=["POST"]),
        Route("/api/connection", api_connection, methods=["GET", "POST"]),
        Route("/api/models", api_models, methods=["GET"]),
        Route("/api/demo", api_demo, methods=["POST"]),
        Route("/api/demo-showcase", api_demo_showcase, methods=["GET"]),
        Route("/api/export-showcase", api_export_showcase, methods=["GET", "POST"]),
        Route("/api/baseline/{run_id}", api_baseline, methods=["GET"]),
        Route("/api/journal", api_journal, methods=["GET"]),
    ],
)
app.add_middleware(LocalOriginMiddleware)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])

if __name__ == "__main__":
    print("Запуск сервиса «Тренажёр за 15 минут (Конвейер из 4 видов ИИ-моделей)» на http://127.0.0.1:8765 ...")
    uvicorn.run(app, host="127.0.0.1", port=8765, log_level="info")
