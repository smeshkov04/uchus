import ctypes
import hashlib
import json
import math
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import requests

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "pipeline" / "studio_records"
LOCK = threading.RLock()
DEFAULTS = {"provider": "local", "baseUrl": "http://127.0.0.1:8090/v1", "model": "qwen3.5-9b"}


def now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with LOCK:
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(path)


class Blob(ctypes.Structure):
    _fields_ = [("size", ctypes.c_ulong), ("data", ctypes.POINTER(ctypes.c_ubyte))]


def protect(data, decrypt=False):
    if os.name != "nt":
        raise ValueError("Сохранение ключа поддерживается только в Windows. Используйте переменную окружения TRAINER_API_KEY.")
    buffer = ctypes.create_string_buffer(data)
    source = Blob(len(data), ctypes.cast(buffer, ctypes.POINTER(ctypes.c_ubyte)))
    target = Blob()
    operation = ctypes.windll.crypt32.CryptUnprotectData if decrypt else ctypes.windll.crypt32.CryptProtectData
    if not operation(ctypes.byref(source), None, None, None, None, 1, ctypes.byref(target)):
        raise ValueError("Не удалось открыть защищённые настройки Windows.")
    try:
        return ctypes.string_at(target.data, target.size)
    finally:
        ctypes.windll.kernel32.LocalFree(target.data)


def settings():
    path = DATA_DIR / "connection.bin"
    with LOCK:
        config = json.loads(protect(path.read_bytes(), True)) if path.exists() else dict(DEFAULTS)
    if not config.get("apiKey"):
        config["apiKey"] = os.getenv("TRAINER_API_KEY", "")
    return config


def public_settings():
    config = settings()
    return {**{key: config.get(key, "") for key in DEFAULTS}, "hasKey": bool(config.get("apiKey"))}


def save_settings(body):
    previous = settings()
    config = {key: str(body.get(key, previous.get(key, ""))).strip() for key in DEFAULTS}
    if config["provider"] not in ("local", "openrouter", "compatible"):
        raise ValueError("Выберите поддерживаемый провайдер.")
    if config["provider"] == "openrouter":
        config["baseUrl"] = "https://openrouter.ai/api/v1"
    config["baseUrl"] = config["baseUrl"].rstrip("/")
    parsed = urlparse(config["baseUrl"])
    if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("Укажите адрес API без пароля и параметров запроса.")
    if parsed.scheme != "https" and parsed.hostname not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError("Для внешнего API требуется HTTPS.")
    if not config["model"]:
        raise ValueError("Укажите модель.")
    same = config["baseUrl"] == previous.get("baseUrl") and config["provider"] == previous.get("provider")
    config["apiKey"] = str(body.get("apiKey") or (previous.get("apiKey", "") if same else ""))
    if body.get("clearKey"):
        config["apiKey"] = ""
    encrypted = protect(json.dumps(config).encode())
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with LOCK:
        temporary = DATA_DIR / "connection.tmp"
        temporary.write_bytes(encrypted)
        temporary.replace(DATA_DIR / "connection.bin")
    return public_settings()


def provider_request(config, endpoint, payload=None):
    headers = {"Content-Type": "application/json"}
    if config.get("apiKey"):
        headers["Authorization"] = "Bearer " + config["apiKey"]
    if config["provider"] == "openrouter" and not config.get("apiKey"):
        raise ValueError("Сохраните API-ключ OpenRouter в настройках.")
    try:
        with requests.Session() as session:
            session.trust_env = False
            response = session.request("POST" if payload is not None else "GET", config["baseUrl"] + endpoint,
                                       headers=headers, json=payload, timeout=(10, 180), allow_redirects=False)
        if response.status_code != 200:
            raise ValueError(f"API вернул HTTP {response.status_code}. Проверьте ключ, модель и доступный баланс.")
        return response.json()
    except requests.Timeout:
        if config["provider"] == "local":
            raise ValueError("Локальная модель не успела ответить за 3 минуты. Возможно, она занята другим запросом. Дождитесь его завершения и повторите.") from None
        raise ValueError("Облачный сервис не ответил за 3 минуты. Повторите запрос позже.") from None
    except requests.ConnectionError:
        if config["provider"] == "local":
            raise ValueError("Локальный сервер модели остановился или недоступен. Повторите генерацию: встроенная модель запустится автоматически. Для своего сервера проверьте, что он запущен.") from None
        raise ValueError("Не удалось соединиться с облачным сервисом. Проверьте адрес и подключение к интернету.") from None
    except requests.RequestException:
        raise ValueError("Не удалось выполнить запрос к выбранной модели. Проверьте настройки подключения.") from None


def validate_trainer(trainer, count=None):
    if not isinstance(trainer, dict) or not isinstance(trainer.get("meta"), dict):
        raise ValueError("Некорректная структура тренажёра.")
    for field in ("summary", "flashcards", "questions"):
        if not isinstance(trainer.get(field), list):
            raise ValueError(f"Отсутствует список {field}.")
    questions = trainer["questions"]
    if not 1 <= len(questions) <= 20 or count is not None and len(questions) != count:
        raise ValueError("Модель вернула неверное количество заданий. Повторите генерацию.")
    ids = set()
    for question in questions:
        if not isinstance(question, dict) or not question.get("prompt") or not question.get("explanation"):
            raise ValueError("У каждого задания должны быть условие и объяснение.")
        identity = question.get("id")
        if not isinstance(identity, int) or identity in ids:
            raise ValueError("Номера заданий должны быть уникальными числами.")
        ids.add(identity)
        if question.get("type") == "numeric":
            value = question.get("correctNumber")
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError("Некорректный числовой ответ.")
        elif question.get("type") == "single":
            options = question.get("options")
            answer = question.get("correctIndex")
            if not isinstance(options, list) or not 2 <= len(options) <= 6 or not all(isinstance(item, str) and item.strip() for item in options):
                raise ValueError("Некорректные варианты ответа.")
            if type(answer) is not int or not 0 <= answer < len(options):
                raise ValueError("Правильный вариант ответа не указан.")
        else:
            raise ValueError("Неизвестный тип задания.")
    for card in trainer["flashcards"]:
        if not isinstance(card, dict) or not card.get("front") or not card.get("back"):
            raise ValueError("Карточка должна содержать вопрос и ответ.")
    return trainer


def record(event, **details):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with LOCK, (DATA_DIR / "events.jsonl").open("a", encoding="utf-8") as output:
        output.write(json.dumps({"at": now(), "event": event, **details}, ensure_ascii=False) + "\n")


def new_run():
    return uuid.uuid4().hex


def baseline_path(run_id):
    if not re_valid_id(run_id):
        raise ValueError("У тренажёра нет сохранённого прогона. Откройте демо или создайте новый.")
    return DATA_DIR / (run_id + ".json")


def re_valid_id(value):
    return isinstance(value, str) and len(value) == 32 and all(char in "0123456789abcdef" for char in value)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
