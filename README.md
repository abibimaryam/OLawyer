# ⚖️ OnlineLawyer — юридический консультант в Telegram

Telegram-бот для первичной юридической консультации по законодательству **Республики Узбекистан**.
На вопрос пользователя отвечает цепочка LLM-агентов: они ищут нужные нормы в базе законов (RAG) и в интернете. Если ответа ИИ мало, вопрос можно передать живому юристу. Юрист работает через отдельного бота.

> ⚠️ Ответы ИИ носят справочный характер и не заменяют консультацию юриста.

---

## ✨ Возможности

**Бот для пользователей** (`main.py`)
- регистрация и вход (`/register`, `/login`, `/logout`)
- вопрос ИИ-консультанту (`/ask_AI`), в ответе указаны источники
- вопрос живому юристу (`/ask_lawyer`)
- автоматическая доставка ответов и исправлений от юристов
- перезапуск сессии (`/restart_session`), отмена (`/cancel`), справка (`/help`)

**REST API** (`api/`)
- `POST /api/ask` — вопрос → вердикт, риски, источники (заголовок `X-API-Key`)
- `GET /api/health` — готовность сервиса
- `GET /api/metrics`, `GET /api/metrics/prometheus` — мониторинг: задержка, ошибки, память, CPU, дрейф качества поиска

**Бот для юристов** (`run2.py`)
- вход по логину и паролю
- очередь вопросов пользователей: взять вопрос и ответить (`/takequestion`)
- просмотр диалогов пользователей с ИИ (`/aichats`)
- исправление ответа ИИ, которое уходит пользователю

---

## 🧩 Как устроен ответ ИИ

Агенты из `agents.py` работают по очереди:

| # | Агент | Что делает |
|---|-------|-----------|
| 1 | 🗣️ **Интервьюер** | уточняет у пользователя детали ситуации |
| 2 | 📊 **Аналитик** | превращает диалог в структурированное описание дела |
| 3 | ⚖️ **Юрист** | получает 5 ближайших фрагментов законов из векторного индекса (RAG) и готовит заключение; при необходимости дополнительно ищет в базе и в вебе (DuckDuckGo) |
| 4 | 📉 **Оценщик рисков** | оценивает риски и вероятный исход |
| 5 | 🔍 **Проверяющий** | проверяет вердикт и риски; если проверка не пройдена — шаги 3–5 повторяются (до 3 попыток) |

Конвейер собран в `pipeline.py` и общий для бота, API и бенчмарков. Агент-интервьюер (`create_interviewer`) пока не подключён: вопрос пользователя сразу передаётся аналитику.
Все диалоги с ИИ сохраняются (`ai_conversations.py`), юристы видят их и могут исправить.

---

## 🛠 Технологии

- **Python 3.10+**
- **LLM:** Google Gemini (по умолчанию `gemini-2.5-flash`) через LlamaIndex
- **RAG:** LlamaIndex + эмбеддинги `sberbank-ai/sbert_large_mt_nlu_ru`, индекс лежит в `vector_index/`
- **Оптимизация:** ONNX Runtime, динамическое квантование INT8 (`embeddings_onnx.py`)
- **API и мониторинг:** Django REST Framework, psutil, формат Prometheus
- **Развёртывание:** Docker, docker-compose, GitHub Actions (CI + сборка образа в GHCR)
- **Парсинг PDF:** LlamaParse (нужен только для пересборки индекса)
- **Telegram:** `python-telegram-bot` (пользовательский бот), `aiogram` (бот юристов)
- **Хранение:** Django + SQLite для учётных записей, SQLite (`telegram_data_base.db`) для вопросов и ответов

---

## 📁 Структура проекта

```
OLawyer/
├── main.py                 # запуск пользовательского бота + доставка ответов юристов
├── run2.py                 # бот для юристов
├── agents.py               # LLM-агенты и RAG
├── pipeline.py             # конвейер агентов с замером времени этапов
├── embeddings_onnx.py      # экспорт модели эмбеддингов в ONNX + INT8
├── ai_conversations.py     # хранение диалогов с ИИ и исправлений
├── api/                    # REST API и метрики
├── benchmarks/             # бенчмарки и тест на prompt injection (results/ — результаты)
├── telegram_bot/           # обработчики пользовательского бота (auth, requests, session…)
├── users/                  # Django-приложение: модель пользователя
├── OnlineLawyer/           # настройки Django
├── vector_index/           # готовый векторный индекс законодательства
└── tests/                  # тесты
```

---

## 🚀 Установка и запуск

### 1. Клонирование и зависимости

```bash
git clone https://github.com/abibimaryam/OnlineLawyer
cd OnlineLawyer
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Файл `.env`

Создайте в корне проекта файл `.env`:

```env
# LLM
GEMINI_API_KEY=ваш_ключ            # https://aistudio.google.com/apikey
GEMINI_MODEL=gemini-2.5-flash      # необязательно

# Telegram (токены выдаёт @BotFather)
USER_BOT_TOKEN=токен_бота_для_пользователей
LAWYER_BOT_TOKEN=токен_бота_для_юристов

# Вход в бот юристов (по умолчанию lawyer / lawyer, обязательно смените)
LAWYER_LOGIN=lawyer
LAWYER_PASSWORD=надёжный_пароль

# Нужен только для пересборки индекса из PDF
LLAMA_CLOUD_API_KEY=ваш_ключ

# REST API: ключ для заголовка X-API-Key
API_KEY=длинный_случайный_ключ

# Модель эмбеддингов: torch (по умолчанию) | onnx | onnx-int8
EMBED_BACKEND=onnx-int8
```

### 3. База данных

```bash
python manage.py migrate
```

### 4. Запуск

Каждого бота запускайте в отдельном терминале:

```bash
python main.py   # бот для пользователей (заодно поднимает Django-сервер)
python run2.py   # бот для юристов
```

> При первом запросе к ИИ скачивается модель эмбеддингов (больше 1 ГБ) в `~/.my_models/`.

### 5. Оптимизированная модель (ONNX INT8)

```bash
python embeddings_onnx.py export      # ~1,5 мин: FP32 (1,6 ГБ) и INT8 (0,4 ГБ) в ~/.my_models/sbert_onnx
```

Затем `EMBED_BACKEND=onnx-int8` в `.env`. На CPU (i5-12450H) задержка эмбеддинга запроса снижается с 111 до 15 мс (×7), модель — с 1629 до 409 МБ. Векторы INT8 совпадают с исходными с косинусом 0.994, индекс пересобирать не нужно. Подробнее — `benchmarks/results/`.

---

## 🌐 REST API

API поднимается вместе с `python main.py` (или отдельно: `python manage.py runserver`).

```bash
curl -X POST http://127.0.0.1:8000/api/ask      -H "X-API-Key: $API_KEY" -H "Content-Type: application/json"      -d '{"question": "Меня уволили без предупреждения, законно ли это?"}'

curl http://127.0.0.1:8000/api/health
curl http://127.0.0.1:8000/api/metrics
```

Ответ `/api/ask` содержит вердикт, риски, источники, результат проверки и время каждого этапа.
Частота запросов ограничена (`API_ASK_RATE`, по умолчанию `10/min`).

---

## 🐳 Docker

```bash
docker compose --profile setup run --rm onnx-export   # один раз: модель INT8 в том models
docker compose up -d --build                            # api (gunicorn, :8000) + user-bot + lawyer-bot
```

Один образ на три сервиса, PyTorch — CPU-сборка. SQLite-базы и модели лежат в томах `db` и `models`, секреты берутся из `.env`.

---

## 📊 Бенчмарки

```bash
pip install -r benchmarks/requirements.txt
python benchmarks/bench_embeddings.py   # PyTorch vs ONNX FP32 vs ONNX INT8 на CPU
python benchmarks/bench_pipeline.py     # время этапов конвейера (тратит квоту Gemini)
python benchmarks/bench_injection.py    # устойчивость к prompt injection (тратит квоту Gemini)
```

Таблицы, JSON и графики сохраняются в `benchmarks/results/`.

---

## 📚 Пересборка индекса законов

Индекс уже лежит в `vector_index/`. Чтобы собрать его заново:

1. положите PDF с текстами законов в папку `data/`;
2. удалите папку `vector_index/`;
3. сделайте запрос к ИИ. Индекс соберётся автоматически через LlamaParse (нужен `LLAMA_CLOUD_API_KEY`).

---

## 🧪 Тесты и CI

GitHub Actions (`.github/workflows/ci.yml`) на каждый push запускает `manage.py check` и `pytest`, затем собирает Docker-образ; на `main` образ публикуется в `ghcr.io`.

```bash
PYTHONPATH=. pytest
```

Windows (PowerShell):

```powershell
$env:PYTHONPATH="."; pytest
```
