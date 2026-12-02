# Образ OnlineLawyer: один образ для REST API, бота пользователей и бота юристов
# (какой процесс запускать — задаёт command в docker-compose.yml).
FROM python:3.10-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Сначала CPU-сборка PyTorch: без CUDA-библиотек образ меньше на несколько ГБ,
# GPU для инференса эмбеддингов не нужен (основная модель — облачный Gemini).
# Индекс PyTorch — только дополнительный: с него берётся сам torch (+cpu),
# а зависимости — с PyPI. Иначе pip может взять с урезанного зеркала PyTorch
# sdist какой-нибудь зависимости и не найти там инструментов для её сборки.
COPY requirements.txt .
RUN pip install --only-binary=:all: torch==2.7.0+cpu \
      --extra-index-url https://download.pytorch.org/whl/cpu \
 && grep -vE '^(torch|triton|nvidia-)' requirements.txt > /tmp/requirements.txt \
 && pip install -r /tmp/requirements.txt gunicorn==23.0.0

# Непривилегированный пользователь
RUN useradd --create-home --uid 1000 app \
 && mkdir -p /app/db /home/app/.my_models \
 && chown -R app:app /app /home/app/.my_models
COPY --chown=app:app . .
USER app

# Общие настройки контейнеров; секреты (токены, ключи) передаются через .env
ENV TELEGRAM_DB_PATH=/app/db/telegram_data_base.db \
    DJANGO_DB_PATH=/app/db/db.sqlite3 \
    EMBED_BACKEND=onnx-int8 \
    DJANGO_DEBUG=0

EXPOSE 8000

CMD ["gunicorn", "OnlineLawyer.wsgi:application", "--bind", "0.0.0.0:8000", \
     "--workers", "1", "--threads", "4", "--timeout", "600"]
