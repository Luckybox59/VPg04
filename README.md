# VPg04 RAG Agent (Pinecone + GPTunnel)

Минимальный RAG-агент (пока без Telegram), который умеет:
- индексировать содержимое URL (скачать страницу → вытащить текст → чанки → Pinecone)
- отвечать на вопросы с поиском по Pinecone (RAG)
- определять запросы про курс валют и получать курсы из ЦБ РФ (`daily_json`)

## Требования
- Python 3.11.9
- Pinecone API key
- GPTunnel API key (OpenAI-compatible)

## Установка
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Настройка окружения
1) Скопируй пример:
```bash
copy .env.example .env
```
2) Заполни в `.env`:
- `GPTUNNEL_API_KEY`
- `PINECONE_API_KEY`

Примечания:
- Индекс Pinecone создаётся автоматически при старте (если его нет).
- Имя индекса Pinecone должно быть в нижнем регистре (например `nemo`).

## Запуск
```bash
python main.py
```

## Примеры запросов
### URL + RAG
- `прочитай https://example.com и кратко перескажи`
- `https://example.com что там про pricing?`

### Курсы валют (ЦБ РФ)
- `сколько стоит оманский реал?`
- `10 евро в рублях`
- `1000 рублей в евро`
- `курс рубля к доллару`

## Файлы
- `rag_agent.py` — логика агента (Pinecone, URL ingest, LLM-router, FX tool)
- `main.py` — простой CLI для ручной проверки

