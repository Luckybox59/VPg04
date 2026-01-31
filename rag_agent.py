from __future__ import annotations

import os
import re
import time
import json
from dataclasses import dataclass
from typing import Any, Iterable, Optional

import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pinecone import Pinecone, ServerlessSpec


URL_RE = re.compile(r"(https?://[^\s<>\]\)\"']+)", re.IGNORECASE)
PINECONE_INDEX_ALLOWED_RE = re.compile(r"[^a-z0-9-]+")


def _normalize_pinecone_index_name(name: str) -> str:
    normalized = name.strip().lower()
    normalized = PINECONE_INDEX_ALLOWED_RE.sub("-", normalized)
    normalized = re.sub(r"-{2,}", "-", normalized).strip("-")
    return normalized


@dataclass(frozen=True)
class RagAgentConfig:
    gptunnel_api_key: str
    gptunnel_base_url: str
    chat_model: str
    embedding_model: str

    pinecone_api_key: str
    pinecone_index_name: str
    pinecone_namespace: str
    pinecone_cloud: str
    pinecone_region: str
    pinecone_metric: str
    pinecone_dim: int

    chunk_size: int
    chunk_overlap: int
    top_k: int

    url_fetch_timeout_s: int
    url_user_agent: str
    cbr_daily_url: str

    @staticmethod
    def from_env(load_env_file: bool = True) -> "RagAgentConfig":
        if load_env_file:
            load_dotenv()

        def req(name: str) -> str:
            value = os.getenv(name)
            if not value:
                raise ValueError(f"Missing required env var: {name}")
            return value

        def opt_int(name: str, default: int) -> int:
            value = os.getenv(name)
            if value is None or value == "":
                return default
            return int(value)

        def opt_str(name: str, default: str) -> str:
            value = os.getenv(name)
            if value is None or value == "":
                return default
            return value

        raw_index_name = opt_str("PINECONE_INDEX_NAME", "nemo")
        pinecone_index_name = _normalize_pinecone_index_name(raw_index_name)
        if not pinecone_index_name:
            raise ValueError(
                "Invalid PINECONE_INDEX_NAME after normalization. "
                "Pinecone index names must be lowercase alphanumeric or '-'."
            )

        return RagAgentConfig(
            gptunnel_api_key=req("GPTUNNEL_API_KEY"),
            gptunnel_base_url=opt_str("GPTUNNEL_BASE_URL", "https://gptunnel.ru/v1/"),
            chat_model=opt_str("CHAT_MODEL", "gpt-4o-mini"),
            embedding_model=opt_str("EMBEDDING_MODEL", "text-embedding-3-small"),
            pinecone_api_key=req("PINECONE_API_KEY"),
            pinecone_index_name=pinecone_index_name,
            pinecone_namespace=opt_str("PINECONE_NAMESPACE", "default"),
            pinecone_cloud=opt_str("PINECONE_CLOUD", "aws"),
            pinecone_region=opt_str("PINECONE_REGION", "us-east-1"),
            pinecone_metric=opt_str("PINECONE_METRIC", "cosine"),
            pinecone_dim=opt_int("PINECONE_DIM", 1536),
            chunk_size=opt_int("CHUNK_SIZE", 1000),
            chunk_overlap=opt_int("CHUNK_OVERLAP", 150),
            top_k=opt_int("TOP_K", 6),
            url_fetch_timeout_s=opt_int("URL_FETCH_TIMEOUT_S", 20),
            url_user_agent=opt_str(
                "URL_USER_AGENT", "Mozilla/5.0 (compatible; RagAgent/1.0)"
            ),
            cbr_daily_url=opt_str(
                "CBR_DAILY_URL", "https://www.cbr-xml-daily.ru/daily_json.js"
            ),
        )


class ExternalAPIClientStub:
    def call(self, *_: Any, **__: Any) -> dict[str, Any]:
        return {"ok": True, "note": "stub"}


class CbrDailyRatesClient:
    def __init__(self, *, url: str, timeout_s: int = 15) -> None:
        self._url = url
        self._timeout_s = timeout_s
        self._cached_at: float = 0.0
        self._cached: Optional[dict[str, Any]] = None

    def get_daily(self, *, cache_ttl_s: int = 3600) -> dict[str, Any]:
        now = time.time()
        if self._cached and (now - self._cached_at) < cache_ttl_s:
            return self._cached

        resp = requests.get(self._url, timeout=self._timeout_s)
        resp.raise_for_status()
        data = resp.json()
        self._cached = data
        self._cached_at = now
        return data


def _extract_amount(text: str) -> Optional[float]:
    m = re.search(r"(?P<num>\d+(?:[.,]\d+)?)", text)
    if not m:
        return None
    return float(m.group("num").replace(",", "."))


def _safe_json_loads(s: str) -> Optional[dict[str, Any]]:
    s = s.strip()
    if not s:
        return None
    try:
        return json.loads(s)
    except Exception:
        pass
    m = re.search(r"\{.*\}", s, re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


class RagAgent:
    def __init__(
        self,
        config: Optional[RagAgentConfig] = None,
        *,
        external_api_client: Optional[ExternalAPIClientStub] = None,
    ) -> None:
        self.config = config or RagAgentConfig.from_env(load_env_file=True)
        self.external_api_client = external_api_client or ExternalAPIClientStub()
        self._cbr = CbrDailyRatesClient(url=self.config.cbr_daily_url)

        self._pc = Pinecone(api_key=self.config.pinecone_api_key)
        self._ensure_pinecone_index()

        self._embeddings = OpenAIEmbeddings(
            model=self.config.embedding_model,
            api_key=self.config.gptunnel_api_key,
            base_url=self.config.gptunnel_base_url,
        )
        self._llm = ChatOpenAI(
            model=self.config.chat_model,
            api_key=self.config.gptunnel_api_key,
            base_url=self.config.gptunnel_base_url,
        )

        self._index = self._pc.Index(self.config.pinecone_index_name)
        self._vectorstore = PineconeVectorStore(
            index=self._index,
            embedding=self._embeddings,
            namespace=self.config.pinecone_namespace,
        )

        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
        )

    # -------------------------
    # LLM routing (fx vs rag)
    # -------------------------
    def _route_message(self, message: str) -> dict[str, Any]:
        system = (
            "Ты — роутер инструментов. Верни ТОЛЬКО JSON без пояснений.\n"
            "Если пользователь спрашивает про курс/конвертацию валют — intent=fx.\n"
            "Иначе intent=rag.\n"
            "\n"
            "JSON схема:\n"
            "{\n"
            '  "intent": "fx" | "rag",\n'
            '  "amount": number | null,\n'
            '  "base": string | null,\n'
            '  "quote": string | null\n'
            "}\n"
            "\n"
            "Правила:\n"
            "- base/quote — ISO 4217 коды (например USD, EUR, DZD, RUB).\n"
            "- Если пользователь говорит 'сколько стоит <валюта>' без уточнения — считаем quote=RUB, amount=1.\n"
            "- Если пользователь говорит 'курс рубля к <валюта>' — base=RUB, quote=<валюта>, amount=1.\n"
            "- Если amount не указан — ставь 1.\n"
            "- Поддерживай обе стороны: '<валюта> в рубли' и 'рубли в <валюта>'.\n"
            "- Если не уверен в валюте — intent=rag.\n"
        )
        user = f"Сообщение:\n{message}"
        router_llm = self._llm.bind(response_format={"type": "json_object"})
        resp = router_llm.invoke([("system", system), ("user", user)])
        data = _safe_json_loads(getattr(resp, "content", "") or "")
        return data or {"intent": "rag", "amount": None, "base": None, "quote": None}

    # -------------------------
    # FX tool (CBR)
    # -------------------------
    def _fx_convert(self, *, amount: float, base: str, quote: str) -> str:
        base = base.strip().upper()
        quote = quote.strip().upper()

        data = self._cbr.get_daily()
        date = data.get("Date") or data.get("Timestamp") or ""
        valute: dict[str, Any] = data.get("Valute") or {}

        def rub_per_unit(code: str) -> float:
            if code == "RUB":
                return 1.0
            v = valute.get(code)
            if not v:
                raise KeyError(code)
            value = float(v["Value"])
            nominal = float(v.get("Nominal", 1))
            return value / nominal

        try:
            base_to_rub = rub_per_unit(base)
            quote_to_rub = rub_per_unit(quote)
        except KeyError as missing:
            code = str(missing).strip("'")
            return (
                f"Не нашёл валюту {code} в данных ЦБ РФ. "
                "Попробуй переформулировать (например, 'курс алжирского динара к рублю')."
            )

        amount_in_rub = amount * base_to_rub
        amount_in_quote = amount_in_rub / quote_to_rub

        def fmt_num(x: float, digits: int) -> str:
            return f"{x:,.{digits}f}".replace(",", " ").replace(".", ",")

        total_str = fmt_num(amount_in_quote, 4 if quote != "RUB" else 2)
        rate_str = fmt_num(base_to_rub / quote_to_rub, 6)
        return (
            f"{amount:g} {base} ≈ {total_str} {quote}\n"
            f"Курс: 1 {base} ≈ {rate_str} {quote} (ЦБ РФ){' на ' + date if date else ''}"
        )

    # -------------------------
    # Pinecone: create/read/write/search
    # -------------------------
    def _ensure_pinecone_index(self) -> None:
        name = self.config.pinecone_index_name
        if self._pc.has_index(name):
            return

        self._pc.create_index(
            name=name,
            dimension=self.config.pinecone_dim,
            metric=self.config.pinecone_metric,
            spec=ServerlessSpec(
                cloud=self.config.pinecone_cloud, region=self.config.pinecone_region
            ),
        )

        deadline = time.time() + 120
        while time.time() < deadline:
            try:
                desc = self._pc.describe_index(name)
                if getattr(desc, "status", None) and getattr(desc.status, "ready", None):
                    return
                if isinstance(getattr(desc, "status", None), dict) and desc.status.get(
                    "ready"
                ):
                    return
            except Exception:
                pass
            time.sleep(2)
        raise TimeoutError(f"Pinecone index '{name}' was not ready within 120s")

    def upsert_documents(self, documents: list[Document]) -> list[str]:
        return self._vectorstore.add_documents(documents)

    def search(self, query: str, *, top_k: Optional[int] = None) -> list[Document]:
        k = top_k or self.config.top_k
        return self._vectorstore.similarity_search(query, k=k)

    def fetch_by_ids(self, ids: Iterable[str]) -> dict[str, Any]:
        return self._index.fetch(
            ids=list(ids),
            namespace=self.config.pinecone_namespace,
        )

    # -------------------------
    # URL ingestion
    # -------------------------
    def extract_urls(self, text: str) -> list[str]:
        return [m.group(1).rstrip(".,;:") for m in URL_RE.finditer(text)]

    def ingest_url(self, url: str) -> list[str]:
        doc = self._load_url_as_document(url)
        chunks = self._split_documents([doc])
        return self.upsert_documents(chunks)

    def ingest_urls_from_message(self, message: str) -> list[str]:
        ids: list[str] = []
        for url in self.extract_urls(message):
            ids.extend(self.ingest_url(url))
        return ids

    def _load_url_as_document(self, url: str) -> Document:
        headers = {"User-Agent": self.config.url_user_agent}
        resp = requests.get(url, headers=headers, timeout=self.config.url_fetch_timeout_s)
        resp.raise_for_status()

        soup = BeautifulSoup(resp.text, "html.parser")
        title = (soup.title.string or "").strip() if soup.title else ""
        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()
        text = soup.get_text(separator="\n", strip=True)

        return Document(
            page_content=text,
            metadata={
                "source": url,
                "source_url": url,
                "title": title,
            },
        )

    def _split_documents(self, docs: list[Document]) -> list[Document]:
        split_docs = self._splitter.split_documents(docs)
        for i, d in enumerate(split_docs):
            d.metadata = dict(d.metadata or {})
            d.metadata["chunk_index"] = i
        return split_docs

    # -------------------------
    # RAG answering (stateless)
    # -------------------------
    def answer(self, message: str) -> str:
        urls = self.extract_urls(message)
        question = URL_RE.sub("", message).strip()
        if urls:
            for url in urls:
                self.ingest_url(url)
            if not question:
                question = "Сделай краткое резюме страницы и перечисли ключевые факты."
        else:
            route = self._route_message(message)
            if (route.get("intent") or "").lower() == "fx":
                base = (route.get("base") or "").strip() or ""
                quote = (route.get("quote") or "").strip() or ""
                if not base:
                    return "Не понял, о какой валюте речь. Спроси, например: 'курс алжирского динара к рублю'."
                if not quote:
                    quote = "RUB"
                amount = route.get("amount")
                try:
                    amount_f = float(amount) if amount is not None else 1.0
                except Exception:
                    amount_f = _extract_amount(message) or 1.0
                if amount_f <= 0:
                    amount_f = 1.0
                return self._fx_convert(amount=amount_f, base=base, quote=quote)

        context_docs = self.search(question)
        context = "\n\n---\n\n".join(
            f"Источник: {d.metadata.get('source_url', d.metadata.get('source', ''))}\n"
            f"{d.page_content}"
            for d in context_docs
        )

        system = (
            "Ты — RAG-ассистент. Отвечай на русском. "
            "Используй контекст, не придумывай факты. "
            "Если данных недостаточно, скажи чего не хватает."
        )
        user = f"Вопрос:\n{question}\n\nКонтекст:\n{context}"

        return self._llm.invoke([("system", system), ("user", user)]).content
