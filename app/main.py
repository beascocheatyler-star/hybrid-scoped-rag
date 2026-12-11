"""FastAPI application: upload and tag documents, then chat within their scope."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.upload_limits import read_capped, too_big_reason
from app.api_v2 import create_v2_router
from app.config import get_settings
from app.core.embedding import get_embedder
from app.core.engine import ChatEngine, LLMUnavailableError
from app.core.llm import get_llm, provider_name
from app.core.local_llm import LOCAL_MODEL_NAME
from app.core.extract import SUPPORTED_EXTENSIONS, ExtractionError
from app.core.guard import classify
from app.core.metadata import InvalidFilterError, ScopeFilter
from app.core.persona import PRESETS, Persona, PersonaStore
from app.core.notebooks import SourceLimitError
from app.core.services import build_services
from app.core.store import DuplicateDocumentError
from app.schemas import (
    ChatRequest,
    ChatResponse,
    DocumentModel,
    FacetsResponse,
    MetadataRequest,
    PersonaModel,
    PresetRequest,
    RetrievalInfo,
    SearchHitModel,
    SearchRequest,
    SearchResponse,
    StatusResponse,
    UploadResponse,
)

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
)
logger = logging.getLogger(__name__)

WEB_DIR = Path(__file__).resolve().parent.parent / "web"

settings = get_settings()
embedder = get_embedder(settings.embedding_backend, settings.embedding_dimensions)
# SQLite-backed notebooks (M1). The v1 /api/* routes operate on the Default
# notebook, so existing clients keep working unchanged; /api/v2 addresses any
# notebook. A legacy corpus.json is imported into the Default notebook once.
services = build_services(settings, embedder)
registry = services.registry
jobs = services.jobs
store = registry.default_store()
personas = PersonaStore(settings.data_dir)
engine = ChatEngine(settings=settings, store=store)

app = FastAPI(
    title="Hybrid Scoped RAG",
    description=(
        "Retrieval-augmented chat with two guarantees: **hybrid retrieval** "
        "(BM25 + dense vectors fused by Reciprocal Rank Fusion) so questions "
        "match by wording *and* by meaning, and **scoped retrieval** (metadata "
        "filters applied before scoring) so the bot can only ever see the slice "
        "of the corpus you allow."
    ),
    version="2.0.0",
)


@app.exception_handler(LLMUnavailableError)
async def _llm_unavailable_handler(_request, exc: LLMUnavailableError):
    # 503: the service is fine, its upstream dependency is not.
    return JSONResponse(status_code=503, content={"detail": str(exc)})


@app.exception_handler(InvalidFilterError)
async def _invalid_filter_handler(_request, exc: InvalidFilterError):
    return JSONResponse(status_code=400, content={"detail": str(exc)})


def _parse_scope(
    raw_scope, doc_ids: Optional[List[str]]
) -> Optional[ScopeFilter]:
    """Build a ScopeFilter, turning a bad filter into a 400 rather than a 500.

    ``doc_ids=None`` means every document; ``doc_ids=[]`` means none selected,
    which yields an empty scope (EMPTY_SCOPE refusal, no LLM call).
    """
    if not raw_scope and doc_ids is None:
        return None
    try:
        return ScopeFilter.parse(raw_scope, doc_ids)
    except InvalidFilterError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


# --------------------------------------------------------------------------
# Status
# --------------------------------------------------------------------------



def _meaning_model_text(store, settings) -> str:
    from app.core import semantic as _semantic
    if settings.semantic_weight <= 0:
        return "off (SEMANTIC_WEIGHT=0)"
    if not _semantic.available():
        return "off (NumPy is not installed)"
    index = getattr(store, "index", None)
    model = index.semantic_model() if index is not None else None
    if model is None:
        return "waiting for more text (needs a few pages of text)"
    return "built-in LSA, {} dims, {} terms, trained on {} passages".format(
        model.dimensions, len(model.vocab), model.n_trained)

def _reranker_text(settings) -> str:
    """Name of the active reranker for /api/status ("off" when none)."""
    mode = (settings.reranker or "off").lower()
    if mode in ("", "off", "none", "false"):
        return "off"
    try:
        from app.core.query import get_reranker
        rr = get_reranker(settings)
    except Exception:  # pragma: no cover - status must never fail
        rr = None
    return getattr(rr, "name", None) or ("{} (not loaded)".format(mode) if rr is None else mode)


@app.get("/api/status", response_model=StatusResponse, tags=["status"])
def status() -> StatusResponse:
    """Health and configuration summary. Safe to call without an API key."""
    persona = personas.current
    provider = provider_name(settings)
    local = provider == "local"
    chat_llm = get_llm(settings, "chat")
    model = LOCAL_MODEL_NAME if local else settings.model
    if local:
        engine = "built-in local engine (extractive, cited; no AI service, no network)"
    elif provider == "none":
        engine = "none (retrieval only)"
    elif getattr(chat_llm, "is_local_model", False) and hasattr(chat_llm, "available"):
        model = chat_llm.name
        engine = "{} via Ollama on {} ({}; sentences checked against sources, built-in engine as fallback)".format(
            chat_llm.model, chat_llm.base_url,
            "running" if chat_llm.available(timeout=1.0) else "NOT reachable - built-in engine answers")
    else:
        engine = "{} via {}".format(settings.model, provider)
    ai_on = bool(getattr(chat_llm, "is_local_model", False) and "NOT reachable" not in engine)
    return StatusResponse(
        ai_on=ai_on, ai_model=getattr(chat_llm, "model", "") if ai_on else "",
        assistant_mode=bool(getattr(settings, "assistant_mode", False)),
        web_fallback=bool(getattr(settings, "web_fallback", False)),
        status="ok",
        llm_configured=chat_llm is not None,
        model=model,
        llm_provider=provider,
        answer_engine=engine,
        documents=len(store.list_documents()),
        chunks=store.total_chunks,
        persona=PersonaModel(**persona.to_dict()),
        greeting=persona.effective_greeting(),
        strict_scope=settings.strict_scope,
        relevance_floor=settings.relevance_floor,
        retrieval=RetrievalInfo(
            embedding_backend=embedder.name,
            embedding_dimensions=embedder.dimensions,
            rrf_k=settings.rrf_k,
            lexical_weight=settings.lexical_weight,
            dense_weight=settings.dense_weight,
            semantic_weight=settings.semantic_weight,
            meaning_model=_meaning_model_text(store, settings),
            dense_rescue_floor=settings.dense_rescue_floor,
            hybrid_enabled=settings.hybrid_enabled,
            reranker=_reranker_text(settings),
        ),
        facets=store.facets(),
    )


# --------------------------------------------------------------------------
# Documents
# --------------------------------------------------------------------------


@app.post("/api/documents", response_model=UploadResponse, tags=["documents"])
async def upload_documents(
    files: List[UploadFile] = File(...),
    metadata: Optional[str] = Form(
        default=None,
        description=(
            'JSON object applied as metadata to every file in this batch, e.g. '
            '{"course": "CS1428", "term": "fall2025"}.'
        ),
    ),
) -> UploadResponse:
    """Ingest one or more documents into the knowledge base.

    Partial success is intentional: one bad file in a batch should not discard
    the good ones. Failures are reported per-file in ``skipped``.

    ``metadata`` arrives as a JSON string because this is a multipart form
    upload, which has no native nested-object encoding.
    """
    if not files:
        raise HTTPException(status_code=400, detail="No files were provided.")

    parsed_metadata = {}
    if metadata:
        try:
            parsed_metadata = json.loads(metadata)
        except json.JSONDecodeError as exc:
            raise HTTPException(
                status_code=400,
                detail="metadata must be a valid JSON object: {}".format(exc),
            )
        if not isinstance(parsed_metadata, dict):
            raise HTTPException(
                status_code=400, detail="metadata must be a JSON object."
            )

    uploaded, skipped = [], []

    for upload in files:
        filename = upload.filename or "unnamed"
        try:
            data, size = await read_capped(upload, settings.max_upload_bytes)
        except Exception as exc:
            skipped.append(
                {"name": filename, "reason": "Could not read: {}".format(exc)}
            )
            continue
        finally:
            await upload.close()

        if data is None:
            skipped.append(
                {"name": filename,
                 "reason": too_big_reason(size, settings.max_upload_mb)}
            )
            continue

        try:
            doc = store.add(filename, data, metadata=parsed_metadata)
            uploaded.append(DocumentModel(**doc.to_dict()))
        except DuplicateDocumentError as exc:
            skipped.append({"name": filename, "reason": str(exc)})
        except ExtractionError as exc:
            skipped.append({"name": filename, "reason": str(exc)})
        except InvalidFilterError as exc:
            skipped.append({"name": filename, "reason": str(exc)})
        except SourceLimitError as exc:
            skipped.append({"name": filename, "reason": str(exc)})
        except Exception as exc:
            logger.exception("Failed to ingest %s", filename)
            skipped.append(
                {"name": filename, "reason": "Unexpected error: {}".format(exc)}
            )

    if not uploaded and skipped:
        # Nothing landed — surface it as an error rather than a misleading 200.
        raise HTTPException(
            status_code=400,
            detail="No files could be ingested. "
            + "; ".join("{}: {}".format(s["name"], s["reason"]) for s in skipped),
        )

    return UploadResponse(
        uploaded=uploaded,
        skipped=skipped,
        total_documents=len(store.list_documents()),
        total_chunks=store.total_chunks,
    )


@app.get("/api/documents", response_model=List[DocumentModel], tags=["documents"])
def list_documents() -> List[DocumentModel]:
    """List everything currently in the knowledge base."""
    return [DocumentModel(**d.to_dict()) for d in store.list_documents()]


@app.put(
    "/api/documents/{doc_id}/metadata",
    response_model=DocumentModel,
    tags=["documents"],
)
def set_document_metadata(doc_id: str, body: MetadataRequest) -> DocumentModel:
    """Replace a document's metadata tags, re-scoping it without re-uploading."""
    try:
        doc = store.set_metadata(doc_id, body.metadata)
    except InvalidFilterError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if doc is None:
        raise HTTPException(
            status_code=404, detail="No document with id '{}'.".format(doc_id)
        )
    return DocumentModel(**doc.to_dict())


@app.get("/api/facets", response_model=FacetsResponse, tags=["documents"])
def facets() -> FacetsResponse:
    """Every metadata key and value in the corpus, with document counts.

    The UI uses this to offer real scope choices rather than making the user
    guess at tag names.
    """
    return FacetsResponse(facets=store.facets())


@app.delete("/api/documents/{doc_id}", tags=["documents"])
def delete_document(doc_id: str):
    """Remove a single document and de-index its chunks."""
    if not store.delete(doc_id):
        raise HTTPException(
            status_code=404, detail="No document with id '{}'.".format(doc_id)
        )
    return {
        "deleted": doc_id,
        "total_documents": len(store.list_documents()),
        "total_chunks": store.total_chunks,
    }


@app.delete("/api/documents", tags=["documents"])
def clear_documents():
    """Wipe the entire knowledge base."""
    store.clear()
    return {"cleared": True, "total_documents": 0, "total_chunks": 0}


@app.get("/api/supported-types", tags=["documents"])
def supported_types():
    return {"extensions": sorted(SUPPORTED_EXTENSIONS)}


# --------------------------------------------------------------------------
# Retrieval
# --------------------------------------------------------------------------


@app.post("/api/search", response_model=SearchResponse, tags=["retrieval"])
def search(body: SearchRequest) -> SearchResponse:
    """Run hybrid retrieval and return the ranked passages. No LLM call.

    This endpoint exists so the retrieval system can be inspected and graded on
    its own terms, with no API key and no generation cost: it exposes the
    per-retriever ranks that RRF fused, and the decision the scope gate would
    have reached.
    """
    scope = _parse_scope(body.scope, body.doc_ids)
    matched = store.count_matching(scope)

    hits = store.index.search(body.query, top_k=body.top_k, scope=scope)
    decision = classify(
        question=body.query,
        hits=hits,
        relevance_floor=settings.relevance_floor,
        corpus_empty=store.is_empty,
        scope=scope,
        scope_matched_documents=matched,
        dense_rescue_floor=settings.dense_rescue_floor,
        expansion_rescue_floor=settings.expansion_rescue_floor,
        dense_rescue_top_n=settings.dense_rescue_top_n,
    )

    return SearchResponse(
        query=body.query,
        hits=[
            SearchHitModel(
                doc_name=h.chunk.doc_name,
                doc_id=h.chunk.doc_id,
                chunk_id=h.chunk.chunk_id,
                position=h.chunk.position,
                text=h.chunk.text,
                fused_score=round(h.score, 6),
                lexical_score=round(h.normalized, 4),
                dense_score=round(h.dense_score, 4),
                lexical_rank=h.lexical_rank,
                dense_rank=h.dense_rank,
                retrievers=h.retrievers,
                metadata=dict(h.chunk.metadata),
            )
            for h in hits
        ],
        coverage=round(hits[0].coverage, 4) if hits else 0.0,
        documents_in_scope=matched,
        scope_description=scope.describe() if scope and not scope.is_empty else "",
        decision=decision.decision,
        reason=decision.reason,
    )


# --------------------------------------------------------------------------
# Persona
# --------------------------------------------------------------------------


@app.get("/api/persona", response_model=PersonaModel, tags=["persona"])
def get_persona() -> PersonaModel:
    return PersonaModel(**personas.current.to_dict())


@app.put("/api/persona", response_model=PersonaModel, tags=["persona"])
def set_persona(body: PersonaModel) -> PersonaModel:
    """Define who the bot is and what subject it is allowed to cover."""
    saved = personas.set(Persona.from_dict(body.model_dump()))
    return PersonaModel(**saved.to_dict())


@app.post("/api/persona/preset", response_model=PersonaModel, tags=["persona"])
def apply_preset(body: PresetRequest) -> PersonaModel:
    """Switch to a built-in persona (customer_care, course_ta, generic)."""
    try:
        saved = personas.apply_preset(body.preset)
    except KeyError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return PersonaModel(**saved.to_dict())


@app.get("/api/persona/presets", tags=["persona"])
def list_presets():
    return {key: value.to_dict() for key, value in PRESETS.items()}


# --------------------------------------------------------------------------
# Chat
# --------------------------------------------------------------------------


@app.post("/api/chat", response_model=ChatResponse, tags=["chat"])
def chat(body: ChatRequest) -> ChatResponse:
    """Ask a question. Off-topic questions are refused without an LLM call."""
    scope = _parse_scope(body.scope, body.doc_ids)
    result = engine.answer(
        question=body.message,
        persona=personas.current,
        history=[turn.model_dump() for turn in body.history],
        scope=scope,
    )
    return ChatResponse(**result.to_dict())


# --------------------------------------------------------------------------
# v2: notebooks, sources, jobs
# --------------------------------------------------------------------------

app.include_router(create_v2_router(services, settings))


# --------------------------------------------------------------------------
# Web UI
# --------------------------------------------------------------------------

if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def index():
        # The notebook UI (M5). The original single-corpus UI is at /classic.
        return FileResponse(str(WEB_DIR / "notebook" / "index.html"))

    @app.get("/classic", include_in_schema=False)
    def classic():
        return FileResponse(str(WEB_DIR / "index.html"))
