import logging
import time

from fastapi import FastAPI, HTTPException

from app.logging_config import setup_logging
from app.schemas import AskRequest, AskResponse, IngestResponse
from app.rag_service import answer_question
from app.ingest_service import ingest_documents

setup_logging()
logger = logging.getLogger(__name__)

app = FastAPI(title="RAG with Qdrant API", version="1.0.0")


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    started = time.perf_counter()
    try:
        answer, context = answer_question(request.question)
        elapsed = round(time.perf_counter() - started, 3)
        logger.info("ask completed in %s sec", elapsed)
        return AskResponse(answer=answer, context=context)
    except Exception as e:
        logger.exception("ask failed")
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.post("/ingest", response_model=IngestResponse)
def ingest() -> IngestResponse:
    try:
        count = ingest_documents()
        return IngestResponse(status="ok", documents_indexed=count)
    except Exception as e:
        logger.exception("ingest failed")
        raise HTTPException(status_code=500, detail=str(e)) from e
