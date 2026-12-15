"""FastAPI application entry point for the local ARGUS dashboard."""
from __future__ import annotations

from contextlib import asynccontextmanager
import logging
import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import router
from app.core.session_store import get_session_store

logger = logging.getLogger(__name__)


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    interrupted = get_session_store().mark_interrupted_jobs()
    if interrupted:
        logger.info("Marked %d unfinished research job(s) as interrupted for resume.", interrupted)
    yield


app = FastAPI(title="ARGUS API", version="0.1.0", lifespan=_lifespan)
origins = [origin.strip() for origin in os.getenv("ARGUS_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",") if origin.strip()]
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_credentials=False, allow_methods=["GET", "POST"], allow_headers=["Content-Type"])
app.include_router(router)
