"""EduOS API — Milestone 1: Grounded Study Chat."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from apps.api.config import settings
from apps.api.db import init_db
from apps.api.auth import LoginMiddleware
from apps.api.production import SecurityAndLogMiddleware, check_or_stop, on_unexpected_error
from apps.api.routes import admin, assistant, auth, chat, documents, figures, health, plan, progress, quiz

logging.basicConfig(
    level=settings.log_level,
    format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
)
log = logging.getLogger("eduos")

WEB_DIR = Path(__file__).resolve().parents[2] / "web"


@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("Starting %s (%s)", settings.app_name, settings.environment)
    check_or_stop(settings)  # production: refuse unsafe settings, say why
    init_db()
    Path(settings.upload_dir).mkdir(parents=True, exist_ok=True)
    yield
    log.info("Shutting down")


app = FastAPI(
    title="EduOS API",
    version="0.1.0",
    description=(
        "Grounded study chat: upload your own material, ask questions, get "
        "answers that cite the page they came from."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    # The page and the API share one address, so a deployed EduOS needs no
    # other origin; CORS_ORIGINS lists any that should (none by default).
    allow_origins=settings.allowed_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
# Added after CORS, so it runs first: who is asking is settled before
# anything else looks at the request.
app.add_middleware(LoginMiddleware)
# Added last, so it is the outermost: every response, even a refusal from
# the login check, gets the browser protections and a line in the log.
app.add_middleware(SecurityAndLogMiddleware)
app.add_exception_handler(Exception, on_unexpected_error)

app.include_router(health.router)
app.include_router(auth.router)
app.include_router(assistant.router)
app.include_router(admin.router)
app.include_router(documents.router)
app.include_router(chat.router)
app.include_router(quiz.router)
app.include_router(progress.router)
app.include_router(figures.router)
app.include_router(plan.router)

if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(str(WEB_DIR / "index.html"))
