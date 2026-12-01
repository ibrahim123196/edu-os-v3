"""Application configuration.

All tunables live here so that swapping an LLM or embedding provider is an
environment change rather than a code change (README: "The agent orchestration
layer should remain modular enough that the underlying model provider can be
changed").
"""

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    # --- Core -------------------------------------------------------------
    app_name: str = "EduOS"
    environment: Literal["local", "staging", "production"] = "local"
    log_level: str = "INFO"
    # Other web addresses allowed to call the API from a browser. None are
    # needed when the page and the API share an address, as they do once
    # deployed; locally the defaults cover a separate dev server.
    cors_origins: list[str] | None = None

    def allowed_origins(self) -> list[str]:
        if self.cors_origins is not None:
            return self.cors_origins
        if self.environment == "local":
            return ["http://localhost:3000", "http://localhost:8000"]
        return []

    # --- Database ---------------------------------------------------------
    database_url: str = "postgresql+psycopg://eduos:eduos@localhost:5432/eduos"

    # --- Ingestion --------------------------------------------------------
    upload_dir: str = "./storage/uploads"
    max_upload_mb: int = 25
    # Per student, now that anyone can sign up: how many files and how much
    # space their uploads may take in all.
    max_uploads_per_student: int = 50
    max_upload_storage_mb: int = 300
    chunk_target_words: int = 220
    chunk_overlap_words: int = 45
    chunk_min_words: int = 25

    # --- Embeddings -------------------------------------------------------
    # "fastembed" runs locally with no API key and no torch dependency.
    embedding_provider: Literal["fastembed", "openai"] = "fastembed"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384
    embedding_batch_size: int = 32

    # --- Retrieval --------------------------------------------------------
    vector_top_k: int = 20
    keyword_top_k: int = 20
    rrf_k: int = 60  # smoothing constant for reciprocal rank fusion
    rerank_top_n: int = 6  # chunks handed to the LLM
    # Size of the formula-only search arm, used when a question asks for an
    # equation or reaction.
    notation_top_k: int = 10
    min_context_score: float = 0.0  # abstain if nothing clears this

    # How well the student's own notes must match before the built-in
    # chapters are left out of the answer. Cosine similarity, so absolute
    # and comparable across questions. Raise it to lean on the textbook more
    # often, lower it to stay inside the student's own material.
    own_material_threshold: float = 0.72

    # --- Generation -------------------------------------------------------
    llm_provider: Literal["anthropic", "openai", "echo"] = "anthropic"
    llm_model: str = "claude-sonnet-4-6"
    # The model that checks each generated question without seeing its
    # answer key. Unset means the generation model. A checker that is the
    # same model as the writer tends to share its slips, so a stronger one
    # here is worth its cost: it runs once per question, not per student.
    check_model: str | None = None
    llm_max_tokens: int = 1200
    llm_temperature: float = 0.2

    anthropic_api_key: str | None = None
    openai_api_key: str | None = None

    # --- Behaviour --------------------------------------------------------
    enable_query_rewriting: bool = True
    enable_reranking: bool = True

    # --- Spelling ---------------------------------------------------------
    # Typos are corrected against words found in the student's own documents.
    # 0.4 catches "coulumb" -> "coulomb" (similarity ~0.45) while leaving
    # genuinely different words alone. Raise it if unrelated words get
    # swapped; lower it to catch sloppier typing.
    enable_spelling_correction: bool = True
    spelling_min_similarity: float = 0.4

    # --- Student ----------------------------------------------------------
    # Which placeholder student answers are recorded against until there is
    # a login. "test" while building, "local" when actually studying.
    # Defaults to "test": during development nearly every quiz taken is a
    # click-through, and a forgotten setting should cost a real study
    # session's data, not quietly pollute the real student with guesses.
    # Read once at startup -- restart the server after changing it.
    active_student: Literal["local", "test"] = "test"

    # --- Accounts ---------------------------------------------------------
    # Every request from the page needs a login (accounts arrived 24 Nov).
    # Off only for the automated tests, which predate logins and call the
    # API without one; then ACTIVE_STUDENT decides, as it did before. It
    # cannot be turned off anywhere but a local install.
    require_login: bool = True
    # Whether students can make their own account on the login screen
    # (24 Nov: yes). Off leaves only scripts.accounts. Before a public
    # launch, sign-up needs verifiable parental consent for under-18s
    # (DPDP Rules 2025, Rule 10); see the handoff.
    open_signup: bool = True

    # --- Limits on AI use -------------------------------------------------
    # Per student: requests that call the AI (a question, a lesson step, a
    # Work-it-out reply). And for all students together: what a day's calls
    # may cost at list prices, in US dollars, India's day. 0 turns a limit
    # off. With Haiku 4.5 a question costs very roughly half a US cent.
    ai_requests_per_hour: int = 30
    ai_requests_per_day: int = 150
    ai_daily_budget_usd: float = 2.0

    def login_required(self) -> bool:
        return self.require_login or self.environment != "local"


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
