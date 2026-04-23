from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError

from app.core.config import settings
from app.core.exceptions import AppException
from app.core.logging import setup_logging, get_logger
from app.database.seed import seed_listings_if_empty
from app.database.session import SessionLocal
from app.routes.ingestion import router as ingestion_router
from app.routes.listings import router as listings_router
from app.routes.qa import router as qa_router

setup_logging(settings.log_level)
logger = get_logger(__name__)

app = FastAPI(title=settings.app_name, version=settings.app_version)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_allowed_origins,
    allow_credentials=settings.cors_allowed_credentials,
    allow_methods=settings.cors_allowed_methods,
    allow_headers=settings.cors_allowed_headers,
)


def _can_seed_on_startup() -> bool:
    return settings.seed_on_startup and settings.environment.lower() in {"local", "development", "dev"}


@app.exception_handler(AppException)
async def app_exception_handler(request, exc: AppException):
    logger.warning(
        "Application error occurred",
        extra={
            "code": exc.code,
            "status_code": exc.status_code,
            "details": exc.details,
            "path": str(request.url),
        },
    )
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": {
                "code": exc.code,
                "message": exc.message,
                "details": exc.details,
            }
        },
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request, exc: RequestValidationError):
    errors = []
    for error in exc.errors():
        errors.append({
            "field": ".".join(str(x) for x in error["loc"][1:]),
            "type": error["type"],
            "message": error["msg"],
        })

    logger.warning(
        "Validation error",
        extra={
            "errors": errors,
            "path": str(request.url),
        },
    )

    return JSONResponse(
        status_code=422,
        content={
            "error": {
                "code": "VALIDATION_ERROR",
                "message": "Request validation failed",
                "details": {"errors": errors},
            }
        },
    )


@app.exception_handler(Exception)
async def general_exception_handler(request, exc: Exception):
    logger.error(
        "Unhandled exception",
        extra={
            "exception": str(exc),
            "path": str(request.url),
        },
        exc_info=exc,
    )
    return JSONResponse(
        status_code=500,
        content={
            "error": {
                "code": "INTERNAL_SERVER_ERROR",
                "message": "An unexpected error occurred",
                "details": {},
            }
        },
    )


@app.on_event("startup")
def on_startup():
    if not _can_seed_on_startup():
        return

    db = SessionLocal()
    try:
        seed_listings_if_empty(db)
    finally:
        db.close()

    logger.info("Application started", extra={"environment": settings.environment})


app.include_router(listings_router)
app.include_router(ingestion_router)
app.include_router(qa_router)


@app.get("/")
def health_check():
    logger.debug("Health check called")
    return {"status": "ok", "message": "EmlakAI backend is running"}
