import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routes import router
from core.config import settings
from core.database import close_mongo_connection, connect_to_mongo

app = FastAPI(title="Aaptor Interviewer API")
logger = logging.getLogger(__name__)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def startup_event() -> None:
    await connect_to_mongo()
    if settings.PREWARM_STT and settings.STT_PROVIDER.strip().lower() == "vosk":
        try:
            from core.vosk_stt import get_vosk_model

            get_vosk_model()
        except Exception as error:
            logger.warning("Vosk prewarm failed: %s", error)


@app.on_event("shutdown")
async def shutdown_event() -> None:
    await close_mongo_connection()


app.include_router(router, prefix="")


@app.get("/")
async def root():
    return {"status": "ok", "service": "Aaptor Interviewer"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
