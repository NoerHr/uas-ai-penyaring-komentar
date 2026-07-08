"""
REST API (FastAPI) — jembatan komunikasi standar payload JSON (HTTP POST).

Endpoint:
  GET  /            -> health check
  POST /predict     -> {"text": "..."}  => hasil prediksi JSON (status 200)
                       payload salah      => status 400
                       error internal     => status 500 (human-readable)

Jalankan lokal:  uvicorn src.api:app --reload --port 8000
Dokumentasi interaktif otomatis: http://localhost:8000/docs
"""
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

try:
    from .predict import predict
except ImportError:
    from predict import predict

app = FastAPI(
    title="Penyaring Komentar Negatif (ID)",
    description="Orkestrasi Sentimen + Toxicity untuk menyaring komentar negatif "
                "media sosial, termasuk edge case sarkasme & slang.",
    version="1.0.0",
)


class CommentIn(BaseModel):
    text: str


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """Ubah error validasi payload jadi 400 (bukan 422) sesuai kontrak API."""
    return JSONResponse(
        status_code=400,
        content={"status": 400,
                 "error": "Payload tidak valid: field 'text' (string) wajib ada."},
    )


@app.get("/")
def health():
    return {"status": 200, "service": "toxic-comment-filter", "message": "OK"}


@app.post("/predict")
def predict_endpoint(payload: CommentIn):
    try:
        result = predict(payload.text)
        code = result.get("status", 200)
        return JSONResponse(status_code=code, content=result)
    except Exception as exc:  # robustness: jangan sampai server crash
        return JSONResponse(
            status_code=500,
            content={"status": 500,
                     "error": f"Terjadi kesalahan pada server: {exc}"},
        )
