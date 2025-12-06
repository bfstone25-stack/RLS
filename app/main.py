
from __future__ import annotations
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from app.orchestrator import Orchestrator

app = FastAPI(title="RLS Production API", version="1.0")
orch: Orchestrator | None = None

class QARequest(BaseModel):
    question: str

@app.on_event("startup")
def startup() -> None:
    global orch
    orch = Orchestrator()

@app.on_event("shutdown")
def shutdown() -> None:
    global orch
    if orch:
        orch.close()

@app.post("/v1/answer")
def answer(req: QARequest):
    global orch
    if not orch:
        raise HTTPException(status_code=500, detail="Orchestrator not initialized.")
    try:
        return orch.answer(req.question)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/healthz")
def healthz():
    return {"status": "ok"}
