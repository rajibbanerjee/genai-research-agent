import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from research_agent import run_research

app = FastAPI(
    title="GenAI Research Agent",
    description="A small FastAPI app that uses OpenAI to do deep research on a given topic.",
    version="0.1.0",
)

ALLOWED_ORIGINS = os.getenv("ALLOWED_ORIGINS", "*")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[ALLOWED_ORIGINS] if ALLOWED_ORIGINS != "*" else ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ResearchRequest(BaseModel):
    topic: str = Field(..., description="Topic to research")
    depth: int = Field(3, ge=1, le=5, description="Depth level from 1 (high-level) to 5 (very detailed)")

class ResearchResponse(BaseModel):
    topic: str
    depth: int
    report: str

@app.get("/health")
async def health():
    return {"status": "ok"}

@app.post("/research", response_model=ResearchResponse)
async def research(request: ResearchRequest):
    """
    POST /research
    Body: { "topic": "...", "depth": 1-5 }
    """
    result = run_research(request.topic, request.depth)
    return ResearchResponse(**result)
