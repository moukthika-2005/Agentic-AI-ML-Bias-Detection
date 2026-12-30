import io
import os
import pandas as pd
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import List
from orchestrator import FairnessOrchestrator

app = FastAPI(title="Six-Agent Fairness Auditing Framework")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

os.makedirs("outputs", exist_ok=True)
app.mount("/outputs", StaticFiles(directory="outputs"), name="outputs")

orchestrator = FairnessOrchestrator(output_dir="outputs")

class HumanReviewPayload(BaseModel):
    approved_actions: List[str]
    reviewer_notes: str = ""

@app.post("/api/inspect-csv")
async def inspect_csv(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        df = pd.read_csv(io.BytesIO(contents), sep=None, engine="python")
        columns_info = {}
        for col in df.columns:
            cleaned_series = df[col].dropna().astype(str).str.strip()
            unique_vals = sorted(cleaned_series.unique().tolist())
            columns_info[str(col)] = unique_vals[:50] if len(unique_vals) <= 50 else []
        return {
            "columns": [str(c) for c in df.columns],
            "unique_values": columns_info,
            "row_count": len(df)
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"CSV inspection failed: {str(e)}")

@app.post("/api/run-audit")
async def run_audit(
    file: UploadFile = File(...),
    target_col: str = Form(...),
    sensitive_col: str = Form(...),
    unprivileged_val: str = Form(...),
    privileged_val: str = Form(...),
    model_type: str = Form("random_forest")
):
    try:
        contents = await file.read()
        df = pd.read_csv(io.BytesIO(contents))
        result = orchestrator.execute_pipeline(
            df=df,
            target_col=target_col,
            sensitive_col=sensitive_col,
            unprivileged_val=unprivileged_val,
            privileged_val=privileged_val,
            model_type=model_type
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/api/human-review/{audit_id}")
async def human_review(audit_id: str, payload: HumanReviewPayload):
    try:
        updated = orchestrator.submit_human_review(
            audit_id=audit_id,
            approved_actions=payload.approved_actions,
            reviewer_notes=payload.reviewer_notes
        )
        return updated
    except KeyError:
        raise HTTPException(status_code=404, detail="Audit ID not found")