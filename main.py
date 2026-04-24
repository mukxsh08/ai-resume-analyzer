from fastapi.middleware.cors import CORSMiddleware
import os
import json
import fitz
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse

load_dotenv()

app = FastAPI(title="AI Resume Analyzer — Groq Edition")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

API_KEY = os.getenv("GROQ_API_KEY")
if not API_KEY:
    raise ValueError("GROQ_API_KEY not found in .env")

client = Groq(api_key=API_KEY)

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

MODEL = "llama-3.1-8b-instant"

# -------------------------------
# REQUIRED SKILLS (RULE-BASED)
# -------------------------------
REQUIRED_SKILLS = [
    "python", "sql", "machine learning", "deep learning",
    "nlp", "pytorch", "tensorflow", "fastapi",
    "docker", "kubernetes", "aws", "llm", "prompt engineering"
]

# -------------------------------
# TEXT EXTRACTION
# -------------------------------
def extract_text(file_path: Path, content_type: str) -> str:
    if content_type == "application/pdf":
        doc = fitz.open(str(file_path))
        text = ""
        for page in doc:
            text += page.get_text()
        doc.close()

        if not text.strip():
            raise HTTPException(
                status_code=400,
                detail="PDF is scanned/image-based."
            )
        return text.strip()

    elif content_type in ["text/plain", "application/octet-stream"]:
        return file_path.read_text(encoding="utf-8", errors="ignore").strip()

    else:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {content_type}"
        )

# -------------------------------
# RULE-BASED ANALYSIS
# -------------------------------
def rule_based_analysis(resume_text: str):
    text = resume_text.lower()

    matched = []
    missing = []

    for skill in REQUIRED_SKILLS:
        if skill in text:
            matched.append(skill)
        else:
            missing.append(skill)

    score = int((len(matched) / len(REQUIRED_SKILLS)) * 100)

    return matched, missing, score

# -------------------------------
# GROQ (ONLY FOR SUGGESTIONS)
# -------------------------------
def analyze_with_groq(resume_text: str) -> dict:
    prompt = f"""
Analyze the resume below.

Return ONLY JSON:
{{
  "improvement_suggestions": [
    "suggestion1",
    "suggestion2",
    "suggestion3"
  ]
}}

Resume:
{resume_text}
"""

    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": "Return only JSON."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.2,
            max_tokens=512
        )
    except Exception as e:
        raise HTTPException(
            status_code=502,
            detail=f"Groq API error: {str(e)}"
        )

    raw = response.choices[0].message.content.strip()
    raw = raw.replace("```json", "").replace("```", "").strip()

    try:
        return json.loads(raw)
    except:
        return {"improvement_suggestions": ["Improve formatting", "Add projects", "Add summary"]}

# -------------------------------
# MAIN API
# -------------------------------
@app.post("/analyze-resume")
async def analyze_resume(file: UploadFile = File(...)):
    allowed_types = ["application/pdf", "text/plain", "application/octet-stream"]

    if file.content_type not in allowed_types:
        raise HTTPException(status_code=400, detail="Only PDF and TXT files allowed")

    safe_name = file.filename.replace(" ", "_")
    file_path = UPLOAD_DIR / safe_name

    try:
        content = await file.read()

        if not content:
            raise HTTPException(status_code=400, detail="File is empty")

        if len(content) > 5 * 1024 * 1024:
            raise HTTPException(status_code=400, detail="Max file size 5MB")

        with open(file_path, "wb") as f:
            f.write(content)

        resume_text = extract_text(file_path, file.content_type)

        if len(resume_text) < 50:
            raise HTTPException(status_code=400, detail="Resume too short")

        # 🔥 RULE-BASED
        matched, missing, score = rule_based_analysis(resume_text)

        # 🤖 AI Suggestions
        ai_part = analyze_with_groq(resume_text)

        analysis = {
            "extracted_skills": matched,
            "missing_skills": missing,
            "resume_score": score,
            "improvement_suggestions": ai_part.get("improvement_suggestions", [])
        }

        return JSONResponse(content={
            "status": "success",
            "filename": safe_name,
            "model": MODEL,
            "character_count": len(resume_text),
            "analysis": analysis
        })

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if file_path.exists():
            file_path.unlink()

# -------------------------------
# ROOT
# -------------------------------
@app.get("/")
def root():
    return {"message": "AI Resume Analyzer", "model": MODEL}

# -------------------------------
# HEALTH
# -------------------------------
@app.get("/health")
def health():
    return {"status": "ok"}