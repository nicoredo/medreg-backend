
import os
from typing import List, Optional, Dict, Any
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import httpx

# ================== Config ==================
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "mistral")  # mistral | deepseek | openai
MISTRAL_MODEL = os.getenv("MISTRAL_MODEL", "mistral-large-latest")
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY", "")
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

# ================== FastAPI ==================
app = FastAPI(title="MedReg IA Backend", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ================== Schemas ==================
class Estudio(BaseModel):
    nombre: str
    descripcion: Optional[str] = ""

class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None
    context_raw: Optional[str] = ""          # texto de extracciones unido
    estudios: Optional[List[Estudio]] = []   # estudios seleccionados
    max_context_chars: int = 8000            # recorte preventivo

class ChatResponse(BaseModel):
    session_id: str
    answer: str
    tokens_in: Optional[int] = None
    tokens_out: Optional[int] = None
    model: Optional[str] = None

# ================== Prompt ==================
SYSTEM_PROMPT = """Eres MedReg, un asistente para médicos.
Tu tarea es responder con precisión clínica usando SOLO la información provista en el CONTEXTO DEL PACIENTE y (si están presentes) los ESTUDIOS SELECCIONADOS.
- Si algo no está en el contexto, dilo explícitamente y sugiere qué dato faltaría.
- Sé breve y claro (viñetas cortas cuando convenga). Evita especular.
- No inventes valores ni diagnósticos.
- Si el médico lo solicita, podés proponer próximos pasos o sugerir criterios que faltan.
- Contesta en español rioplatense.
"""

def build_messages(req: ChatRequest) -> list:
    ctx = (req.context_raw or "").strip()
    if req.max_context_chars and len(ctx) > req.max_context_chars:
        ctx = ctx[: req.max_context_chars] + "\n[contexto recortado]"

    estudios_txt = ""
    if req.estudios:
        lines = []
        for e in req.estudios:
            n = (e.nombre or "").strip()
            d = (e.descripcion or "").strip()
            lines.append(f"- {n}: {d}")
        estudios_txt = "\n".join(lines)

    context_block = f"""[CONTEXTO DEL PACIENTE]
{ctx or "(vacío)"}"""

    estudios_block = f"""[ESTUDIOS SELECCIONADOS]
{estudios_txt or "(ninguno)"}"""

    user_prompt = f"""{context_block}

{estudios_block}

[MENSAJE DEL MÉDICO]
{req.message}

[INSTRUCCIONES]
- Referí a los datos concretos del contexto cuando sea posible.
- Si faltan datos, listá cuáles.
- No agregues advertencias legales salvo que el usuario lo pida.
"""

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

# ================== Providers ==================
async def call_mistral(messages: list) -> Dict[str, Any]:
    url = "https://api.mistral.ai/v1/chat/completions"
    headers = {"Authorization": f"Bearer {MISTRAL_API_KEY}"}
    payload = {"model": MISTRAL_MODEL, "messages": messages, "temperature": 0.2}
    async with httpx.AsyncClient(timeout=60) as client:
        r = await client.post(url, headers=headers, json=payload)
        r.raise_for_status()
        data = r.json()
        choice = data["choices"][0]["message"]["content"]
        return {"text": choice, "raw": data, "model": data.get("model") or MISTRAL_MODEL}

async def call_deepseek(messages: list) -> Dict[str, Any]:
    url = "https://api.deepseek.com/chat/completions"
    headers = {"Authorization": f"Bearer {DEEPSEEK_API_KEY}"}
    payload = {"model": DEEPSEEK_MODEL, "messages": messages, "temperature": 0.2}
    async with httpx.AsyncClient(timeout=60) as client:
        r = await client.post(url, headers=headers, json=payload)
        r.raise_for_status()
        data = r.json()
        choice = data["choices"][0]["message"]["content"]
        return {"text": choice, "raw": data, "model": data.get("model") or DEEPSEEK_MODEL}

async def call_openai(messages: list) -> Dict[str, Any]:
    url = "https://api.openai.com/v1/chat/completions"
    headers = {"Authorization": f"Bearer {OPENAI_API_KEY}"}
    payload = {"model": OPENAI_MODEL, "messages": messages, "temperature": 0.2}
    async with httpx.AsyncClient(timeout=60) as client:
        r = await client.post(url, headers=headers, json=payload)
        r.raise_for_status()
        data = r.json()
        choice = data["choices"][0]["message"]["content"]
        return {"text": choice, "raw": data, "model": data.get("model") or OPENAI_MODEL}

async def call_llm(messages: list) -> Dict[str, Any]:
    prov = (LLM_PROVIDER or "mistral").lower()
    if prov == "mistral":
        return await call_mistral(messages)
    if prov == "deepseek":
        return await call_deepseek(messages)
    if prov == "openai":
        return await call_openai(messages)
    raise RuntimeError(f"LLM_PROVIDER no soportado: {LLM_PROVIDER}")

# ================== Routes ==================
@app.post("/chat_ia", response_model=ChatResponse)
async def chat_ia(req: ChatRequest):
    msgs = build_messages(req)
    data = await call_llm(msgs)
    text = data["text"]
    model = data.get("model")
    sid = req.session_id or "session-1"
    # token accounting varies per provider; left None for now
    return ChatResponse(session_id=sid, answer=text, model=model)
