import os
import shutil
import uuid
from typing import List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
# LangChain imports
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel

# Local modules
from backend.database import create_or_update_vectorstore
from backend.database_sql import init_sql_db, save_message_to_db
from backend.rag_engine import get_streaming_response

app = FastAPI(title="Code MVP API")

# --- DATA STRUCTURES ---


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    message: str
    history: List[ChatMessage] = []
    tenant_id: str = "default"
    session_id: Optional[str] = None


# --- INITIALIZATION ---
@app.on_event("startup")
async def startup_event():
    init_sql_db()


# --- ENDPOINTS ---


@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...), tenant_id: str = Form("default")):
    try:
        upload_dir = f"storage/{tenant_id}"
        os.makedirs(upload_dir, exist_ok=True)
        file_path = os.path.join(upload_dir, file.filename)

        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        loader = PyPDFLoader(file_path)
        docs = loader.load()

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, chunk_overlap=100
        )
        splits = text_splitter.split_documents(docs)

        create_or_update_vectorstore(splits, tenant_id)

        return {
            "message": f"Upload successful! Tenant: {tenant_id}, File: {file.filename}"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/chat/stream")
async def chat_endpoint(request: ChatRequest):
    # Session handling: generate one if missing
    session_id = request.session_id or str(uuid.uuid4())

    # 1. Save user message to the audit log
    save_message_to_db(session_id, request.tenant_id, "user", request.message)

    async def event_generator():
        full_ai_response = ""
        # Call the RAG engine
        for chunk in get_streaming_response(
            request.message, request.history, request.tenant_id
        ):
            full_ai_response += chunk
            yield chunk

        # 2. Save the AI response at the end (history + audit)
        save_message_to_db(session_id, request.tenant_id, "assistant", full_ai_response)

    return StreamingResponse(event_generator(), media_type="text/plain")


@app.get("/files/{tenant_id}")
async def list_files(tenant_id: str = "default"):
    upload_dir = f"storage/{tenant_id}"
    if not os.path.exists(upload_dir):
        return []

    file_list = []
    for f in os.listdir(upload_dir):
        if f.endswith(".pdf"):
            file_path = os.path.join(upload_dir, f)
            file_list.append({"name": f, "size": os.path.getsize(file_path)})
    return file_list


@app.delete("/files/{tenant_id}/{filename}")
async def delete_file(tenant_id: str, filename: str):
    file_path = f"storage/{tenant_id}/{filename}"
    if os.path.exists(file_path):
        os.remove(file_path)
        from backend.database import rebuild_index_for_tenant

        rebuild_index_for_tenant(tenant_id)
        return {"message": "Deleted"}
    raise HTTPException(status_code=404, detail="Not found")


@app.get("/")
async def read_index():
    return FileResponse("ui/index.html")
