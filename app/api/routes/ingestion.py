from typing import Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile

from app.controllers.ingestion_controller import IngestionController
from app.dependencies import get_ingestion_controller
from app.schemas.ingestion import IngestDocumentRequest, IngestDocumentResponse


router = APIRouter(prefix="/api/v1/ingest", tags=["Ingestion"])


@router.post("/document", response_model=IngestDocumentResponse)
def ingest_document(
    payload: IngestDocumentRequest,
    controller: IngestionController = Depends(get_ingestion_controller),
):
    return controller.ingest_document(payload)


@router.post("/file", response_model=IngestDocumentResponse)
async def ingest_file(
    file: UploadFile = File(...),
    title: Optional[str] = Form(default=None),
    document_id: Optional[str] = Form(default=None),
    allowed_roles: str = Form(default=""),
    parser_preference: str = Form(default="auto"),
    auto_extract: bool = Form(default=True),
    controller: IngestionController = Depends(get_ingestion_controller),
):
    """
    Upload and ingest a PDF, DOCX, DOC, TXT, MD, or HTML file.
    Uses structure-aware parsing (Docling / Unstructured) to convert tables and
    hierarchical sections into Markdown, then extracts entities, relationships,
    and insights via OpenRouter LLM before storing in Neo4j.
    """
    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    roles_list = [r.strip() for r in allowed_roles.split(",") if r.strip()]

    try:
        return controller.ingest_file(
            file_bytes=file_bytes,
            filename=file.filename or "document.txt",
            title=title,
            document_id=document_id,
            allowed_roles=roles_list,
            parser_preference=parser_preference,
            auto_extract=auto_extract,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"File ingestion failed: {e}")
