import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional

from fastapi import Depends, FastAPI, File, Form, HTTPException, Response, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from api.schemas import (
    ExportRequest,
    HealthResponse,
    SummarizeRequest,
    SummarizeResponse,
)
from api.security import verify_api_access
from api.service import UPLOAD_DIR, run_summarization_pipeline, save_upload_to_temp
from api_keys.loader import (
    get_api_access_key,
    get_provider_status,
    has_any_llm_key,
    load_api_keys,
)
from graph import get_lecture_summarizer_graph
from utils.export import format_summary_markdown, make_pdf_bytes

FRONTEND_DIST_DIR = Path(__file__).resolve().parent.parent / "frontend" / "dist"


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_api_keys()
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    app.state.graph = get_lecture_summarizer_graph()
    yield


def create_app() -> FastAPI:
    load_api_keys()
    origins_raw = os.getenv("ALLOWED_ORIGINS", "*")
    allow_origins = [o.strip() for o in origins_raw.split(",") if o.strip()] or ["*"]

    application = FastAPI(
        title="AI Video Lecture Summarizer API",
        description="Multi-modal LangGraph pipeline for video lecture summarization, FAIV fact-checking, and evaluation.",
        version="1.0.0",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=allow_origins,
        allow_credentials=allow_origins != ["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.get("/api/info", tags=["System"])
    async def api_info():
        return {
            "service": "AI Video Lecture Summarizer API",
            "version": "1.0.0",
            "docs_url": "/docs",
            "health_url": "/health",
        }

    @application.get("/health", response_model=HealthResponse, tags=["System"])
    async def health_check():
        providers = get_provider_status()
        graph_ready = getattr(application.state, "graph", None) is not None
        return HealthResponse(
            status="ok",
            llm_ready=any(providers.values()),
            providers=providers,
            graph_ready=graph_ready,
            auth_enabled=bool(get_api_access_key()),
        )

    @application.post(
        "/api/v1/summarize",
        response_model=SummarizeResponse,
        dependencies=[Depends(verify_api_access)],
        tags=["Summarization"],
    )
    async def summarize_lecture(payload: SummarizeRequest):
        if not has_any_llm_key():
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="No LLM API key configured. Configure api_keys/.env or environment variables.",
            )
        try:
            result = await run_in_threadpool(
                run_summarization_pipeline,
                payload.video_source,
                payload.reference_notes,
            )
            return SummarizeResponse(**result)
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Pipeline execution failed: {exc}",
            ) from exc

    @application.post(
        "/api/v1/summarize/upload",
        response_model=SummarizeResponse,
        dependencies=[Depends(verify_api_access)],
        tags=["Summarization"],
    )
    async def summarize_uploaded_lecture(
        file: UploadFile = File(...),
        reference_notes: Optional[str] = Form(default=None),
    ):
        if not has_any_llm_key():
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="No LLM API key configured. Configure api_keys/.env or environment variables.",
            )

        temp_path: Optional[Path] = None
        try:
            temp_path = await save_upload_to_temp(file)
            result = await run_in_threadpool(
                run_summarization_pipeline,
                str(temp_path),
                reference_notes,
            )
            result["video_source"] = file.filename or temp_path.name
            return SummarizeResponse(**result)
        except HTTPException:
            raise
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Pipeline execution failed: {exc}",
            ) from exc
        finally:
            if temp_path and temp_path.exists():
                temp_path.unlink(missing_ok=True)

    @application.post(
        "/api/v1/export/{fmt}",
        dependencies=[Depends(verify_api_access)],
        tags=["Export"],
    )
    async def export_summary(fmt: Literal["md", "txt", "pdf"], payload: ExportRequest):
        gsum = payload.global_summary or {}
        md_text = format_summary_markdown(gsum)

        if fmt == "md":
            return Response(
                content=md_text,
                media_type="text/markdown",
                headers={"Content-Disposition": 'attachment; filename="lecture_summary.md"'},
            )
        if fmt == "txt":
            plain = gsum.get("structured_summary", "") or md_text
            return Response(
                content=plain,
                media_type="text/plain",
                headers={"Content-Disposition": 'attachment; filename="lecture_summary.txt"'},
            )
        pdf_bytes = make_pdf_bytes(md_text)
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={"Content-Disposition": 'attachment; filename="lecture_summary.pdf"'},
        )

    assets_dir = FRONTEND_DIST_DIR / "assets"
    if assets_dir.is_dir():
        application.mount("/assets", StaticFiles(directory=str(assets_dir)), name="frontend-assets")

    @application.get("/", include_in_schema=False)
    async def root():
        index_file = FRONTEND_DIST_DIR / "index.html"
        if index_file.is_file():
            return FileResponse(str(index_file))
        return {
            "service": "AI Video Lecture Summarizer API",
            "version": "1.0.0",
            "docs_url": "/docs",
            "health_url": "/health",
        }

    return application


app = create_app()
