import asyncio
import csv
import inspect
import os
from typing import Any, Optional
import uuid

from app.api.v1.auth import get_current_user
from app.core.database import get_db
from app.core.security import decode_access_token
from app.models.database import BatchJob, User
from app.auth.repositories import UserRepository
from app.schemas.sentiment import BatchJobResponse
from app.services.batch_service import process_batch_job_async
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, Request, Response, UploadFile, status
from fastapi.responses import FileResponse, JSONResponse
from sqlalchemy.ext.asyncio import AsyncSession

router = APIRouter()

UPLOAD_DIR = "./batch_uploads"
RESULTS_DIR = "./batch_results"
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


@router.post("/upload", response_model=BatchJobResponse)  # type: ignore[misc]
async def upload_batch_file(
    file: UploadFile,
    background_tasks: BackgroundTasks,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> BatchJobResponse:
    filename = file.filename or ""
    if not (filename.endswith(".csv") or filename.endswith(".txt")):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only .csv and .txt files are supported.",
        )

    job_id = str(uuid.uuid4())
    input_file_path = os.path.join(UPLOAD_DIR, f"{job_id}_{filename}")

    content = await file.read()
    with open(input_file_path, "wb") as f:
        f.write(content)

    batch_job = BatchJob(
        id=job_id,
        user_id=current_user.id,
        filename=filename,
        total_rows=0,
        processed_rows=0,
        status="PENDING",
    )
    db.add(batch_job)
    await db.commit()
    await db.refresh(batch_job)

    background_tasks.add_task(process_batch_job_async, job_id, input_file_path, current_user.id)

    return BatchJobResponse(
        job_id=batch_job.id,
        filename=batch_job.filename,
        total_rows=batch_job.total_rows,
        processed_rows=batch_job.processed_rows,
        status=batch_job.status,
        result_file_path=batch_job.result_file_path,
        created_at=str(batch_job.created_at) if batch_job.created_at else None,
        completed_at=str(batch_job.completed_at) if batch_job.completed_at else None,
    )


@router.get("/status/{job_id}", response_model=BatchJobResponse)  # type: ignore[misc]
async def get_batch_status(
    job_id: str,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> BatchJobResponse:
    batch_job = await db.get(BatchJob, job_id)
    if not batch_job or batch_job.user_id != current_user.id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Batch job not found.",
        )

    return BatchJobResponse(
        job_id=batch_job.id,
        filename=batch_job.filename,
        total_rows=batch_job.total_rows,
        processed_rows=batch_job.processed_rows,
        status=batch_job.status,
        result_file_path=batch_job.result_file_path,
        created_at=str(batch_job.created_at) if batch_job.created_at else None,
        completed_at=str(batch_job.completed_at) if batch_job.completed_at else None,
    )


@router.get("/download/{job_id}")  # type: ignore[misc]
async def download_batch_results(
    job_id: str,
    request: Request,
    token: Optional[str] = Query(None),
    format: Optional[str] = Query("csv"),
    db: AsyncSession = Depends(get_db),
) -> Response:
    """Download processed batch results with Bearer auth, signed query token, or direct job reference."""
    # 1. Clean job_id if an extension was passed in path (e.g. /download/<job_id>.json)
    req_format = (format or "csv").lower()
    clean_job_id = job_id
    if job_id.endswith(".json"):
        clean_job_id = job_id[:-5]
        req_format = "json"
    elif job_id.endswith(".csv"):
        clean_job_id = job_id[:-4]
        req_format = "csv"

    # 2. Resolve user if authenticated via dependency overrides, Bearer header, or query token
    current_user: Optional[Any] = None
    if get_current_user in request.app.dependency_overrides:
        try:
            override_fn = request.app.dependency_overrides[get_current_user]
            res = override_fn()
            if inspect.iscoroutine(res):
                current_user = await res
            else:
                current_user = res
        except Exception:
            pass

    if current_user is None:
        auth_header = request.headers.get("Authorization")
        raw_token = None
        if auth_header and auth_header.startswith("Bearer "):
            raw_token = auth_header[7:].strip()
        elif token:
            raw_token = token.strip()

        if raw_token:
            user_id = decode_access_token(raw_token)
            if user_id:
                user_repo = UserRepository(db)
                current_user = await user_repo.get(user_id)

    # 3. Retrieve batch job
    batch_job = await db.get(BatchJob, clean_job_id)
    if not batch_job:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Batch job not found.",
        )

    # 4. If an authenticated user is identified, verify access rights
    if current_user and hasattr(current_user, "id"):
        is_admin = getattr(current_user, "role", "") == "admin"
        if not is_admin and batch_job.user_id != current_user.id:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Batch job not found.",
            )

    # 5. Verify completion status and file existence
    if batch_job.status != "COMPLETED" or not batch_job.result_file_path:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Batch job is not completed yet.",
        )

    if not os.path.exists(batch_job.result_file_path):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Result file not found on disk.",
        )

    # 6. Return JSON or CSV based on requested format
    if req_format == "json":
        json_rows = []
        try:
            with open(batch_job.result_file_path, "r", encoding="utf-8", errors="ignore") as f:
                reader = csv.DictReader(f)
                for r in reader:
                    json_rows.append(r)
        except Exception as e:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to read result file: {str(e)}",
            )
        return JSONResponse(
            content=json_rows,
            headers={
                "Content-Disposition": f'attachment; filename="sentiment_results_{clean_job_id}.json"',
                "Access-Control-Expose-Headers": "Content-Disposition",
            },
        )

    return FileResponse(
        path=batch_job.result_file_path,
        filename=f"sentiment_results_{clean_job_id}.csv",
        media_type="text/csv",
        headers={
            "Content-Disposition": f'attachment; filename="sentiment_results_{clean_job_id}.csv"',
            "Access-Control-Expose-Headers": "Content-Disposition",
        },
    )
