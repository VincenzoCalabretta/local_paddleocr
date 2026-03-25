import io
import shutil
import uuid
import base64
import traceback
import threading
from pathlib import Path
from datetime import datetime
from typing import Dict, Any

from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse
from fastapi.concurrency import run_in_threadpool
from paddleocr import PaddleOCRVL
from PIL import Image

app = FastAPI(title="PaddleOCRVL Service (Async)")

TEMP_DIR = Path("./temp_uploads")
TEMP_DIR.mkdir(exist_ok=True)

JOBS: Dict[str, Dict[str, Any]] = {}

print("Initializing PaddleOCRVL pipeline...")
pipeline = PaddleOCRVL()
pipeline_lock = threading.Lock()
print("✓ Pipeline ready")


def run_ocr_task(job_id: str, input_file: Path, process_dir: Path):
    cancel_event: threading.Event = JOBS[job_id]["cancel_event"]

    print(f"[{job_id}] Starting background processing...")

    # ── Cancellation point 1: before we even try to acquire the lock ──────────
    if cancel_event.is_set():
        JOBS[job_id]["status"] = "CANCELLED"
        print(f"[{job_id}] Cancelled before acquiring lock.")
        shutil.rmtree(process_dir, ignore_errors=True)
        return

    JOBS[job_id]["status"] = "PROCESSING"

    try:
        # ── Cancellation point 2: we hold the lock — ask before the heavy work ─
        # We use a non-blocking acquire loop so we can check the cancel flag
        # while waiting for the lock instead of blocking indefinitely.
        while not pipeline_lock.acquire(timeout=2):
            if cancel_event.is_set():
                JOBS[job_id]["status"] = "CANCELLED"
                print(f"[{job_id}] Cancelled while waiting for pipeline lock.")
                shutil.rmtree(process_dir, ignore_errors=True)
                return

        # Lock is now held
        try:
            if cancel_event.is_set():          # final check right before predict()
                JOBS[job_id]["status"] = "CANCELLED"
                return

            output = pipeline.predict(input=str(input_file))
        finally:
            pipeline_lock.release()

        # ── Cancellation point 3: predict() finished, check before post-processing
        if cancel_event.is_set():
            JOBS[job_id]["status"] = "CANCELLED"
            print(f"[{job_id}] Cancelled after predict(), skipping post-processing.")
            return

        # Post-process results (same as before)
        markdown_list = []
        markdown_images = []
        extracted_images = []

        for res in output:
            md_info = res.markdown
            markdown_list.append(md_info)
            markdown_images.append(md_info.get("markdown_images", {}))

        markdown_text = pipeline.concatenate_markdown_pages(markdown_list)

        for item in markdown_images:
            if item:
                for path, image in item.items():
                    img_buffer = io.BytesIO()
                    image.save(img_buffer, format='PNG')
                    img_base64 = base64.b64encode(img_buffer.getvalue()).decode()
                    extracted_images.append({
                        "filename": path,
                        "data": img_base64,
                        "format": "png"
                    })

        JOBS[job_id]["result"] = {
            "pages": len(output),
            "markdown": markdown_text,
            "images": extracted_images,
            "processed_at": datetime.now().isoformat()
        }
        JOBS[job_id]["status"] = "SUCCESS"
        print(f"[{job_id}] Finished successfully.")

    except Exception as e:
        error_msg = f"{str(e)}\n{traceback.format_exc()}"
        print(f"[{job_id}] FAILED: {error_msg}")
        JOBS[job_id]["status"] = "FAILURE"
        JOBS[job_id]["error"] = str(e)

    finally:
        shutil.rmtree(process_dir, ignore_errors=True)


async def run_ocr_task_async(job_id: str, input_file: Path, process_dir: Path):
    await run_in_threadpool(run_ocr_task, job_id, input_file, process_dir)


# ── Endpoints ──────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "healthy", "pending_jobs": len(JOBS)}


@app.post("/ocr/submit")
async def submit_job(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    allowed_types = ["application/pdf", "image/jpeg", "image/png", "image/jpg"]
    if file.content_type not in allowed_types:
        raise HTTPException(400, f"Unsupported file type: {file.content_type}")

    job_id = str(uuid.uuid4())
    process_dir = TEMP_DIR / job_id
    process_dir.mkdir(parents=True, exist_ok=True)

    file_ext = Path(file.filename).suffix
    input_file = process_dir / f"input{file_ext}"

    contents = await file.read()
    with open(input_file, "wb") as f:
        f.write(contents)

    JOBS[job_id] = {
        "status": "PENDING",
        "submitted_at": datetime.now().isoformat(),
        "cancel_event": threading.Event(),   # ← new
    }

    background_tasks.add_task(run_ocr_task_async, job_id, input_file, process_dir)

    return JSONResponse(status_code=202, content={
        "task_id": job_id,
        "message": "Job accepted",
        "status_url": f"/ocr/status/{job_id}",
        "cancel_url": f"/ocr/cancel/{job_id}",  # ← advertise it
    })


@app.post("/ocr/cancel/{task_id}", status_code=200)
def cancel_job(task_id: str):
    """
    Signals the background worker to stop at the next cooperative checkpoint.
    If the job is PENDING, it is cancelled immediately.
    If it is PROCESSING, cancellation takes effect at the next checkpoint
    (before or after pipeline.predict(), since predict() itself is opaque).
    """
    job = JOBS.get(task_id)
    if not job:
        raise HTTPException(404, "Job not found")

    status = job["status"]
    if status in ("SUCCESS", "FAILURE", "CANCELLED"):
        return {"task_id": task_id, "message": f"Job already in terminal state: {status}"}

    job["cancel_event"].set()
    return {"task_id": task_id, "message": "Cancellation requested. Job will stop at next checkpoint."}


@app.get("/ocr/status/{task_id}")
def check_status(task_id: str):
    job = JOBS.get(task_id)
    if not job:
        raise HTTPException(404, "Job not found")
    return {
        "task_id": task_id,
        "status": job["status"],
        "error": job.get("error"),
    }


@app.get("/ocr/result/{task_id}")
def get_result(task_id: str):
    job = JOBS.get(task_id)
    if not job:
        raise HTTPException(404, "Job not found")
    if job["status"] != "SUCCESS":
        raise HTTPException(400, f"Job is not ready. Status: {job['status']}")
    return job["result"]


@app.delete("/ocr/job/{task_id}", status_code=200)
def delete_job(task_id: str):
    """Optional: evict a terminal job from memory."""
    job = JOBS.get(task_id)
    if not job:
        raise HTTPException(404, "Job not found")
    if job["status"] not in ("SUCCESS", "FAILURE", "CANCELLED"):
        raise HTTPException(409, "Cannot delete a running job. Cancel it first.")
    del JOBS[task_id]
    return {"task_id": task_id, "message": "Job deleted."}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, workers=1)
