import io
import shutil
import uuid
import base64
import traceback
from pathlib import Path
from datetime import datetime
from typing import Dict, Any

from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse
from fastapi.concurrency import run_in_threadpool
from paddleocr import PaddleOCRVL
from PIL import Image
import threading

app = FastAPI(title="PaddleOCRVL Service (Async)")

# --- 1. Global State & Config ---
TEMP_DIR = Path("./temp_uploads")
TEMP_DIR.mkdir(exist_ok=True)

# Simple in-memory job store.
# For production with multiple worker nodes, use Redis here instead.
# Structure: { "job_id": { "status": "PENDING"|"PROCESSING"|"SUCCESS"|"FAILURE", "result": ..., "error": ... } }
JOBS: Dict[str, Dict[str, Any]] = {}

print("Initializing PaddleOCRVL pipeline...")
# Initialize once at startup
pipeline = PaddleOCRVL()
# Lock to ensure only one OCR job runs at a time (PaddleOCRVL is not thread-safe)
pipeline_lock = threading.Lock()
print("✓ Pipeline ready")

# --- 2. Helper Functions ---

def run_ocr_task(job_id: str, input_file: Path, process_dir: Path):
    """
    The background worker function.
    Updates the JOBS dict with progress and final results.
    Runs in a thread pool via run_in_threadpool so it doesn't block the event loop.
    """
    print(f"[{job_id}] Starting background processing...")
    JOBS[job_id]["status"] = "PROCESSING"

    try:
        # A. Run Prediction (Heavy Lift)
        # Lock ensures only one call to pipeline.predict() at a time
        with pipeline_lock:
            output = pipeline.predict(input=str(input_file))

        # B. Process Results
        markdown_list = []
        markdown_images = []
        extracted_images = []

        for res in output:
            md_info = res.markdown
            markdown_list.append(md_info)
            markdown_images.append(md_info.get("markdown_images", {}))

        # Concatenate text
        markdown_text = pipeline.concatenate_markdown_pages(markdown_list)

        # Extract images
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

        # C. Save Success State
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
        # Cleanup input files
        try:
            shutil.rmtree(process_dir)
        except Exception:
            pass


async def run_ocr_task_async(job_id: str, input_file: Path, process_dir: Path):
    """
    Async wrapper that offloads the blocking run_ocr_task to a thread pool,
    keeping the event loop free to handle new requests during processing.
    """
    await run_in_threadpool(run_ocr_task, job_id, input_file, process_dir)


# --- 3. Endpoints ---

@app.get("/health")
def health():
    return {"status": "healthy", "pending_jobs": len(JOBS)}

@app.post("/ocr/submit")
async def submit_job(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...)
):
    """
    Accepts a file, saves it, and immediately returns a Task ID.
    The actual processing happens in the background without blocking the server.
    """
    allowed_types = ["application/pdf", "image/jpeg", "image/png", "image/jpg"]
    if file.content_type not in allowed_types:
        raise HTTPException(400, f"Unsupported file type: {file.content_type}")

    job_id = str(uuid.uuid4())
    process_dir = TEMP_DIR / job_id
    process_dir.mkdir(parents=True, exist_ok=True)

    file_ext = Path(file.filename).suffix
    input_file = process_dir / f"input{file_ext}"

    # Save file
    contents = await file.read()
    with open(input_file, "wb") as f:
        f.write(contents)

    # Initialize Job State
    JOBS[job_id] = {
        "status": "PENDING",
        "submitted_at": datetime.now().isoformat()
    }

    # Dispatch to thread pool via async wrapper so event loop stays free
    background_tasks.add_task(run_ocr_task_async, job_id, input_file, process_dir)

    return JSONResponse(status_code=202, content={
        "task_id": job_id,
        "message": "Job accepted",
        "status_url": f"/ocr/status/{job_id}"
    })

@app.get("/ocr/status/{task_id}")
def check_status(task_id: str):
    """
    Lightweight endpoint to check if the job is done.
    """
    job = JOBS.get(task_id)
    if not job:
        raise HTTPException(404, "Job not found")

    return {
        "task_id": task_id,
        "status": job["status"],
        "error": job.get("error")
    }

@app.get("/ocr/result/{task_id}")
def get_result(task_id: str):
    """
    Returns the heavy JSON payload only when requested.
    """
    job = JOBS.get(task_id)
    if not job:
        raise HTTPException(404, "Job not found")

    if job["status"] != "SUCCESS":
        raise HTTPException(400, f"Job is not ready. Status: {job['status']}")

    result = job["result"]

    # Optional: Clear job after retrieval to free memory
    # del JOBS[task_id]

    return result

if __name__ == "__main__":
    import uvicorn
    # workers=1 is crucial: pipeline is not process-safe.
    # Concurrency within the single process is handled by the thread pool above.
    uvicorn.run(app, host="0.0.0.0", port=8000, workers=1)
