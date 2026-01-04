from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse, FileResponse
from fastapi.concurrency import run_in_threadpool
from paddleocr import PaddleOCRVL
from pathlib import Path
import tempfile
import shutil
import uuid
from datetime import datetime
import base64
from PIL import Image
import io

# Optional: Import Profiler (uncomment if you need to debug performance)
# from pyinstrument import Profiler
# from fastapi import Request

app = FastAPI(title="PaddleOCRVL Service")

# Initialize PaddleOCRVL pipeline
# This runs once on startup and stays in memory (GPU)
print("Initializing PaddleOCRVL pipeline...")
pipeline = PaddleOCRVL()
print("✓ Pipeline ready")

# Create temp directory for processing
TEMP_DIR = Path("./temp_uploads")
TEMP_DIR.mkdir(exist_ok=True)

# --- Optional Profiling Middleware (Uncomment to use) ---
# @app.middleware("http")
# async def profile_request(request: Request, call_next):
#     profiler = Profiler(interval=0.001, async_mode="enabled")
#     profiler.start()
#     response = await call_next(request)
#     profiler.stop()
#     profiler.write_html("profile_request.html")
#     return response
# --------------------------------------------------------

@app.get("/")
async def root():
    return {
        "status": "PaddleOCRVL service running",
        "version": "1.0",
        "supported_formats": ["PDF", "PNG", "JPG", "JPEG"]
    }

@app.get("/health")
async def health():
    return {"status": "healthy"}

@app.post("/ocr/markdown")
async def ocr_markdown_only(file: UploadFile = File(...)):
    """
    Fast endpoint - returns only markdown text without images.
    Uses run_in_threadpool to prevent blocking the event loop.
    """
    allowed_types = ["application/pdf", "image/jpeg", "image/png", "image/jpg"]
    if file.content_type not in allowed_types:
        raise HTTPException(400, f"Unsupported file type: {file.content_type}")
    
    process_id = str(uuid.uuid4())
    process_dir = TEMP_DIR / process_id
    process_dir.mkdir(parents=True, exist_ok=True)
    
    try:
        # Save uploaded file (I/O bound, but small files are fast)
        file_ext = Path(file.filename).suffix
        input_file = process_dir / f"input{file_ext}"
        
        contents = await file.read()
        with open(input_file, "wb") as f:
            f.write(contents)
        
        # --- SOLUTION B: Offload Heavy Prediction ---
        # pipeline.predict is CPU/GPU intensive and synchronous.
        # We await it in a threadpool so the main loop stays free.
        output = await run_in_threadpool(pipeline.predict, input=str(input_file))
        
        # Extract only markdown (skip image processing)
        markdown_list = [res.markdown for res in output]
        
        # Concatenation is fast, but we can offload if documents are huge
        markdown_text = await run_in_threadpool(pipeline.concatenate_markdown_pages, markdown_list)
        
        return {
            "markdown": markdown_text,
            "pages": len(output)
        }
    
    except Exception as e:
        import traceback
        error_detail = f"OCR processing failed: {str(e)}\n{traceback.format_exc()}"
        print(error_detail)
        raise HTTPException(500, f"OCR processing failed: {str(e)}")
    
    finally:
        # Cleanup temp files
        try:
            shutil.rmtree(process_dir)
        except:
            pass

@app.post("/ocr")
async def ocr_document(file: UploadFile = File(...)):
    """
    Process a document (PDF or image) and return markdown text with extracted images
    """
    # Validate file type
    allowed_types = ["application/pdf", "image/jpeg", "image/png", "image/jpg"]
    if file.content_type not in allowed_types:
        raise HTTPException(400, f"Unsupported file type: {file.content_type}")
    
    # Create unique processing directory
    process_id = str(uuid.uuid4())
    process_dir = TEMP_DIR / process_id
    process_dir.mkdir(parents=True, exist_ok=True)
    
    try:
        # Save uploaded file
        file_ext = Path(file.filename).suffix
        input_file = process_dir / f"input{file_ext}"
        
        contents = await file.read()
        with open(input_file, "wb") as f:
            f.write(contents)
        
        # --- SOLUTION B: Offload Heavy Prediction ---
        output = await run_in_threadpool(pipeline.predict, input=str(input_file))
        
        # Define a helper function for the heavy image processing loop
        def process_images_sync(output_data):
            markdown_list = []
            markdown_images = []
            extracted_images = []
            
            for res in output_data:
                md_info = res.markdown
                markdown_list.append(md_info)
                markdown_images.append(md_info.get("markdown_images", {}))
            
            # Concatenate markdown pages
            markdown_text = pipeline.concatenate_markdown_pages(markdown_list)
            
            # Process extracted images (heavy CPU work: PIL + Base64)
            for item in markdown_images:
                if item:
                    for path, image in item.items():
                        # Convert image to base64
                        img_buffer = io.BytesIO()
                        image.save(img_buffer, format='PNG')
                        img_base64 = base64.b64encode(img_buffer.getvalue()).decode()
                        
                        extracted_images.append({
                            "filename": path,
                            "data": img_base64,
                            "format": "png"
                        })
            return markdown_text, extracted_images

        # Run the helper in the threadpool
        markdown_text, extracted_images = await run_in_threadpool(process_images_sync, output)
        
        response_data = {
            "success": True,
            "pages": len(output),
            "markdown": markdown_text,
            "images": extracted_images,
            "processed_at": datetime.now().isoformat(),
            "filename": file.filename
        }
        
        return JSONResponse(response_data)
    
    except Exception as e:
        import traceback
        error_detail = f"OCR processing failed: {str(e)}\n{traceback.format_exc()}"
        print(error_detail)
        raise HTTPException(500, f"OCR processing failed: {str(e)}")
    
    finally:
        # Cleanup temp files
        try:
            shutil.rmtree(process_dir)
        except:
            pass

@app.post("/ocr/file")
async def ocr_document_with_files(file: UploadFile = File(...)):
    """
    Process a document and return downloadable files (markdown + images as zip)
    """
    allowed_types = ["application/pdf", "image/jpeg", "image/png", "image/jpg"]
    if file.content_type not in allowed_types:
        raise HTTPException(400, f"Unsupported file type: {file.content_type}")
    
    process_id = str(uuid.uuid4())
    process_dir = TEMP_DIR / process_id
    output_dir = process_dir / "output"
    process_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    try:
        # Save uploaded file
        file_ext = Path(file.filename).suffix
        input_file = process_dir / f"input{file_ext}"
        
        contents = await file.read()
        with open(input_file, "wb") as f:
            f.write(contents)
        
        # --- SOLUTION B: Offload Heavy Prediction ---
        output = await run_in_threadpool(pipeline.predict, input=str(input_file))
        
        # Define helper for heavy file I/O and zip creation
        def process_and_zip_sync(output_data, out_dir, proc_dir, filename):
            markdown_list = []
            markdown_images = []
            
            for res in output_data:
                md_info = res.markdown
                markdown_list.append(md_info)
                markdown_images.append(md_info.get("markdown_images", {}))
            
            # Concatenate and save markdown
            markdown_text = pipeline.concatenate_markdown_pages(markdown_list)
            md_file = out_dir / f"{Path(filename).stem}.md"
            with open(md_file, "w", encoding="utf-8") as f:
                f.write(markdown_text)
            
            # Save extracted images
            for item in markdown_images:
                if item:
                    for path, image in item.items():
                        file_path = out_dir / path
                        file_path.parent.mkdir(parents=True, exist_ok=True)
                        image.save(file_path)
            
            # Create zip file (Heavy I/O)
            zip_path = proc_dir / f"{Path(filename).stem}_ocr"
            shutil.make_archive(str(zip_path), 'zip', out_dir)
            return f"{zip_path}.zip"

        # Run helper in threadpool
        zip_file_path = await run_in_threadpool(
            process_and_zip_sync, 
            output, 
            output_dir, 
            process_dir, 
            file.filename
        )
        
        return FileResponse(
            zip_file_path,
            media_type="application/zip",
            filename=f"{Path(file.filename).stem}_ocr.zip"
        )
    
    except Exception as e:
        import traceback
        error_detail = f"OCR processing failed: {str(e)}\n{traceback.format_exc()}"
        print(error_detail)
        raise HTTPException(500, f"OCR processing failed: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    # Workers is set to 1 because you are GPU-bound
    uvicorn.run(app, host="0.0.0.0", port=8000, workers=1)
