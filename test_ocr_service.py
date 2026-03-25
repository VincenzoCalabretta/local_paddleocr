"""
test_ocr_service.py — Test suite for PaddleOCRVL Service

Run with:
    pytest test_ocr_service.py -v
    pytest test_ocr_service.py -v -k "not slow"      # skip slow/integration tests
    pytest test_ocr_service.py -v --tb=short          # shorter tracebacks

Requirements:
    pip install pytest pytest-asyncio httpx Pillow
"""

import io
import json
import threading
import time
import uuid
from pathlib import Path
from unittest.mock import MagicMock, patch, PropertyMock
import base64

import pytest
from fastapi.testclient import TestClient
from PIL import Image


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_png_bytes(width: int = 100, height: int = 50, color: str = "white") -> bytes:
    """Return raw bytes of a minimal valid PNG."""
    img = Image.new("RGB", (width, height), color=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_pdf_bytes() -> bytes:
    """Return the bytes of a minimal valid 1-page PDF."""
    return (
        b"%PDF-1.4\n"
        b"1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n"
        b"2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj\n"
        b"3 0 obj<</Type/Page/MediaBox[0 0 612 792]/Parent 2 0 R>>endobj\n"
        b"xref\n0 4\n0000000000 65535 f \n"
        b"0000000009 00000 n \n0000000058 00000 n \n0000000115 00000 n \n"
        b"trailer<</Size 4/Root 1 0 R>>\nstartxref\n190\n%%EOF"
    )


def _make_mock_pipeline_output(text: str = "Hello World", n_pages: int = 1):
    """Build a list of mock objects that mimic PaddleOCRVL output."""
    results = []
    for _ in range(n_pages):
        mock_res = MagicMock()
        mock_res.markdown = {
            "markdown": text,
            "markdown_images": {},
        }
        results.append(mock_res)
    return results


def _poll_until_done(client: TestClient, task_id: str, timeout: float = 5.0, interval: float = 0.05) -> dict:
    """Poll /ocr/status/{task_id} until the job leaves PENDING/PROCESSING."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        resp = client.get(f"/ocr/status/{task_id}")
        assert resp.status_code == 200
        data = resp.json()
        if data["status"] not in ("PENDING", "PROCESSING"):
            return data
        time.sleep(interval)
    raise TimeoutError(f"Job {task_id} did not finish within {timeout}s")


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def mock_pipeline():
    """Module-scoped fixture that patches PaddleOCRVL for the entire test session."""
    with patch("paddleocr.PaddleOCRVL") as MockClass:
        instance = MagicMock()
        MockClass.return_value = instance
        instance.predict.return_value = _make_mock_pipeline_output()
        instance.concatenate_markdown_pages.return_value = "Hello World"
        yield instance


@pytest.fixture(scope="module")
def client(mock_pipeline):
    import importlib, sys
    for mod in list(sys.modules.keys()):
        if "main" in mod or "app" in mod:
            sys.modules.pop(mod, None)

    from main import app  # noqa: E402
    return TestClient(app, raise_server_exceptions=False)


@pytest.fixture(autouse=True)
def async_worker_to_thread():
    """
    Bypass Starlette's synchronous TestClient background task execution.
    We mock `run_ocr_task_async` to spawn a real daemon thread so that
    the HTTP response returns immediately and the task runs concurrently,
    avoiding deadlocks when tests block the worker utilizing barriers.
    """
    import main
    def spawn_thread(*args, **kwargs):
        t = threading.Thread(target=main.run_ocr_task, args=args, kwargs=kwargs)
        t.daemon = True
        t.start()

    with patch("main.run_ocr_task_async", new=spawn_thread):
        yield


@pytest.fixture(autouse=True)
def reset_pipeline_mock(mock_pipeline):
    """Ensure every test starts with a clean mock_pipeline to prevent cascading errors."""
    yield
    mock_pipeline.predict.reset_mock()
    mock_pipeline.predict.side_effect = None
    mock_pipeline.predict.return_value = _make_mock_pipeline_output()
    
    mock_pipeline.concatenate_markdown_pages.reset_mock()
    mock_pipeline.concatenate_markdown_pages.side_effect = None
    mock_pipeline.concatenate_markdown_pages.return_value = "Hello World"


@pytest.fixture()
def png_file():
    return ("test.png", _make_png_bytes(), "image/png")


@pytest.fixture()
def pdf_file():
    return ("test.pdf", _make_pdf_bytes(), "application/pdf")


# ---------------------------------------------------------------------------
# 1. Health Check
# ---------------------------------------------------------------------------

class TestHealth:
    def test_health_returns_200(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200

    def test_health_body_structure(self, client):
        data = client.get("/health").json()
        assert "status" in data
        assert data["status"] == "healthy"
        assert "pending_jobs" in data
        assert isinstance(data["pending_jobs"], int)


# ---------------------------------------------------------------------------
# 2. Submit endpoint — validation
# ---------------------------------------------------------------------------

class TestSubmitValidation:
    def test_reject_missing_file(self, client):
        resp = client.post("/ocr/submit")
        assert resp.status_code == 422 

    def test_reject_unsupported_mime(self, client):
        resp = client.post(
            "/ocr/submit",
            files={"file": ("doc.txt", b"hello", "text/plain")},
        )
        assert resp.status_code == 400
        assert "Unsupported" in resp.json()["detail"]

    def test_reject_gif(self, client):
        resp = client.post(
            "/ocr/submit",
            files={"file": ("anim.gif", b"GIF89a", "image/gif")},
        )
        assert resp.status_code == 400

    @pytest.mark.parametrize("mime", ["image/jpeg", "image/jpg"])
    def test_accept_jpeg(self, client, mock_pipeline, mime):
        jpeg_bytes = _make_png_bytes() 
        resp = client.post("/ocr/submit", files={"file": ("img.jpg", jpeg_bytes, mime)})
        assert resp.status_code == 202


# ---------------------------------------------------------------------------
# 3. Submit endpoint — happy-path response shape
# ---------------------------------------------------------------------------

class TestSubmitResponse:
    def test_returns_202(self, client, png_file):
        resp = client.post("/ocr/submit", files={"file": png_file})
        assert resp.status_code == 202

    def test_response_contains_task_id(self, client, png_file):
        data = client.post("/ocr/submit", files={"file": png_file}).json()
        assert "task_id" in data
        uuid.UUID(data["task_id"])

    def test_response_contains_status_url(self, client, png_file):
        data = client.post("/ocr/submit", files={"file": png_file}).json()
        task_id = data["task_id"]
        assert data.get("status_url") == f"/ocr/status/{task_id}"

    def test_response_contains_cancel_url(self, client, png_file):
        data = client.post("/ocr/submit", files={"file": png_file}).json()
        task_id = data["task_id"]
        assert data.get("cancel_url") == f"/ocr/cancel/{task_id}"

    def test_each_submit_gets_unique_id(self, client, png_file):
        ids = {
            client.post("/ocr/submit", files={"file": png_file}).json()["task_id"]
            for _ in range(5)
        }
        assert len(ids) == 5

    def test_pdf_accepted(self, client, pdf_file):
        resp = client.post("/ocr/submit", files={"file": pdf_file})
        assert resp.status_code == 202


# ---------------------------------------------------------------------------
# 4. Status endpoint
# ---------------------------------------------------------------------------

class TestStatus:
    def test_unknown_task_returns_404(self, client):
        resp = client.get("/ocr/status/does-not-exist")
        assert resp.status_code == 404

    def test_pending_status_immediately_after_submit(self, client, mock_pipeline):
        barrier = threading.Barrier(2, timeout=5)

        def slow_predict(*args, **kwargs):
            barrier.wait()   
            barrier.wait()   
            return _make_mock_pipeline_output()

        mock_pipeline.predict.side_effect = slow_predict

        resp = client.post("/ocr/submit", files={"file": ("t.png", _make_png_bytes(), "image/png")})
        task_id = resp.json()["task_id"]

        barrier.wait()  
        try:
            status_resp = client.get(f"/ocr/status/{task_id}")
            assert status_resp.status_code == 200
            assert status_resp.json()["status"] in ("PENDING", "PROCESSING")
        finally:
            barrier.wait()  

    def test_success_status_after_completion(self, client, png_file):
        task_id = client.post("/ocr/submit", files={"file": png_file}).json()["task_id"]
        result = _poll_until_done(client, task_id)
        assert result["status"] == "SUCCESS"

    def test_status_has_no_error_on_success(self, client, mock_pipeline, png_file):
        mock_pipeline.concatenate_markdown_pages.return_value = "ok"

        task_id = client.post("/ocr/submit", files={"file": png_file}).json()["task_id"]
        result = _poll_until_done(client, task_id)
        assert result.get("error") is None

    def test_failure_status_when_pipeline_raises(self, client, mock_pipeline, png_file):
        mock_pipeline.predict.side_effect = RuntimeError("GPU OOM")

        task_id = client.post("/ocr/submit", files={"file": png_file}).json()["task_id"]
        result = _poll_until_done(client, task_id)

        assert result["status"] == "FAILURE"
        assert result["error"] is not None


# ---------------------------------------------------------------------------
# 5. Result endpoint
# ---------------------------------------------------------------------------

class TestResult:
    def test_unknown_task_returns_404(self, client):
        assert client.get("/ocr/result/does-not-exist").status_code == 404

    def test_result_before_completion_returns_400(self, client, mock_pipeline):
        barrier = threading.Barrier(2, timeout=5)

        def blocked(*a, **kw):
            barrier.wait()
            barrier.wait()
            return _make_mock_pipeline_output()

        mock_pipeline.predict.side_effect = blocked

        task_id = client.post(
            "/ocr/submit",
            files={"file": ("t.png", _make_png_bytes(), "image/png")},
        ).json()["task_id"]
        
        barrier.wait()
        try:
            resp = client.get(f"/ocr/result/{task_id}")
            assert resp.status_code == 400
        finally:
            barrier.wait()

    def test_result_shape_on_success(self, client, mock_pipeline, png_file):
        expected_text = "Extracted markdown text"
        mock_pipeline.predict.return_value = _make_mock_pipeline_output(expected_text)
        mock_pipeline.concatenate_markdown_pages.return_value = expected_text

        task_id = client.post("/ocr/submit", files={"file": png_file}).json()["task_id"]
        _poll_until_done(client, task_id)

        result = client.get(f"/ocr/result/{task_id}").json()
        assert result["markdown"] == expected_text
        assert isinstance(result["pages"], int)
        assert result["pages"] >= 1
        assert isinstance(result["images"], list)
        assert "processed_at" in result

    def test_result_page_count_matches_output(self, client, mock_pipeline, png_file):
        n = 3
        mock_pipeline.predict.return_value = _make_mock_pipeline_output(n_pages=n)
        mock_pipeline.concatenate_markdown_pages.return_value = "multi"

        task_id = client.post("/ocr/submit", files={"file": png_file}).json()["task_id"]
        _poll_until_done(client, task_id)

        assert client.get(f"/ocr/result/{task_id}").json()["pages"] == n

    def test_extracted_images_base64_valid(self, client, mock_pipeline, png_file):
        img = Image.new("RGB", (10, 10), "red")

        mock_res = MagicMock()
        mock_res.markdown = {
            "markdown": "text",
            "markdown_images": {"page_0_img_0.png": img},
        }
        mock_pipeline.predict.return_value = [mock_res]

        task_id = client.post("/ocr/submit", files={"file": png_file}).json()["task_id"]
        _poll_until_done(client, task_id)

        images = client.get(f"/ocr/result/{task_id}").json()["images"]
        assert len(images) == 1
        img_entry = images[0]
        assert img_entry["format"] == "png"
        raw = base64.b64decode(img_entry["data"])
        recovered = Image.open(io.BytesIO(raw))
        assert recovered.size == (10, 10)


# ---------------------------------------------------------------------------
# 6. Cancel endpoint
# ---------------------------------------------------------------------------

class TestCancel:
    def test_cancel_unknown_task_returns_404(self, client):
        assert client.post("/ocr/cancel/no-such-id").status_code == 404

    def test_cancel_pending_job(self, client, mock_pipeline):
        barrier = threading.Barrier(2, timeout=5)

        def held(*a, **kw):
            barrier.wait()
            barrier.wait()
            return _make_mock_pipeline_output()

        mock_pipeline.predict.side_effect = held

        task_id = client.post(
            "/ocr/submit",
            files={"file": ("t.png", _make_png_bytes(), "image/png")},
        ).json()["task_id"]

        barrier.wait()
        try:
            cancel_resp = client.post(f"/ocr/cancel/{task_id}")
            assert cancel_resp.status_code == 200
        finally:
            barrier.wait()

    def test_cancel_returns_message(self, client, mock_pipeline, png_file):
        task_id = client.post("/ocr/submit", files={"file": png_file}).json()["task_id"]
        data = client.post(f"/ocr/cancel/{task_id}").json()
        assert "task_id" in data
        assert data["task_id"] == task_id
        assert "message" in data

    def test_cancel_terminal_job_is_idempotent(self, client, mock_pipeline, png_file):
        mock_pipeline.concatenate_markdown_pages.return_value = "done"

        task_id = client.post("/ocr/submit", files={"file": png_file}).json()["task_id"]
        _poll_until_done(client, task_id)

        resp = client.post(f"/ocr/cancel/{task_id}")
        assert resp.status_code == 200
        assert "terminal" in resp.json()["message"].lower()

    def test_cancel_cancelled_job_is_idempotent(self, client, mock_pipeline):
        barrier = threading.Barrier(2, timeout=5)

        def held(*a, **kw):
            barrier.wait()
            barrier.wait()
            return _make_mock_pipeline_output()

        mock_pipeline.predict.side_effect = held

        task_id = client.post(
            "/ocr/submit",
            files={"file": ("t.png", _make_png_bytes(), "image/png")},
        ).json()["task_id"]

        barrier.wait()
        try:
            client.post(f"/ocr/cancel/{task_id}")      
            resp2 = client.post(f"/ocr/cancel/{task_id}")  
            assert resp2.status_code == 200
        finally:
            barrier.wait()


# ---------------------------------------------------------------------------
# 7. Delete endpoint
# ---------------------------------------------------------------------------

class TestDelete:
    def test_delete_unknown_returns_404(self, client):
        assert client.delete("/ocr/job/no-such-id").status_code == 404

    def test_delete_successful_job(self, client, mock_pipeline, png_file):
        task_id = client.post("/ocr/submit", files={"file": png_file}).json()["task_id"]
        _poll_until_done(client, task_id)

        del_resp = client.delete(f"/ocr/job/{task_id}")
        assert del_resp.status_code == 200

        assert client.get(f"/ocr/status/{task_id}").status_code == 404

    def test_delete_running_job_returns_409(self, client, mock_pipeline):
        barrier = threading.Barrier(2, timeout=5)

        def held(*a, **kw):
            barrier.wait()
            barrier.wait()
            return _make_mock_pipeline_output()

        mock_pipeline.predict.side_effect = held

        task_id = client.post(
            "/ocr/submit",
            files={"file": ("t.png", _make_png_bytes(), "image/png")},
        ).json()["task_id"]

        barrier.wait()
        try:
            resp = client.delete(f"/ocr/job/{task_id}")
            assert resp.status_code == 409
        finally:
            barrier.wait()


# ---------------------------------------------------------------------------
# 8. Pipeline lock — only one job runs at a time
# ---------------------------------------------------------------------------

class TestConcurrency:
    def test_pipeline_called_once_per_job(self, client, mock_pipeline, png_file):
        task_id = client.post("/ocr/submit", files={"file": png_file}).json()["task_id"]
        _poll_until_done(client, task_id)

        assert mock_pipeline.predict.call_count == 1

    def test_sequential_jobs_both_succeed(self, client, mock_pipeline, png_file):
        ids = []
        for _ in range(2):
            ids.append(client.post("/ocr/submit", files={"file": png_file}).json()["task_id"])

        for task_id in ids:
            result = _poll_until_done(client, task_id, timeout=10)
            assert result["status"] == "SUCCESS", f"Job {task_id} did not succeed"


# ---------------------------------------------------------------------------
# 9. Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    def test_empty_file_does_not_crash_server(self, client):
        resp = client.post(
            "/ocr/submit",
            files={"file": ("empty.png", b"", "image/png")},
        )
        assert resp.status_code in (202, 400, 422)

    def test_pipeline_returning_no_images(self, client, mock_pipeline, png_file):
        mock_res = MagicMock()
        mock_res.markdown = {"markdown": "no images here", "markdown_images": {}}
        mock_pipeline.predict.return_value = [mock_res]
        mock_pipeline.concatenate_markdown_pages.return_value = "no images here"

        task_id = client.post("/ocr/submit", files={"file": png_file}).json()["task_id"]
        _poll_until_done(client, task_id)

        result = client.get(f"/ocr/result/{task_id}").json()
        assert result["images"] == []

    def test_result_is_retrievable_multiple_times(self, client, mock_pipeline, png_file):
        mock_pipeline.predict.return_value = _make_mock_pipeline_output("repeat")
        mock_pipeline.concatenate_markdown_pages.return_value = "repeat"

        task_id = client.post("/ocr/submit", files={"file": png_file}).json()["task_id"]
        _poll_until_done(client, task_id)

        r1 = client.get(f"/ocr/result/{task_id}").json()
        r2 = client.get(f"/ocr/result/{task_id}").json()
        assert r1["markdown"] == r2["markdown"]

    def test_failure_job_result_endpoint_returns_400(self, client, mock_pipeline, png_file):
        mock_pipeline.predict.side_effect = ValueError("bad input")

        task_id = client.post("/ocr/submit", files={"file": png_file}).json()["task_id"]
        _poll_until_done(client, task_id)

        assert client.get(f"/ocr/result/{task_id}").status_code == 400

    def test_markdown_images_with_none_value_skipped(self, client, mock_pipeline, png_file):
        mock_res = MagicMock()
        mock_res.markdown = {
            "markdown": "text",
            "markdown_images": {"ghost.png": None},
        }
        mock_pipeline.predict.return_value = [mock_res]
        mock_pipeline.concatenate_markdown_pages.return_value = "text"

        task_id = client.post("/ocr/submit", files={"file": png_file}).json()["task_id"]
        result = _poll_until_done(client, task_id)
        assert result["status"] in ("SUCCESS", "FAILURE")
