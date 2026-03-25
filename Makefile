.PHONY: env run test client clean check-gpu ocr run-prod run-dev setup-systemd clean-all create-base-env

# Actual file target - Robust extraction logic
base_env/bin/python:
	@echo "Setting up environment..."
	@if [ ! -f base_env.tar.gz ]; then echo "Error: base_env.tar.gz not found"; exit 1; fi
	@rm -rf base_env .temp_extract
	@mkdir -p .temp_extract
	@echo "Extracting tarball..."
	@tar -xzf base_env.tar.gz -C .temp_extract
	@echo "Locating environment root..."
	@VENV_ROOT=$$(find .temp_extract -type d -name "bin" -exec dirname {} \; | head -n 1); \
	if [ -z "$$VENV_ROOT" ]; then \
		echo "Error: Invalid archive. No 'bin' directory found."; \
		rm -rf .temp_extract; \
		exit 1; \
	fi; \
	mkdir -p base_env; \
	mv $$VENV_ROOT/* base_env/; \
	rm -rf .temp_extract
	@if [ -f requirements.txt ]; then \
		echo "Installing additional requirements..."; \
		./base_env/bin/python -m pip install -r requirements.txt; \
	fi
	@touch base_env/bin/python
	@echo "✓ Environment setup complete"

# Convenience alias for the environment
env: base_env/bin/python

check-gpu: base_env/bin/python
	@echo "Checking GPU availability..."
	@./base_env/bin/python -c "import paddle; print(f'PaddlePaddle version: {paddle.__version__}'); print(f'GPU Available: {paddle.device.is_compiled_with_cuda()}'); print(f'GPU Count: {paddle.device.cuda.device_count()}') if paddle.device.is_compiled_with_cuda() else print('No GPU detected')"

ocr: base_env/bin/python
	@if [ -z "$(FILE)" ]; then \
		echo "Usage: make ocr FILE=path/to/file.pdf [OUTDIR=output/]"; \
		exit 1; \
	fi
	./base_env/bin/python simple_ocr.py "$(FILE)" $(OUTDIR)

# Renamed from 'test' to avoid conflict with the pytest target below
client: base_env/bin/python
	@if [ -z "$(FILE)" ]; then \
		echo "Usage: make client FILE=path/to/file.pdf [MODE=markdown|full|download]"; \
		exit 1; \
	fi
	./base_env/bin/python client.py "$(FILE)" $(MODE)

# ── Test suite ────────────────────────────────────────────────────────────────
# Install pytest + test dependencies if not already present, then run the suite.
#
#   make test                    # run all tests
#   make test ARGS="-k cancel"   # run only cancel tests
#   make test ARGS="-x --tb=short"  # stop on first failure, short tracebacks
#   make test ARGS="-v -k 'not slow'"  # verbose, skip slow tests
#
TEST_DEPS := pytest pytest-asyncio httpx Pillow

test: base_env/bin/python
	@echo "Checking test dependencies..."
	@./base_env/bin/python -m pip install --quiet $(TEST_DEPS)
	@echo "Running test suite..."
	./base_env/bin/python -m pytest test_ocr_service.py -v $(ARGS)

test-fast: base_env/bin/python
	@echo "Running fast tests (skipping slow)..."
	@./base_env/bin/python -m pip install --quiet $(TEST_DEPS)
	./base_env/bin/python -m pytest test_ocr_service.py -v -k "not slow" $(ARGS)

test-cov: base_env/bin/python
	@echo "Checking coverage dependencies..."
	@./base_env/bin/python -m pip install --quiet $(TEST_DEPS) pytest-cov
	./base_env/bin/python -m pytest test_ocr_service.py -v \
		--cov=main \
		--cov-report=term-missing \
		--cov-report=html:htmlcov \
		$(ARGS)
	@echo "✓ HTML coverage report written to htmlcov/index.html"

# ─────────────────────────────────────────────────────────────────────────────

run: base_env/bin/python
	./base_env/bin/python main.py

run-dev: base_env/bin/python
	./base_env/bin/uvicorn main:app --reload --host 0.0.0.0 --port 8000

run-prod: base_env/bin/python
	./base_env/bin/uvicorn main:app --host 0.0.0.0 --port 8000 --workers 1

setup-systemd: base_env/bin/python
	@chmod +x setup_systemd.sh
	@./setup_systemd.sh

clean:
	rm -rf base_env/ __pycache__ .uv_cache temp_uploads/ .temp_extract htmlcov/ .coverage
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	find . -type f -name ".coverage" -delete

clean-all: clean
	rm -f base_env.tar.gz
