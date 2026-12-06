PYTHON := $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
RUFF := $(if $(wildcard .venv/bin/ruff),.venv/bin/ruff,ruff)
IMAGE_NAME := sentinel-voice:latest

.PHONY: run test bench serve lint docker-build docker-run

run:
	$(PYTHON) -m src.main run-all

test:
	$(PYTHON) -m pytest -v

bench:
	$(PYTHON) -m src.main bench --count 10000

serve:
	$(PYTHON) -m src.main serve --host 0.0.0.0 --port 8000

lint:
	$(RUFF) check src tests

docker-build:
	docker build -t $(IMAGE_NAME) .

docker-run: docker-build
	docker run --rm --network none $(IMAGE_NAME)
