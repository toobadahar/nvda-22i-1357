PY ?= python

.PHONY: install test train up down docker-test docker-train

install:
	$(PY) -m pip install -e ".[dev]"

test:
	$(PY) -m pytest

train:
	$(PY) -m src.train

up:
	docker compose up --build -d

down:
	docker compose down

docker-test:
	docker compose exec app python -m pytest

docker-train:
	docker compose exec app python -m src.train
