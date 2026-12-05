PY ?= python

.PHONY: install test train up down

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
