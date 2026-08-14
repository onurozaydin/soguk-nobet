.PHONY: install train test lint typecheck quality api docker

install:
	python -m pip install -e '.[dev]'

train:
	python -m soguknobet.cli train

test:
	pytest --cov=soguknobet --cov-report=term-missing --cov-fail-under=80

lint:
	ruff check .
	ruff format --check .

typecheck:
	mypy src

quality: lint typecheck test

api:
	uvicorn soguknobet.api:app --reload

docker:
	docker compose up --build

