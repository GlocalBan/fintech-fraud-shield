UV ?= uv
COMPOSE = docker compose -f infra/docker-compose.yml
PROFILES = --profile core --profile mlops --profile full

.PHONY: up-core up-mlops up-full down migrate test lint
up-core:
	$(COMPOSE) --profile core up -d

up-mlops:
	$(COMPOSE) --profile core --profile mlops up -d

up-full:
	$(COMPOSE) $(PROFILES) up -d

down:
	$(COMPOSE) $(PROFILES) down

migrate:
	$(UV) run --group serving alembic -c backend/alembic.ini upgrade head

test:
	$(UV) run --all-groups pytest -v tests/

lint:
	$(UV) run --all-groups ruff check .
	$(UV) run --all-groups mypy backend/app ml/src
