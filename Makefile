# `make ci` mirrors .github/workflows/ci.yml, so a green local run means a green CI run.
UV ?= uv

.PHONY: setup lint format test demo serve-demo data model eval ci clean

setup:
	$(UV) sync --all-extras

lint:
	$(UV) run ruff check src tests
	$(UV) run ruff format --check src tests

format:
	$(UV) run ruff check --fix src tests
	$(UV) run ruff format src tests

# Offline: Hugging Face is told not to touch the network. The tiny-model test skips if the model is not cached.
test:
	HF_HUB_OFFLINE=1 $(UV) run pytest -q

demo:
	HF_HUB_OFFLINE=1 $(UV) run live-captions demo --out out

serve-demo:
	$(UV) run live-captions demo --serve

data:
	$(UV) run live-captions fetch-data

model:
	$(UV) run live-captions model --models tiny,base

eval: data model
	$(UV) run live-captions eval --models tiny,base

ci: lint test demo

clean:
	rm -rf out results .pytest_cache .ruff_cache
