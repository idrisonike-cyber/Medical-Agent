# Medical Insights Agents — dev targets
PY ?= python
export PYTHONPATH := src

.PHONY: test cov eval eval-update demo index seed clean

test:
	$(PY) -m pytest -q

cov:
	$(PY) -m coverage run --source=src/mia -m pytest -q
	$(PY) -m coverage report --include="*/envelopes.py,*/schema_repair.py,*/guardrails/*"

eval:
	$(PY) evals/run_eval.py --stamp $(shell date +%Y-%m-%d 2>/dev/null || echo unstamped)

eval-update:
	$(PY) evals/run_eval.py --update-baseline

demo:
	$(PY) scripts/demo_run.py

redteam:
	$(PY) -m pytest tests/redteam -q

clean:
	rm -f .mia_checkpoints.sqlite evals/reports/*.json evals/reports/*.md
