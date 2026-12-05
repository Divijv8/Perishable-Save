# Convenience targets. On Windows without `make`, run the python commands directly.
PY ?= python

POLICY ?= p1

.PHONY: install data sim plots train eval eval-all seeds carousel app-data app all test lint

install:
	$(PY) -m pip install -e ".[dev,app]"

data:            ## Phase 1: catalogue, calendar, true demand
	$(PY) -m perishable_save generate

sim:             ## Phase 2: run the gut-feel (P0) policy -> censored sales, waste log
	$(PY) -m perishable_save simulate --policy p0

plots:           ## Sanity + inventory figures -> reports/figures
	$(PY) -m perishable_save plots

train:           ## Phase 4: demand recovery, quantile forecasters, calibration + stress test
	$(PY) -m perishable_save train

eval:            ## Phase 3+: P0 vs $(POLICY) on the test window + trade-off curve
	$(PY) -m perishable_save eval --policies p0 $(POLICY)

eval-all:        ## Every policy P0-P5 with sweeps + the Phase 5 ablation (~4 min)
	$(PY) -m perishable_save eval --policies p0 p1 p2 p3 p3cr p4 p5

seeds:           ## Phase 7: the matched-fill eval on 5 independent worlds (~8 min)
	$(PY) -m perishable_save seeds --jobs 5

carousel:        ## Phase 7: LinkedIn carousel PDF from the committed results
	$(PY) -m perishable_save carousel

app-data:        ## Phase 6: copy eval results into app/data (committed, so the deploy starts fast)
	$(PY) -m perishable_save app-data

app:             ## Phase 6: run the dashboard locally
	$(PY) -m streamlit run app/streamlit_app.py

all:             ## Everything end-to-end
	$(PY) -m perishable_save all

test:
	$(PY) -m pytest

lint:
	$(PY) -m ruff check src tests
