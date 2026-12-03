# Convenience targets. On Windows without `make`, run the python commands directly.
PY ?= python

POLICY ?= p1

.PHONY: install data sim plots eval all test lint

install:
	$(PY) -m pip install -e ".[dev]"

data:            ## Phase 1: catalogue, calendar, true demand
	$(PY) -m perishable_save generate

sim:             ## Phase 2: run the gut-feel (P0) policy -> censored sales, waste log
	$(PY) -m perishable_save simulate --policy p0

plots:           ## Sanity + inventory figures -> reports/figures
	$(PY) -m perishable_save plots

eval:            ## Phase 3: P0 vs $(POLICY) on the test window + trade-off curve
	$(PY) -m perishable_save eval --policies p0 $(POLICY)

all:             ## Everything end-to-end
	$(PY) -m perishable_save all

test:
	$(PY) -m pytest

lint:
	$(PY) -m ruff check src tests
