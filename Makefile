# Makefile for orbital-hj-reachability-4d
# Hamilton-Jacobi reachability analysis for 4D planar orbital dynamics

.PHONY: help install install-dev run_brt make_plots lint format test clean

# Default target
help:
	@echo "=============================================="
	@echo "  Orbital HJ Reachability - Available Commands"
	@echo "=============================================="
	@echo ""
	@echo "Setup:"
	@echo "  make install        Install package and dependencies"
	@echo "  make install-dev    Install with development dependencies"
	@echo ""
	@echo "Run:"
	@echo "  make run_brt        Compute BRT (legacy script)"
	@echo "  make run_brt_4d     Compute 4D BRT with timestamped output"
	@echo "  make run_brt_4d_dry Quick dry run with tiny grid"
	@echo "  make make_plots     Generate visualization plots"
	@echo "  make make_figures   Publication figures (needs EXP_DIR=...)"
	@echo "  make validate       Validate results (needs EXP_DIR=...)"
	@echo "  make run_all_4d     Run 4D BRT + plots"
	@echo ""
	@echo "Development:"
	@echo "  make lint           Run linters (ruff, mypy)"
	@echo "  make format         Format code with black and ruff"
	@echo "  make test           Run pytest test suite"
	@echo "  make test-cov       Run tests with coverage report"
	@echo ""
	@echo "Maintenance:"
	@echo "  make clean          Remove generated files and caches"
	@echo "  make clean-all      Remove all generated files including results"
	@echo ""

# ============================================
# Installation
# ============================================

install:
	pip install -e .

install-dev:
	pip install -e ".[dev]"

# ============================================
# Main Pipeline
# ============================================

run_brt:
	@echo "Computing Backward Reachable Tube..."
	python scripts/run_brt.py

run_brt_verbose:
	@echo "Computing Backward Reachable Tube (verbose)..."
	python scripts/run_brt.py --verbose

# New 4D BRT script with timestamped outputs
run_brt_4d:
	@echo "Computing 4D BRT with timestamped output..."
	python scripts/run_brt_4d.py

run_brt_4d_verbose:
	@echo "Computing 4D BRT (verbose)..."
	python scripts/run_brt_4d.py --verbose

run_brt_4d_dry:
	@echo "Running 4D BRT dry run (quick test)..."
	python scripts/run_brt_4d.py --dry-run --verbose

make_plots:
	@echo "Generating plots..."
	python scripts/make_plots.py

make_plots_show:
	@echo "Generating and displaying plots..."
	python scripts/make_plots.py --show

# Publication-quality reachability figures
make_figures:
	@if [ -z "$(EXP_DIR)" ]; then \
		echo "Usage: make make_figures EXP_DIR=results/value/brt_orbital_4d_..."; \
		exit 1; \
	fi
	python scripts/make_reachability_figures.py --exp_dir $(EXP_DIR)

make_figures_custom:
	@if [ -z "$(EXP_DIR)" ]; then \
		echo "Usage: make make_figures_custom EXP_DIR=... TIME_MINUTES='0 10 20 30'"; \
		exit 1; \
	fi
	python scripts/make_reachability_figures.py --exp_dir $(EXP_DIR) \
		--time_minutes $(or $(TIME_MINUTES), 0 5 10 15)

# Validation
validate:
	@if [ -z "$(EXP_DIR)" ]; then \
		echo "Usage: make validate EXP_DIR=results/value/brt_orbital_4d_..."; \
		exit 1; \
	fi
	python scripts/validate_value_function.py --exp_dir $(EXP_DIR)

validate_quick:
	@if [ -z "$(EXP_DIR)" ]; then \
		echo "Usage: make validate_quick EXP_DIR=results/value/brt_orbital_4d_..."; \
		exit 1; \
	fi
	python scripts/validate_value_function.py --exp_dir $(EXP_DIR) --no-plots --n_samples 100

run_all: run_brt make_plots
	@echo "Pipeline complete!"

run_all_4d: run_brt_4d make_plots
	@echo "4D Pipeline complete!"

# Run with custom config
run_brt_config:
	@if [ -z "$(CONFIG)" ]; then \
		echo "Usage: make run_brt_config CONFIG=path/to/config.yaml"; \
		exit 1; \
	fi
	python scripts/run_brt.py --config $(CONFIG)

run_brt_4d_config:
	@if [ -z "$(CONFIG)" ]; then \
		echo "Usage: make run_brt_4d_config CONFIG=path/to/config.yaml"; \
		exit 1; \
	fi
	python scripts/run_brt_4d.py --config $(CONFIG)

# ============================================
# Development
# ============================================

lint:
	@echo "Running ruff..."
	ruff check src/ scripts/ tests/
	@echo ""
	@echo "Running mypy..."
	mypy src/orbital_hj/ --ignore-missing-imports || true

format:
	@echo "Formatting with black..."
	black src/ scripts/ tests/
	@echo ""
	@echo "Sorting imports with ruff..."
	ruff check --fix --select I src/ scripts/ tests/

test:
	pytest tests/ -v

test-cov:
	pytest tests/ -v --cov=src/orbital_hj --cov-report=term-missing --cov-report=html

test-quick:
	pytest tests/ -v -x --tb=short

# ============================================
# Maintenance
# ============================================

clean:
	@echo "Cleaning Python caches..."
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".ruff_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".mypy_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	find . -type f -name "*.pyo" -delete 2>/dev/null || true
	rm -rf htmlcov/ .coverage 2>/dev/null || true
	@echo "Clean complete."

clean-results:
	@echo "Cleaning results..."
	rm -rf results/value/*.npy results/value/*.npz 2>/dev/null || true
	rm -rf results/figures/*.png results/figures/*.pdf results/figures/*.svg 2>/dev/null || true
	rm -rf results/logs/*.log results/logs/*.txt 2>/dev/null || true
	@echo "Results cleaned."

clean-all: clean clean-results
	@echo "Full clean complete."

# ============================================
# Convenience Targets
# ============================================

# Check that everything is working
check: lint test
	@echo "All checks passed!"

# Setup development environment from scratch
dev-setup: install-dev
	@echo "Development environment ready!"
