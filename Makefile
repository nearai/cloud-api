.PHONY: help api dev build test test-unit test-integration lint fmt check-clippy check-fmt preflight clean

help:
	@echo "NEAR AI Cloud API - Development Commands"
	@echo ""
	@echo "Quick Start:"
	@echo "  make dev           Run the API server (recommended)"
	@echo ""
	@echo "Running Services:"
	@echo "  make api           Run the API server (port 3000)"
	@echo ""
	@echo "Code Quality:"
	@echo "  make preflight     Run all checks before committing (lint, fmt, test, build)"
	@echo "  make build         Build all crates"
	@echo "  make test          Run all tests (unit + integration)"
	@echo "  make test-unit     Run unit tests only"
	@echo "  make test-integration  Run integration/e2e tests"
	@echo "  make lint          Run clippy linter (strict mode)"
	@echo "  make fmt           Format code with rustfmt"
	@echo "  make check-clippy  Check clippy without fixing"
	@echo "  make check-fmt     Check formatting without fixing"
	@echo ""
	@echo "Cleanup:"
	@echo "  make clean         Remove build artifacts"

## Services

api:
	@echo "Starting API server on http://localhost:3000"
	@echo "  Documentation: http://localhost:3000/docs"
	@echo "  OpenAPI spec: http://localhost:3000/api-docs/openapi.json"
	@echo ""
	cargo run --bin api

dev:
	@echo "Starting development environment..."
	@echo ""
	echo "Starting API server on http://localhost:3000" && \
	echo "  Documentation: http://localhost:3000/docs" && \
	echo "  OpenAPI spec: http://localhost:3000/api-docs/openapi.json" && \
	echo "" && \
	cargo run --bin api

## Building & Testing

build:
	@echo "Building all crates..."
	cargo build

test: test-unit test-integration
	@echo "All tests completed."

test-unit:
	@echo "Running unit tests..."
	cargo nextest run --lib --bins

test-integration:
	@echo "Running integration/e2e tests..."
	cargo nextest run --test '*'

lint:
	@echo "Running clippy linter (strict mode)..."
	cargo clippy --all-targets --all-features -- -D warnings

fmt:
	@echo "Formatting code with rustfmt..."
	cargo fmt

check-clippy:
	@echo "Checking clippy (without fixing)..."
	cargo clippy --all-targets --all-features -- -D warnings

check-fmt:
	@echo "Checking code formatting (without fixing)..."
	cargo fmt --check

preflight: lint fmt test build
	@echo ""
	@echo "✅ All preflight checks passed! Ready to commit."

## Cleanup

clean:
	@echo "Removing build artifacts..."
	cargo clean

.DEFAULT_GOAL := help
