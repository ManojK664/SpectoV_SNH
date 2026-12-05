# Contributing to CausalTwin

Thank you for exploring or extending **CausalTwin (`SNH-AI-01`)**.

## Development Setup

1. **Backend (`Python 3.12+` via `uv`)**:
   ```bash
   cd backend
   uv sync
   uv run ruff check causaltwin tests
   uv run pytest -v
   ```

2. **Frontend (`Node 22+`)**:
   ```bash
   cd frontend
   npm ci
   npm run typecheck
   npm run build
   ```

## Commit & Code Standards

- Follow **Conventional Commits** (`feat:`, `fix:`, `test:`, `docs:`, `perf:`, `ci:`, `chore:`).
- Keep backend code `ruff`-clean (`line-length <= 100`, strict imports and typing).
- Keep frontend code `tsc --noEmit`-clean with zero unused locals/parameters.
- Never commit `.venv/`, `node_modules/`, `.env`, or build artifacts (`dist/`, `*.tsbuildinfo`).
