# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Development Commands

### Running the Application
```bash
# Quick start (recommended)
chmod +x run.sh
./run.sh

# Manual start
cd backend
uv run uvicorn app:app --reload --port 8000
```

### Environment Setup
```bash
# Install dependencies (ALWAYS use uv, not pip)
uv sync

# Set up environment variables
echo "ANTHROPIC_API_KEY=your_key_here" > .env
```

### Code Quality & Formatting
```bash
# Format code with Black and isort
./scripts/format.sh

# Run linting checks (flake8, mypy)
./scripts/lint.sh

# Full quality pipeline (format + lint + test)
./scripts/quality-check.sh

# Manual commands
uv run black .           # Format with Black
uv run isort .           # Sort imports
uv run flake8 backend/   # Lint with flake8
uv run mypy backend/     # Type checking
```

### Dependency Management
**IMPORTANT**: Always use `uv` for all dependency management tasks:
- Install dependencies: `uv sync`
- Run server: `uv run uvicorn app:app --reload --port 8000`
- Add packages: `uv add package_name`
- Remove packages: `uv remove package_name`

Do NOT use `pip` directly in this project.

### Access Points
- Web Interface: `http://localhost:8000`
- API Documentation: `http://localhost:8000/docs`

## Architecture Overview

This is a **RAG (Retrieval-Augmented Generation) chatbot system** for querying course materials. The system follows this flow:

**Document Processing** → **Vector Storage** → **Semantic Retrieval** → **AI Generation** → **Response**

### Core Components

1. **RAGSystem** (`backend/rag_system.py`): Main orchestrator that coordinates document ingestion, query processing, and response generation

2. **DocumentProcessor** (`backend/document_processor.py`): Parses structured course documents with specific format:
   - Line 1: `Course Title: [title]`
   - Line 2: `Course Link: [url]`
   - Line 3: `Course Instructor: [instructor]`
   - Subsequent: Lesson markers (`Lesson N: [title]`) and content

3. **VectorStore** (`backend/vector_store.py`): Manages dual ChromaDB collections:
   - `course_catalog`: Course metadata
   - `course_content`: Content chunks with embeddings
   - Uses SentenceTransformers `all-MiniLM-L6-v2` for embeddings

4. **AIGenerator** (`backend/ai_generator.py`): Anthropic Claude integration with tool-based search using `claude-sonnet-4-20250514`

5. **SearchTools** (`backend/search_tools.py`): Function calling tools for semantic search with course/lesson filtering

6. **SessionManager** (`backend/session_manager.py`): Maintains conversation history per session

### Data Flow
1. Documents auto-load from `/docs` folder on startup
2. User queries processed through FastAPI (`backend/app.py`)
3. AI determines search needs using function calling
4. Semantic search retrieves relevant chunks
5. AI synthesizes response with sources
6. Frontend displays results with source references

### Key Configuration (`backend/config.py`)
- **Chunk Size**: 800 characters with 100 character overlap
- **Max Results**: 5 search results per query
- **Max History**: 2 conversation exchanges per session
- **Storage**: ChromaDB at `./chroma_db`

### API Endpoints
- `POST /api/query`: Main chat endpoint (query, session_id optional)
- `GET /api/courses`: Course analytics
- `GET /`: Static frontend serving

## Document Format Requirements

Course documents must follow this structure:
```
Course Title: [title]
Course Link: [url]
Course Instructor: [instructor]

Lesson 1: [title]
[lesson content...]

Lesson 2: [title]
[lesson content...]
```

Documents are automatically processed and chunked with contextual prefixes when placed in the `/docs` folder.