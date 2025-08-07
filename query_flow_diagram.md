# RAG System Query Processing Flow

```
┌─────────────────┐
│   FRONTEND      │
│  (script.js)    │
└─────────────────┘
         │
         │ 1. User Input
         ▼
┌─────────────────┐
│  sendMessage()  │
│  - Disable UI   │
│  - Show loading │
└─────────────────┘
         │
         │ 2. HTTP POST /api/query
         │    {query, session_id}
         ▼
┌─────────────────┐
│   FASTAPI       │
│   (app.py)      │
└─────────────────┘
         │
         │ 3. Create session if needed
         │    rag_system.query()
         ▼
┌─────────────────┐
│   RAG SYSTEM    │
│ (rag_system.py) │
└─────────────────┘
         │
         │ 4. Get conversation history
         ▼
┌─────────────────┐
│ SESSION MANAGER │
│(session_mgr.py) │
└─────────────────┘
         │
         │ 5. Conversation context
         ▼
┌─────────────────┐
│  AI GENERATOR   │
│(ai_generator.py)│
└─────────────────┘
         │
         │ 6. Claude API call with tools
         ▼
┌─────────────────┐
│ ANTHROPIC CLAUDE│
│  Function Call  │
│   Detection     │
└─────────────────┘
         │
         │ 7. Tool execution needed?
         ▼
┌─────────────────┐
│ COURSE SEARCH   │
│     TOOL        │
│(search_tools.py)│
└─────────────────┘
         │
         │ 8. Semantic search
         ▼
┌─────────────────┐
│  VECTOR STORE   │
│(vector_store.py)│
└─────────────────┘
         │
         │ 9. ChromaDB query
         ▼
┌─────────────────┐
│    CHROMADB     │
│  Similarity     │
│    Search       │
└─────────────────┘
         │
         │ 10. Relevant chunks + metadata
         ▼
┌─────────────────┐
│ COURSE SEARCH   │
│     TOOL        │
│  (return data)  │
└─────────────────┘
         │
         │ 11. Search results
         ▼
┌─────────────────┐
│ ANTHROPIC CLAUDE│
│   Synthesize    │
│    Response     │
└─────────────────┘
         │
         │ 12. Final answer
         ▼
┌─────────────────┐
│  AI GENERATOR   │
│ (track sources) │
└─────────────────┘
         │
         │ 13. Response + sources
         ▼
┌─────────────────┐
│   RAG SYSTEM    │
│ Update history  │
└─────────────────┘
         │
         │ 14. QueryResponse JSON
         ▼
┌─────────────────┐
│   FASTAPI       │
│   Return HTTP   │
└─────────────────┘
         │
         │ 15. JSON response
         ▼
┌─────────────────┐
│   FRONTEND      │
│ - Remove loading│
│ - Show response │
│ - Show sources  │
│ - Enable UI     │
└─────────────────┘
```

## Key Components & Data Flow

### Input Flow
- **User Query** → **HTTP Request** → **RAG Orchestration** → **AI Processing**

### AI Processing Pipeline
- **Claude API** → **Function Calling** → **Tool Execution** → **Vector Search** → **Context Retrieval**

### Response Flow
- **AI Synthesis** → **Response + Sources** → **Session Update** → **HTTP Response** → **UI Update**

### Data Transformations
1. **Raw Query** → **AI Prompt**
2. **Function Call** → **Search Parameters**
3. **Vector Search** → **Relevant Chunks**
4. **Context + Query** → **Synthesized Answer**
5. **Backend Response** → **UI Elements**

### Session Management
- **Session Creation** (if new)
- **History Retrieval** (context)
- **History Update** (new exchange)

### Error Handling
- Frontend: Loading states, error messages
- Backend: HTTP status codes, exception handling
- Tools: Graceful fallbacks, validation