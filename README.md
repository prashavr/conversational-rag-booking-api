
# Conversational RAG & Interview Booking API

![Python](https://img.shields.io/badge/Python-3.14-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688)
![Qdrant](https://img.shields.io/badge/Qdrant-Vector_Database-red)
![Redis](https://img.shields.io/badge/Redis-Conversation_Memory-red)
![SQLite](https://img.shields.io/badge/SQLite-Database-003B57)
![Ollama](https://img.shields.io/badge/Ollama-Local_LLM-black)
![Tests](https://img.shields.io/badge/Tests-336_Passed-brightgreen)

A conversational backend API that combines Retrieval-Augmented Generation (RAG), persistent conversation memory, and an interactive interview scheduling system.

Built with FastAPI, the application allows users to upload documents, ask context-aware questions, receive source-grounded answers, and schedule interviews through a multi-turn conversational interface.

The application uses local embedding and language models, eliminating the requirement for paid external AI APIs.

## Table of Contents

- [Key Features](#key-features)
- [Technology Stack](#technology-stack)
- [System Architecture](#system-architecture)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Configuration](#configuration)
- [API Endpoints](#api-endpoints)
- [Usage Examples](#usage-examples)
- [Interview Booking Rules](#interview-booking-rules)
- [Testing](#testing)
- [Engineering Decisions](#engineering-decisions)
- [Known Limitations](#known-limitations)
- [Future Improvements](#future-improvements)

## Key Features

### Document Processing

- PDF and TXT document uploads.
- File type, content, and size validation.
- Maximum document size of 10 MB.
- Text extraction using PyPDF.
- Token-aware document chunking with overlap.
- Automatic embedding generation.
- Persistent vector storage with document metadata.

### Retrieval-Augmented Generation

- Local sentence-transformer embeddings.
- 384-dimensional document and query vectors.
- Cosine similarity search using Qdrant.
- Absolute and relative relevance filtering.
- Context-aware prompt construction.
- Local answer generation using Llama 3.1 8B.
- Source references and retrieval scores.
- Insufficient-context handling.

### Conversational Memory

- UUID-based conversation sessions.
- Redis-backed conversation history.
- Multi-turn question answering.
- Contextual query rewriting.
- Fallback retrieval for ambiguous follow-up questions.
- Automatic conversation expiration.
- Bounded conversation history.

### Interview Booking

- Rule-based booking intent detection.
- Multi-turn collection of candidate information.
- Email and schedule validation.
- Explicit booking confirmation.
- Cancellation of unfinished booking requests.
- Persistent interview reservations using SQLite.
- Interview availability checking.
- Duplicate slot prevention.
- Alternative slot suggestions after booking conflicts.
- Automatic booking state expiration.
- Seamless transition between booking and RAG modes.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| FastAPI | REST API framework |
| Uvicorn | ASGI application server |
| Pydantic | Request validation and configuration |
| Sentence Transformers | Local vector embeddings |
| all-MiniLM-L6-v2 | Embedding model |
| Qdrant | Vector database and similarity search |
| Ollama | Local language model runtime |
| Llama 3.1 8B | Answer generation and query rewriting |
| Redis | Conversation history and booking state |
| SQLite | Persistent interview storage |
| SQLAlchemy | Database ORM and transactions |
| PyPDF | PDF text extraction |
| HTTPX | Asynchronous HTTP communication |
| Docker Compose | Supporting service infrastructure |
| Pytest | Automated testing |

## System Architecture

```mermaid
flowchart TD
    Client["Client / Swagger UI"] --> API["FastAPI Application"]

    API --> Upload["Document Upload"]
    API --> Chat["Conversational Chat"]
    API --> Interviews["Interview REST API"]

    Upload --> Extraction["Text Extraction"]
    Extraction --> Chunking["Token-Aware Chunking"]
    Chunking --> Embeddings["Sentence Transformers"]
    Embeddings --> Qdrant[("Qdrant Vector Database")]

    Chat --> Router{"Booking Intent or Active Booking?"}

    Router -->|No| History["Conversation History"]
    History <--> Redis[("Redis")]
    History --> Rewrite["Contextual Query Rewriting"]
    Rewrite <--> Ollama["Ollama - Llama 3.1 8B"]
    Rewrite --> QueryEmbedding["Query Embedding"]
    QueryEmbedding --> Retrieval["Vector Retrieval"]
    Retrieval <--> Qdrant
    Retrieval --> Filtering["Relevance Filtering"]
    Filtering --> Prompt["Context and Prompt Construction"]
    Prompt --> Generation["Answer Generation"]
    Generation <--> Ollama
    Generation --> Response["Answer with Sources"]
    Response --> Redis

    Router -->|Yes| Workflow["Booking Workflow"]
    Workflow <--> Redis
    Workflow --> Validation["Candidate and Schedule Validation"]
    Validation --> Confirmation["Explicit Confirmation"]
    Confirmation --> Booking["Booking Service"]

    Interviews --> Booking
    Booking <--> SQLite[("SQLite Database")]
    Booking --> BookingResponse["Booking Result"]
```

### Document Ingestion Pipeline

```text
PDF / TXT
    |
    v
Text Extraction
    |
    v
Token-Aware Chunking
    |
    v
Local Embedding Generation
    |
    v
Qdrant Vector Storage
```

Documents are converted into overlapping token-based chunks.

Each chunk is embedded using all-MiniLM-L6-v2 and stored in Qdrant together with its document ID, filename, chunk index, and original text.

### RAG Question-Answering Pipeline

```text
User Question
    |
    v
Conversation History
    |
    v
Contextual Query Rewriting
    |
    v
Query Embedding
    |
    v
Qdrant Similarity Search
    |
    v
Relevance Filtering
    |
    v
Prompt Construction
    |
    v
Local LLM Generation
    |
    v
Answer and Sources
```

The retrieval pipeline uses both an absolute similarity threshold and a relative relevance threshold to reduce irrelevant context.

If no sufficiently relevant document chunks are found, the application returns an insufficient-information response.

### Interview Booking Workflow

```mermaid
stateDiagram-v2
    [*] --> CandidateName: Booking intent detected
    CandidateName --> Email: Valid name
    Email --> InterviewDate: Valid email
    InterviewDate --> InterviewTime: Valid date
    InterviewTime --> Confirmation: Valid time
    Confirmation --> Execution: User confirms
    Execution --> Completed: Booking succeeds
    Execution --> InterviewTime: Slot occupied
    Execution --> InterviewDate: No available slots
    Completed --> [*]

    CandidateName --> Cancelled: Cancel
    Email --> Cancelled: Cancel
    InterviewDate --> Cancelled: Cancel
    InterviewTime --> Cancelled: Cancel
    Confirmation --> Cancelled: Cancel
    Cancelled --> [*]
```

Booking state is stored separately from normal RAG conversation history.

The database reservation is created only after explicit user confirmation.

## Project Structure

```text
conversational-rag-booking-api/
|
|-- app/
|   |-- core/
|   |   `-- config.py
|   |
|   |-- db/
|   |   `-- database.py
|   |
|   |-- models/
|   |   `-- interview.py
|   |
|   |-- routers/
|   |   |-- chat.py
|   |   |-- documents.py
|   |   `-- interviews.py
|   |
|   |-- schemas/
|   |   |-- booking_state.py
|   |   |-- chat.py
|   |   |-- document.py
|   |   `-- interview.py
|   |
|   |-- services/
|   |   |-- booking.py
|   |   |-- booking_execution.py
|   |   |-- booking_intent.py
|   |   |-- booking_state.py
|   |   |-- booking_workflow.py
|   |   |-- chunking.py
|   |   |-- conversation.py
|   |   |-- embedding.py
|   |   |-- ingestion.py
|   |   |-- llm.py
|   |   |-- memory.py
|   |   |-- prompt.py
|   |   |-- query_rewriter.py
|   |   |-- rag.py
|   |   |-- token_chunking.py
|   |   `-- vector_store.py
|   |
|   `-- main.py
|
|-- tests/
|   |-- test_booking.py
|   |-- test_booking_concurrency.py
|   |-- test_booking_execution.py
|   |-- test_booking_intent.py
|   |-- test_booking_state.py
|   |-- test_booking_workflow.py
|   |-- test_chat.py
|   |-- test_chunking.py
|   |-- test_conversation.py
|   |-- test_documents.py
|   |-- test_embedding.py
|   |-- test_ingestion.py
|   |-- test_interview_schema.py
|   |-- test_interviews.py
|   |-- test_llm.py
|   |-- test_memory.py
|   |-- test_prompt.py
|   |-- test_query_rewriter.py
|   |-- test_rag.py
|   |-- test_token_chunking.py
|   `-- test_vector_store.py
|
|-- .gitignore
|-- docker-compose.yml
|-- requirements.txt
`-- README.md
```

Package initialization files are omitted from the directory tree for readability.

## Installation

### Prerequisites

- Python 3.14 (development environment)
- Git
- Docker with Docker Compose
- Ollama
- Sufficient RAM and storage for local AI models

A GPU is optional but recommended for faster local language model inference.

Install Ollama from:

https://ollama.com/download

### 1. Clone the repository

```bash
git clone https://github.com/prashavr/conversational-rag-booking-api.git
cd conversational-rag-booking-api
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Activate on macOS or Linux:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Start Qdrant and Redis

```bash
docker compose up -d
```

Verify running containers:

```bash
docker compose ps
```

| Service | Port |
|---|---|
| Qdrant HTTP | 6333 |
| Qdrant gRPC | 6334 |
| Redis | 6379 |

Docker volumes preserve Qdrant and Redis data between container restarts.

### 5. Download the local language model

```bash
ollama pull llama3.1:8b
```

Verify the model:

```bash
ollama list
```

If the Ollama service is not already running, start it in a separate terminal:

```bash
ollama serve
```

Ollama runs on port 11434 by default.

The embedding model is downloaded automatically when first required.

An internet connection is required for the initial dependency and model downloads.

### 6. Configure environment variables

Create a `.env` file in the project root using the configuration described below.

### 7. Start the application

```bash
python -m uvicorn app.main:app --reload --reload-dir app
```

The SQLite database and required tables are initialized automatically when the application starts.

### 8. Access the application

| Resource | URL |
|---|---|
| API | http://localhost:8000 |
| Swagger UI | http://localhost:8000/docs |
| ReDoc | http://localhost:8000/redoc |
| Health endpoint | http://localhost:8000/health |
| Qdrant dashboard | http://localhost:6333/dashboard |

## Configuration

The application uses environment variables managed through Pydantic Settings.

Example `.env` configuration:

```dotenv
APP_NAME="Conversational RAG & Interview Booking API"
DEBUG=False

QDRANT_URL=http://localhost:6333

REDIS_URL=redis://localhost:6379
REDIS_SESSION_TTL=86400
REDIS_MAX_HISTORY=20

DATABASE_URL=sqlite:///./interviews.db

OLLAMA_URL=http://localhost:11434
OLLAMA_MODEL=llama3.1:8b
OLLAMA_TIMEOUT=120.0

BOOKING_STATE_TTL=1800
```

| Variable | Description |
|---|---|
| APP_NAME | Application display name |
| DEBUG | FastAPI debug mode |
| QDRANT_URL | Vector database connection |
| REDIS_URL | Redis connection |
| REDIS_SESSION_TTL | Conversation expiration in seconds |
| REDIS_MAX_HISTORY | Maximum stored conversation messages |
| DATABASE_URL | SQLAlchemy database connection |
| OLLAMA_URL | Local language model API |
| OLLAMA_MODEL | Language model identifier |
| OLLAMA_TIMEOUT | Model request timeout in seconds |
| BOOKING_STATE_TTL | Booking state expiration in seconds |

No OpenAI API key is required for the current implementation.

The optional OpenAI dependency and configuration are retained from earlier development.

Environment files and local database files are excluded from version control.

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Application information |
| GET | `/health` | Application health response |
| POST | `/documents/upload` | Upload and ingest a document |
| POST | `/chat` | Conversational RAG or interview booking |
| POST | `/interviews` | Create an interview directly |
| GET | `/interviews` | List interview reservations |
| GET | `/interviews/availability` | Retrieve available time slots |
| GET | `/interviews/{interview_id}` | Retrieve an individual reservation |

Interactive API documentation is available through Swagger UI.

## Usage Examples

The following examples use fictional data and illustrative responses.

Actual session IDs, document IDs, retrieval scores, and generated answers will vary.

### 1. Upload a Document

Create a file named `example.txt` containing:

```text
Project Aurora is an inventory management system.

The backend uses FastAPI.
The frontend uses React.
The project manager is Alex Morgan.
The development team consists of seven engineers.
The project budget is $47,500.
```

Upload the document using Swagger UI or curl:

```bash
curl -X POST http://localhost:8000/documents/upload \
  -F "file=@example.txt"
```

On Windows PowerShell, use `curl.exe` and place the command on one line.

Example response:

```json
{
  "document_id": "a1b2c3d4-1234-4567-8901-123456789abc",
  "filename": "example.txt",
  "chunks_created": 1,
  "chunks_stored": 1,
  "status": "success",
  "file_type": "txt",
  "character_count": 191,
  "chunking_strategy": "token"
}
```

### 2. Ask a Document Question

Endpoint:

```text
POST /chat
```

Request:

```json
{
  "question": "Who manages Project Aurora?"
}
```

Example response:

```json
{
  "session_id": "63e3478e-b6f3-4ab6-8847-ef70d95ee49d",
  "question": "Who manages Project Aurora?",
  "rewritten_question": "Who manages Project Aurora?",
  "answer": "Alex Morgan manages Project Aurora. [Source 1]",
  "sources": [
    {
      "source_number": 1,
      "document_id": "a1b2c3d4-1234-4567-8901-123456789abc",
      "filename": "example.txt",
      "chunk_index": 0,
      "score": 0.85,
      "text": "Project Aurora is an inventory management system. The backend uses FastAPI. The frontend uses React. The project manager is Alex Morgan. The development team consists of seven engineers. The project budget is $47,500."
    }
  ],
  "mode": "rag",
  "booking_success": null,
  "booking": null
}
```

### 3. Ask a Follow-Up Question

Reuse the session ID returned by the previous request.

```json
{
  "question": "How many engineers are on his team?",
  "session_id": "63e3478e-b6f3-4ab6-8847-ef70d95ee49d"
}
```

The application retrieves conversation history and rewrites the question to improve document retrieval.

Example rewritten question:

```text
How many engineers are on Project Aurora's team?
```

Example answer:

```text
The development team consists of seven engineers. [Source 1]
```

### 4. Start a Conversational Interview Booking

Request:

```json
{
  "question": "I want to book an interview"
}
```

Example response:

```json
{
  "session_id": "63e3478e-b6f3-4ab6-8847-ef70d95ee49d",
  "question": "I want to book an interview",
  "rewritten_question": "I want to book an interview",
  "answer": "What is your full name?",
  "sources": [],
  "mode": "booking",
  "booking_success": null,
  "booking": null
}
```

Continue sending messages through `/chat` using the returned session ID.

Example conversation:

```text
User: I want to book an interview
Assistant: What is your full name?

User: Alex Smith
Assistant: What is your email address?

User: alex@example.com
Assistant: Please provide your preferred interview date.

User: 2030-01-07
Assistant: Please provide your preferred interview time.

User: 11 AM
Assistant: Please confirm your booking details.

User: confirm
Assistant: Your interview has been successfully booked!
```

Use a future weekday when testing.

The application creates the reservation only after confirmation.

After successful booking, the same session can return to normal document-based question answering.

### 5. Create an Interview Directly

Endpoint:

```text
POST /interviews
```

Request:

```json
{
  "candidate_name": "Alex Smith",
  "email": "alex@example.com",
  "interview_date": "2030-01-07",
  "interview_time": "11:00:00"
}
```

Successful requests return HTTP 201.

If the selected slot is already reserved, the endpoint returns HTTP 409.

### 6. Check Interview Availability

```text
GET /interviews/availability?interview_date=2030-01-07
```

Example response for a date with no existing reservations:

```json
{
  "interview_date": "2030-01-07",
  "timezone": "Asia/Kathmandu",
  "slot_duration_minutes": 30,
  "available_slots": [
    "09:00:00",
    "09:30:00",
    "10:00:00",
    "10:30:00",
    "11:00:00",
    "11:30:00",
    "12:00:00",
    "12:30:00",
    "13:00:00",
    "13:30:00",
    "14:00:00",
    "14:30:00",
    "15:00:00",
    "15:30:00",
    "16:00:00",
    "16:30:00"
  ]
}
```

### 7. Retrieve Interviews

List reservations:

```text
GET /interviews?skip=0&limit=100
```

Retrieve an individual reservation:

```text
GET /interviews/1
```

## Interview Booking Rules

| Rule | Configuration |
|---|---|
| Timezone | Asia/Kathmandu |
| Working days | Monday to Friday |
| Working hours | 9:00 AM to 5:00 PM |
| Slot duration | 30 minutes |
| Last available start time | 4:30 PM |
| Maximum daily slots | 16 |
| Booking state expiration | 30 minutes |
| Conversation expiration | 24 hours |
| Confirmation | Required for conversational bookings |
| Duplicate reservations | Rejected by database constraint |

Past dates, weekends, invalid email addresses, and invalid interview times are rejected.

Availability is checked against existing database reservations.

## Error Handling

| HTTP Status | Meaning |
|---|---|
| 200 | Successful request or conversational response |
| 201 | Interview successfully created |
| 400 | Invalid or unreadable document |
| 404 | Interview not found |
| 409 | Interview slot already reserved |
| 413 | Document exceeds size limit |
| 422 | Request validation failed |
| 500 | Internal application failure |
| 503 | Chat dependency temporarily unavailable |
| 504 | Chat dependency timeout |

Conversational booking conflicts return HTTP 200 with `booking_success: false` and guidance for selecting another slot.

Direct booking conflicts return HTTP 409.

## Testing

The project includes automated tests covering document processing, retrieval, conversational memory, interview booking, API validation, and concurrent database transactions.

### Run the complete test suite

```bash
python -m pytest tests/ -v
```

Concise output:

```bash
python -m pytest tests/ -q --tb=short
```

### Latest Verified Test Result

```text
336 passed in 11.19s
```

Recorded during development on December 17, 2026.

Execution time varies depending on hardware and environment.

### Test Coverage Areas

- Fixed and recursive text chunking.
- Token-aware chunking.
- Embedding validation.
- Vector database operations.
- Document ingestion.
- Document upload validation.
- LLM communication and error handling.
- Prompt construction.
- RAG retrieval and relevance filtering.
- Redis conversation memory.
- Contextual query rewriting.
- Conversation orchestration.
- Chat API responses.
- Interview schema validation.
- Database booking transactions.
- Interview REST endpoints.
- Booking intent detection.
- Booking state management.
- Conversational booking workflow.
- Booking execution and conflict recovery.
- Concurrent reservation attempts.

The suite uses mocked dependencies and isolated test databases where appropriate.

### Concurrency Testing

The database booking service is tested with multiple threads attempting to reserve interview slots simultaneously.

| Scenario | Expected Successful Bookings | Expected Conflicts |
|---|---:|---:|
| 2 candidates, same slot | 1 | 1 |
| 5 candidates, same slot | 1 | 4 |
| 10 candidates, same slot | 1 | 9 |
| 5 candidates, different slots | 5 | 0 |

The database-level unique constraint prevents multiple reservations for the same interview date and time.

These tests do not constitute a production load benchmark.

## Engineering Decisions

### Local AI Models

Sentence Transformers and Ollama were selected to avoid dependence on paid AI APIs during local development.

Trade-off: local inference requires sufficient hardware resources and may have higher latency on CPU-only systems.

### Token-Aware Chunking

Token-aware chunking accounts for the embedding model's input limit and reduces silent truncation.

Document chunks use a target size of 240 tokens with 40 tokens of overlap.

### Relevance Filtering

The retrieval pipeline applies absolute and relative similarity thresholds to reduce irrelevant document context.

The thresholds are heuristic and may require tuning for different document collections.

### Redis Session Management

Redis stores bounded conversation history and temporary booking state.

Conversation history and booking state use separate key namespaces and expiration policies.

### Deterministic Booking Workflow

Interview booking uses a rule-based state machine rather than relying on an LLM to perform database operations.

This provides predictable validation, explicit confirmation, and greater control over database writes.

### Database-Level Uniqueness

A unique constraint on interview date and interview time protects against duplicate reservations, including concurrent booking attempts.

### Asynchronous Processing

The application uses asynchronous HTTP and Redis operations.

Blocking model inference, document processing, and conversational database execution are delegated to worker threads where appropriate.

### Separation of Concerns

Routers, schemas, services, configuration, and database models are separated to improve maintainability and testability.

## Known Limitations

This application is a local development and portfolio project, not a production-ready service.

- Authentication and authorization are not implemented.
- Uploaded documents are not isolated by user.
- Interview endpoints expose candidate information without authentication.
- Session UUIDs are identifiers, not authentication credentials.
- Rate limiting is not implemented.
- SQLite has limitations under heavy concurrent write workloads.
- Database migrations are not implemented.
- Redis state cleanup and SQLite transactions are not atomic across both systems.
- Simultaneous confirmations within the same conversation are not fully protected by idempotency mechanisms.
- Booking intent detection is rule-based and does not understand every natural-language variation.
- Interview dates must be provided in ISO date format.
- Existing reservations cannot currently be cancelled or rescheduled through the API.
- Scanned PDFs requiring OCR are not supported.
- Prompt instructions and relevance filtering do not guarantee elimination of hallucinations or prompt injection.
- The health endpoint does not perform comprehensive dependency health checks.
- Dependencies and container images are not fully version-pinned.

Run the application locally using fictional candidate information.

Do not expose the API or its supporting services to untrusted networks without implementing appropriate security controls.

## Future Improvements

- JWT-based authentication and role-based authorization.
- User-specific document collections.
- PostgreSQL database support.
- Alembic database migrations.
- Booking idempotency and improved session concurrency controls.
- Interview cancellation and rescheduling.
- Email confirmation and calendar integration.
- Hybrid retrieval and reranking.
- OCR support for scanned documents.
- Streaming LLM responses.
- Rate limiting and request throttling.
- Dependency-aware health checks.
- Structured logging and observability.
- CI/CD pipelines.
- Dependency version locking.
- Frontend conversational interface.

## Development Status

Core implementation completed within the planned project scope.

The application includes local document-based question answering, persistent conversation memory, conversational interview scheduling, REST endpoints, and automated regression and concurrency tests.

Production deployment requires additional security, reliability, and operational improvements.
