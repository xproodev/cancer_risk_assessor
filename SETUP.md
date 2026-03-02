# NG12 Cancer Risk Assessor - Setup Guide

A Clinical Decision Support Agent using Google Vertex AI (Gemini 1.5) and the NICE NG12 Cancer Guidelines. Built with FastAPI, ChromaDB, and RAG (Retrieval-Augmented Generation).

## Features

### Part 1: Risk Assessment
- Accept a Patient ID and retrieve their records
- Consult the NICE NG12 Cancer Guidelines via RAG
- Output structured risk assessments with citations
- Categories: URGENT REFERRAL, URGENT INVESTIGATION, ROUTINE REFERRAL, NO URGENT ACTION

### Part 2: Conversational AI
- Natural language querying of NG12 guidelines
- Multi-turn conversation support with session management
- Grounded responses with specific page citations
- Reuses the same RAG pipeline from risk assessment

---

## Architecture

```
User Input (Patient ID / Question)
           ↓
    FastAPI Application
           ↓
    ┌──────┴──────┐
    ↓             ↓
Patient Tool    Vector Store
(Retrieve)    (ChromaDB)
    ↓             ↓
    └──────┬──────┘
           ↓
    Gemini 1.5 LLM
           ↓
    Response + Citations
```

---

## Prerequisites

1. **Google Cloud Project** with Vertex AI API enabled
2. **Python 3.11+**
3. **Service Account Key** with Vertex AI permissions
4. **NG12 Guideline PDF** (download link below)

---

## Setup Instructions

### 1. Download the NG12 PDF

Download the full guideline from NICE:
```
https://www.nice.org.uk/guidance/ng12/resources/suspected-cancer-recognition-and-referral-pdf-
```

Save the PDF as: `data/pdfs/ng12_guideline.pdf`

### 2. Clone and Install

```bash
# Navigate to project directory
cd cancer_risk_assessor

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Configure Environment

```bash
# Copy the example environment file
cp .env.example .env

# Edit .env with your configuration
```

Required environment variables:
```bash
GOOGLE_CLOUD_PROJECT=your-project-id
GOOGLE_CLOUD_LOCATION=us-central1
GOOGLE_APPLICATION_CREDENTIALS=path/to/service-account-key.json
```

### 4. Ingest the PDF

Run the ingestion script to parse the PDF and build the vector index:

```bash
python scripts/ingest_pdf.py
```

This will:
- Parse the NG12 PDF
- Create text chunks with metadata (page numbers)
- Generate embeddings using Vertex AI
- Store chunks in ChromaDB (local vector database)

**Note**: First-time ingestion may take several minutes depending on PDF size.

### 5. Run the Application

```bash
# Development mode (with auto-reload)
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

# Or use the main module
python -m app.main
```

The application will be available at: `http://localhost:8000`

---

## Docker Deployment

### Build and Run with Docker Compose

```bash
# Create credentials directory
mkdir -p credentials

# Copy your service account key
cp /path/to/service-account.json credentials/

# Build and start
docker-compose up --build
```

The application will be available at: `http://localhost:8000`

### Docker Commands

```bash
# Build only
docker-compose build

# Run in background
docker-compose up -d

# View logs
docker-compose logs -f

# Stop
docker-compose down
```

---

## API Endpoints

### Risk Assessment

#### POST `/assess`
Assess cancer risk for a patient.

**Request:**
```json
{
  "patient_id": "PT-101"
}
```

**Response:**
```json
{
  "patient_id": "PT-101",
  "patient_name": "John Doe",
  "assessment": "URGENT REFERRAL",
  "reasoning": "Patient presents with unexplained hemoptysis...",
  "relevant_guidelines": "NG12 recommends urgent referral...",
  "recommendations": "Refer via suspected cancer pathway within 2 weeks",
  "citations": [
    {
      "source": "NG12 PDF",
      "page": 45,
      "chunk_id": "ng12_p0045_c002",
      "excerpt": "Refer people using an urgent referral pathway..."
    }
  ]
}
```

### Chat

#### POST `/chat`
Ask a question about NG12 guidelines.

**Request:**
```json
{
  "session_id": "abc123",
  "message": "What symptoms trigger urgent referral for lung cancer?",
  "top_k": 5
}
```

**Response:**
```json
{
  "session_id": "abc123",
  "answer": "According to NG12, unexplained hemoptysis triggers urgent referral...",
  "citations": [
    {
      "source": "NG12 PDF",
      "page": 45,
      "chunk_id": "ng12_p0045_c002",
      "excerpt": "Refer people using an urgent referral pathway..."
    }
  ]
}
```

#### GET `/chat/{session_id}/history`
Get conversation history for a session.

#### DELETE `/chat/{session_id}`
Clear conversation history.

### Patient Data

#### GET `/patients`
List all available patients.

#### GET `/patients/{patient_id}`
Get detailed patient information.

#### GET `/health`
Health check endpoint.

---

## Project Structure

```
cancer_risk_assessor/
├── app/
│   ├── agents/
│   │   ├── __init__.py
│   │   └── risk_agent.py        # Risk assessment & chat agents
│   ├── api/
│   │   ├── __init__.py
│   │   └── models.py            # Pydantic request/response models
│   ├── main.py                  # FastAPI application
│   ├── config.py                # Application configuration
│   ├── prompts/
│   │   ├── __init__.py
│   │   └── risk_assessment.py   # System prompts
│   ├── tools/
│   │   ├── __init__.py
│   │   └── patient_data.py      # Patient data retrieval tool
│   └── vector_store/
│       ├── __init__.py
│       ├── chroma_store.py      # ChromaDB wrapper
│       └── pdf_ingestor.py      # PDF parsing
├── data/
│   ├── patients.json            # Simulated patient database
│   ├── pdfs/                    # Place NG12 PDF here
│   └── chroma/                  # Vector database (auto-created)
├── scripts/
│   └── ingest_pdf.py            # PDF ingestion script
├── templates/
│   └── index.html               # Web UI
├── PROMPTS.md                   # Prompt engineering documentation
├── CHAT_PROMPTS.md              # Chat prompts and grounding strategy
├── requirements.txt             # Python dependencies
├── Dockerfile                   # Docker configuration
├── docker-compose.yml           # Docker Compose configuration
└── readme.md                    # Challenge requirements
```

---

## Test Patients

The application includes 10 test patients:

| ID | Name | Age | Key Symptoms |
|----|------|-----|--------------|
| PT-101 | John Doe | 55 | Unexplained hemoptysis, fatigue |
| PT-102 | Jane Smith | 25 | Persistent cough, sore throat |
| PT-103 | Robert Brown | 45 | Persistent cough, shortness of breath |
| PT-104 | Sarah Connor | 35 | Dysphagia |
| PT-105 | Michael Chang | 65 | Iron-deficiency anaemia, fatigue |
| PT-106 | Emily Blunt | 18 | Fatigue |
| PT-107 | David Bowie | 48 | Persistent hoarseness |
| PT-108 | Alice Wonderland | 32 | Unexplained breast lump |
| PT-109 | Tom Cruise | 45 | Dyspepsia |
| PT-110 | Bruce Wayne | 60 | Visible haematuria |

---

## Example Questions for Chat

- "What symptoms trigger an urgent referral for lung cancer?"
- "Does persistent hoarseness require urgent referral, and at what age?"
- "What does NG12 say about dyspepsia and thresholds for investigation?"
- "Summarize the referral criteria for visible haematuria."
- "What about if the patient is under 40?"
- "Can you quote the part about duration thresholds?"

---

## Troubleshooting

### Vector Store Not Loaded
If the health check shows `vector_store_loaded: false`:
1. Ensure you've run `python scripts/ingest_pdf.py`
2. Check that the PDF is in `data/pdfs/ng12_guideline.pdf`
3. Verify your Google Cloud credentials are set correctly

### Vertex AI Errors
- Ensure the Vertex AI API is enabled in your Google Cloud project
- Verify your service account has the appropriate permissions
- Check that `GOOGLE_APPLICATION_CREDENTIALS` points to a valid key file

### PDF Ingestion Fails
- Manually download the PDF from the NICE website
- Ensure the PDF is not password protected
- Check that you have sufficient disk space in `data/chroma/`

---

## Documentation

- **readme.md**: Challenge requirements
- **PROMPTS.md**: Risk assessment prompt engineering strategy
- **CHAT_PROMPTS.md**: Chat prompts and grounding strategy
- **API Docs**: Available at `/docs` when the application is running

---

## License

This is a demonstration project for assessment purposes.
