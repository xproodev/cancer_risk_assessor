"""Main FastAPI application."""
import os
from datetime import datetime
from typing import Dict, List

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware

from app.api.models import (
    RiskAssessmentRequest,
    RiskAssessmentResponse,
    ChatRequest,
    ChatResponse,
    ChatHistoryResponse,
    ChatMessage,
    HealthResponse,
    ErrorResponse,
)
from app.agents import RiskAssessmentAgent, ChatAgent
from app.config import settings
from app.tools import patient_retriever
from app.vector_store import ChromaVectorStore

# Create FastAPI app
app = FastAPI(
    title="NG12 Cancer Risk Assessor",
    description="Clinical Decision Support Agent using NICE NG12 Cancer Guidelines",
    version="1.0.0",
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory conversation storage
conversations: Dict[str, List[Dict]] = {}

# Initialize agents (lazy loading)
_risk_agent = None
_chat_agent = None
_vector_store = None


def get_risk_agent():
    """Get or create the risk assessment agent."""
    global _risk_agent
    if _risk_agent is None:
        try:
            _risk_agent = RiskAssessmentAgent()
        except Exception as e:
            print(f"Warning: Could not initialize risk agent: {e}")
            _risk_agent = False  # Marker for failed initialization
    if _risk_agent is False:
        raise HTTPException(
            status_code=503,
            detail="Risk assessment agent not available. Please ensure Vertex AI is configured and vector store is initialized."
        )
    return _risk_agent


def get_chat_agent():
    """Get or create the chat agent."""
    global _chat_agent
    if _chat_agent is None:
        try:
            _chat_agent = ChatAgent()
        except Exception as e:
            print(f"Warning: Could not initialize chat agent: {e}")
            _chat_agent = False  # Marker for failed initialization
    if _chat_agent is False:
        raise HTTPException(
            status_code=503,
            detail="Chat agent not available. Please ensure Vertex AI is configured and vector store is initialized."
        )
    return _chat_agent


def get_vector_store():
    """Get or create the vector store."""
    global _vector_store
    if _vector_store is None:
        try:
            _vector_store = ChromaVectorStore()
        except Exception as e:
            print(f"Warning: Could not initialize vector store: {e}")
            _vector_store = False
    if _vector_store is False:
        raise HTTPException(
            status_code=503,
            detail="Vector store not available. Please run the ingestion script first."
        )
    return _vector_store


# Templates and static files
templates = Jinja2Templates(directory="templates")


@app.get("/", response_class=HTMLResponse)
async def root(request: Request):
    """Render the main page."""
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    vs = None
    vs_loaded = False
    try:
        vs = get_vector_store()
        stats = vs.get_collection_stats()
        vs_loaded = stats["count"] > 0
    except Exception:
        pass

    return HealthResponse(
        status="healthy",
        version="1.0.0",
        vector_store_loaded=vs_loaded,
    )


@app.post("/assess", response_model=RiskAssessmentResponse)
async def assess_risk(request: RiskAssessmentRequest):
    """
    Assess cancer risk for a patient based on NG12 guidelines.

    This endpoint:
    1. Retrieves patient data by ID
    2. Searches relevant NG12 guideline sections
    3. Returns a risk assessment with citations
    """
    try:
        agent = get_risk_agent()
        result = agent.assess_patient(request.patient_id)

        if "error" in result:
            raise HTTPException(status_code=404, detail=result["error"])

        return RiskAssessmentResponse(**result)

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error processing risk assessment: {str(e)}",
        )


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Chat with the NG12 guidelines assistant.

    This endpoint processes natural language questions about the NG12 guidelines
    and returns answers with citations from the guideline document.
    """
    try:
        agent = get_chat_agent()

        # Get conversation history
        history = conversations.get(request.session_id, [])

        # Process the message
        response = agent.chat(
            message=request.message,
            session_id=request.session_id,
            conversation_history=history,
            top_k=request.top_k,
        )

        # Update conversation history
        if request.session_id not in conversations:
            conversations[request.session_id] = []

        conversations[request.session_id].append({
            "role": "user",
            "content": request.message,
            "timestamp": datetime.now().isoformat(),
        })

        conversations[request.session_id].append({
            "role": "assistant",
            "content": response["answer"],
            "timestamp": datetime.now().isoformat(),
            "citations": response.get("citations", []),
        })

        return ChatResponse(**response)

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error processing chat request: {str(e)}",
        )


@app.get("/chat/{session_id}/history", response_model=ChatHistoryResponse)
async def get_chat_history(session_id: str):
    """
    Get the conversation history for a session.

    Returns all messages exchanged in the specified session.
    """
    history = conversations.get(session_id, [])

    messages = [
        ChatMessage(
            role=msg["role"],
            content=msg["content"],
            timestamp=msg.get("timestamp"),
        )
        for msg in history
    ]

    return ChatHistoryResponse(session_id=session_id, messages=messages)


@app.delete("/chat/{session_id}")
async def delete_chat_session(session_id: str):
    """
    Delete a chat session and clear its history.

    This removes the session from memory and frees resources.
    """
    if session_id in conversations:
        del conversations[session_id]
        return {"message": f"Session {session_id} deleted"}
    else:
        raise HTTPException(
            status_code=404,
            detail=f"Session {session_id} not found",
        )


@app.get("/patients")
async def list_patients():
    """
    List all available patients.

    Returns a list of patient IDs and basic information.
    """
    try:
        patients = patient_retriever.get_all_patients()
        # Return only basic info for listing
        return [
            {
                "patient_id": p["patient_id"],
                "name": p["name"],
                "age": p["age"],
                "symptoms": p["symptoms"],
            }
            for p in patients
        ]
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error retrieving patients: {str(e)}",
        )


@app.get("/patients/{patient_id}")
async def get_patient(patient_id: str):
    """
    Get detailed information for a specific patient.

    Returns full patient data including demographics and symptoms.
    """
    try:
        patient = patient_retriever.get_patient(patient_id)
        if not patient:
            raise HTTPException(
                status_code=404,
                detail=f"Patient {patient_id} not found",
            )
        return patient
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error retrieving patient: {str(e)}",
        )


# Exception handlers
@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    """Custom HTTP exception handler."""
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": exc.detail},
    )


@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    """General exception handler."""
    return JSONResponse(
        status_code=500,
        content={"error": f"Internal server error: {str(exc)}"},
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.debug,
    )
