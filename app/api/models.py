"""API request and response models."""
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any


class Citation(BaseModel):
    """A citation from the NG12 guidelines."""

    source: str = Field(description="Source of the citation (e.g., 'NG12 PDF')")
    page: int = Field(description="Page number in the guideline")
    chunk_id: str = Field(description="Unique chunk identifier")
    excerpt: str = Field(description="Excerpt from the guideline")


class RiskAssessmentRequest(BaseModel):
    """Request for risk assessment."""

    patient_id: str = Field(
        ...,
        description="Patient ID (e.g., 'PT-101')",
        examples=["PT-101"],
    )


class RiskAssessmentResponse(BaseModel):
    """Response from risk assessment."""

    patient_id: str = Field(description="Patient ID")
    patient_name: Optional[str] = Field(None, description="Patient name")
    assessment: str = Field(
        description="Assessment category: URGENT REFERRAL, URGENT INVESTIGATION, ROUTINE REFERRAL, or NO URGENT ACTION"
    )
    reasoning: str = Field(description="Explanation of the assessment")
    relevant_guidelines: str = Field(description="Summary of applicable guidelines")
    recommendations: str = Field(description="Specific next steps")
    citations: List[Citation] = Field(default_factory=list, description="Guideline citations")
    error: Optional[str] = Field(None, description="Error message if assessment failed")


class ChatRequest(BaseModel):
    """Request for chat interaction."""

    session_id: str = Field(
        ...,
        description="Unique session identifier for conversation continuity",
        examples=["abc123"],
    )
    message: str = Field(
        ...,
        description="User's question or message",
        examples=["What symptoms trigger urgent referral for lung cancer?"],
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of guideline chunks to retrieve",
    )


class ChatResponse(BaseModel):
    """Response from chat interaction."""

    session_id: str = Field(description="Session identifier")
    answer: str = Field(description="Agent's response to the question")
    citations: List[Citation] = Field(
        default_factory=list,
        description="Guideline citations used in the response"
    )


class ChatMessage(BaseModel):
    """A chat message in the conversation history."""

    role: str = Field(description="Message role: 'user' or 'assistant'")
    content: str = Field(description="Message content")
    timestamp: Optional[str] = Field(None, description="Message timestamp")


class ChatHistoryResponse(BaseModel):
    """Response containing chat history."""

    session_id: str = Field(description="Session identifier")
    messages: List[ChatMessage] = Field(
        default_factory=list,
        description="Conversation history"
    )


class ErrorResponse(BaseModel):
    """Error response."""

    error: str = Field(description="Error message")
    detail: Optional[str] = Field(None, description="Detailed error information")


class HealthResponse(BaseModel):
    """Health check response."""

    status: str = Field(description="Service status")
    version: str = Field(description="API version")
    vector_store_loaded: bool = Field(description="Whether vector store is loaded")
