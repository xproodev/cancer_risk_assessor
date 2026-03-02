"""Risk assessment agent implementation."""
import json
from typing import Dict, List, Optional

try:
    import vertexai
    from vertexai.generative_models import (
        GenerativeModel,
        Tool,
        FunctionDeclaration,
        GenerationConfig,
    )
    vertexai_available = True
except ImportError:
    vertexai_available = False

from app.config import settings
from app.tools import get_patient_data
from app.vector_store import ChromaVectorStore, format_citations
from app.prompts import (
    RISK_ASSESSMENT_SYSTEM_PROMPT,
    CHAT_SYSTEM_PROMPT,
    get_risk_assessment_prompt,
    format_patient_data,
    format_guideline_context,
)


class RiskAssessmentAgent:
    """Agent for assessing cancer risk based on NG12 guidelines."""

    def __init__(self):
        """Initialize the risk assessment agent."""
        if not vertexai_available:
            raise ImportError(
                "Vertex AI is not available. Please install google-cloud-aiplatform."
            )

        # Initialize Vertex AI
        vertexai.init(
            project=settings.google_cloud_project,
            location=settings.google_cloud_location,
        )

        # Initialize vector store
        self.vector_store = ChromaVectorStore()

        # Define the tool for patient data retrieval
        get_patient_tool = FunctionDeclaration(
            name="get_patient_data",
            description="Retrieve patient data from the database by patient ID. Returns patient demographics, symptoms, and clinical information.",
            parameters={
                "type": "object",
                "properties": {
                    "patient_id": {
                        "type": "string",
                        "description": "The unique patient identifier (e.g., 'PT-101')",
                    }
                },
                "required": ["patient_id"],
            },
        )

        self.tool = Tool(function_declarations=[get_patient_tool])

        # Initialize the model
        self._supports_system_instruction = True
        try:
            self.model = GenerativeModel(
                model_name=settings.llm_model,
                tools=[self.tool],
                system_instruction=[RISK_ASSESSMENT_SYSTEM_PROMPT],
            )
        except TypeError as e:
            # Older vertexai SDK versions don't accept `system_instruction`
            if "system_instruction" not in str(e):
                raise
            self._supports_system_instruction = False
            self.model = GenerativeModel(
                model_name=settings.llm_model,
                tools=[self.tool],
            )

    def _generate_search_queries(self, patient_data: Dict) -> List[str]:
        """Generate search queries based on patient symptoms."""
        queries = []

        # Query for each symptom
        symptoms = patient_data.get("symptoms", [])
        for symptom in symptoms:
            queries.append(f"{symptom} referral criteria cancer")

        # Query for symptom combinations
        if len(symptoms) > 1:
            queries.append(f"{' and '.join(symptoms)} cancer referral")

        # Age-related queries
        age = patient_data.get("age", 0)
        if age >= 50:
            queries.append(f"cancer referral age {age} symptoms")

        # Smoking-related queries if applicable
        smoking = patient_data.get("smoking_history", "")
        if "Smoker" in smoking:
            queries.append("smoker cancer referral symptoms lung")

        return list(set(queries))  # Remove duplicates

    def _search_guidelines(self, patient_data: Dict) -> List[Dict]:
        """Search NG12 guidelines for relevant sections."""
        queries = self._generate_search_queries(patient_data)

        all_results = []
        seen_chunks = set()

        # Search with each query and aggregate results
        for query in queries:
            results = self.vector_store.search(query, n_results=3)
            for result in results:
                chunk_id = result.get("metadata", {}).get("chunk_id")
                if chunk_id and chunk_id not in seen_chunks:
                    all_results.append(result)
                    seen_chunks.add(chunk_id)

        # Sort by relevance (distance) and return top results
        all_results.sort(key=lambda x: x.get("distance", float("inf")))
        return all_results[:10]

    def assess_patient(self, patient_id: str) -> Dict:
        """
        Assess a patient's cancer risk based on NG12 guidelines.

        Args:
            patient_id: The patient's unique identifier

        Returns:
            Risk assessment results with citations
        """
        # Step 1: Retrieve patient data
        try:
            patient_data = get_patient_data(patient_id)
        except ValueError as e:
            return {
                "error": str(e),
                "patient_id": patient_id,
            }

        # Step 2: Search for relevant guidelines
        guideline_results = self._search_guidelines(patient_data)

        # Step 3: Generate assessment
        prompt = get_risk_assessment_prompt(
            patient_data,
            format_guideline_context(guideline_results),
        )

        request_prompt = prompt
        if not self._supports_system_instruction:
            request_prompt = (
                f"{RISK_ASSESSMENT_SYSTEM_PROMPT}\n\n"
                f"{prompt}"
            )

        try:
            response = self.model.generate_content(
                request_prompt,
                generation_config=GenerationConfig(
                    temperature=0.2,
                    max_output_tokens=2048,
                    response_mime_type="application/json",
                ),
            )

            # Parse the response
            assessment_text = response.text.strip()

            # Remove markdown code blocks if present
            if assessment_text.startswith("```"):
                assessment_text = assessment_text.split("```")[1]
                if assessment_text.startswith("json"):
                    assessment_text = assessment_text[4:]

            assessment = json.loads(assessment_text)

            # Add patient info and formatted citations
            assessment["patient_id"] = patient_id
            assessment["patient_name"] = patient_data.get("name")
            assessment["citations"] = format_citations(guideline_results)

            return assessment

        except Exception as e:
            # Fallback: return guideline-based assessment without LLM
            return self._fallback_assessment(patient_data, guideline_results)

    def _fallback_assessment(self, patient_data: Dict, guideline_results: List[Dict]) -> Dict:
        """Generate a basic assessment without LLM."""
        return {
            "patient_id": patient_data.get("patient_id"),
            "patient_name": patient_data.get("name"),
            "assessment": "REVIEW REQUIRED",
            "reasoning": f"Automatic assessment unavailable. Patient has {len(patient_data.get('symptoms', []))} symptom(s) for {patient_data.get('symptom_duration_days')} days. Please review guidelines manually.",
            "relevant_guidelines": "See citations below",
            "recommendations": "Clinical review recommended",
            "citations": format_citations(guideline_results),
        }


class ChatAgent:
    """Agent for conversational querying of NG12 guidelines."""

    def __init__(self):
        """Initialize the chat agent."""
        if not vertexai_available:
            raise ImportError(
                "Vertex AI is not available. Please install google-cloud-aiplatform."
            )

        # Initialize Vertex AI
        vertexai.init(
            project=settings.google_cloud_project,
            location=settings.google_cloud_location,
        )

        # Initialize vector store
        self.vector_store = ChromaVectorStore()

        # Initialize the model
        self._supports_system_instruction = True
        try:
            self.model = GenerativeModel(
                model_name=settings.llm_model,
                system_instruction=[CHAT_SYSTEM_PROMPT],
            )
        except TypeError as e:
            if "system_instruction" not in str(e):
                raise
            self._supports_system_instruction = False
            self.model = GenerativeModel(
                model_name=settings.llm_model,
            )

    def chat(
        self,
        message: str,
        session_id: str,
        conversation_history: List[Dict] = None,
        top_k: int = 5,
    ) -> Dict:
        """
        Process a chat message with RAG.

        Args:
            message: User's question
            session_id: Conversation session identifier
            conversation_history: Previous messages in this session
            top_k: Number of guideline chunks to retrieve

        Returns:
            Response with answer and citations
        """
        # Step 1: Search guidelines for relevant content
        search_results = self.vector_store.search(message, n_results=top_k)

        # Step 2: Build prompt with retrieved context
        context_prompt = self._build_chat_prompt(message, search_results, conversation_history)
        if not self._supports_system_instruction:
            context_prompt = f"{CHAT_SYSTEM_PROMPT}\n\n{context_prompt}"

        try:
            # Step 3: Generate response
            response = self.model.generate_content(
                context_prompt,
                generation_config=GenerationConfig(
                    temperature=0.3,
                    max_output_tokens=1500,
                ),
            )

            answer = response.text.strip()

            # Step 4: Format response with citations
            return {
                "session_id": session_id,
                "answer": answer,
                "citations": format_citations(search_results),
            }

        except Exception as e:
            return {
                "session_id": session_id,
                "answer": f"I encountered an error processing your request: {str(e)}",
                "citations": [],
            }

    def _build_chat_prompt(
        self,
        question: str,
        search_results: List[Dict],
        conversation_history: List[Dict] = None,
    ) -> str:
        """Build the chat prompt with context and history."""
        prompt_parts = []

        # Add conversation history if provided
        if conversation_history:
            prompt_parts.append("Previous conversation:\n")
            for msg in conversation_history[-5:]:  # Last 5 messages for context
                role = msg.get("role", "user")
                content = msg.get("content", "")
                prompt_parts.append(f"{role}: {content}\n")
            prompt_parts.append("\n")

        # Add retrieved context
        prompt_parts.append("Relevant NG12 Guideline Sections:\n")
        if search_results:
            for i, result in enumerate(search_results, 1):
                metadata = result.get("metadata", {})
                prompt_parts.append(
                    f"[{i}] Page {metadata.get('page', 'Unknown')}: "
                    f"{result.get('content', '')[:300]}...\n"
                )
        else:
            prompt_parts.append("No specific guideline sections found for this query.\n")

        prompt_parts.append(f"\nUser Question: {question}\n")
        prompt_parts.append(
            "\nPlease answer based on the guideline sections above. "
            "Cite specific pages when making recommendations. "
            "If the guidelines don't contain relevant information, state that clearly."
        )

        return "".join(prompt_parts)
