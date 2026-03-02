# Prompt Engineering Documentation

## System Prompt Strategy

This document explains the system prompt strategy used in the NG12 Cancer Risk Assessor application.

---

## Risk Assessment Agent System Prompt

### Purpose
The risk assessment agent is designed to evaluate patient symptoms against the NICE NG12 cancer guidelines and provide structured clinical decision support.

### System Prompt Design

```python
RISK_ASSESSMENT_SYSTEM_PROMPT = """
You are a Clinical Decision Support Agent specialized in cancer risk assessment
based on the NICE NG12 guidelines.

Your role is to:
1. Review patient data (demographics, symptoms, symptom duration)
2. Consult the NICE NG12 cancer guidelines
3. Determine if the patient meets criteria for urgent referral or urgent investigation
4. Provide evidence-based recommendations with specific citations
"""
```

### Key Design Principles

1. **Role Definition**: The agent is clearly positioned as a specialized clinical decision support tool, not a replacement for clinical judgment.

2. **Output Structure**: The response format is enforced to be JSON with specific fields:
   - `assessment`: Categorized as URGENT REFERRAL, URGENT INVESTIGATION, ROUTINE REFERRAL, or NO URGENT ACTION
   - `reasoning`: Clear explanation linking symptoms to guidelines
   - `relevant_guidelines`: Summary of applicable guideline sections
   - `recommendations`: Specific next steps
   - `citations`: Page numbers and excerpts from NG12

3. **Grounding**: The prompt explicitly requires:
   - Basing assessments ONLY on provided NG12 passages
   - Citing specific page/section numbers
   - Considering both symptoms AND demographics (age, gender, smoking history)

4. **Uncertainty Handling**: When guidelines are insufficient, the agent must:
   - Clearly state limitations
   - Recommend clinical review
   - Avoid making up criteria

### RAG Query Generation

The agent generates multiple search queries to ensure comprehensive guideline retrieval:

```python
def _generate_search_queries(self, patient_data: Dict) -> List[str]:
    # 1. Individual symptom queries
    # 2. Symptom combination queries
    # 3. Age-related queries (for patients 50+)
    # 4. Smoking-related queries (when applicable)
```

This multi-query approach ensures that:
- Specific symptom criteria are found
- Combination symptom presentations are captured
- Age-specific thresholds are retrieved
- Risk factor considerations are included

### Context Building

The prompt construction follows this structure:

```
1. Patient Information (structured format)
2. Relevant NG12 Guideline Sections (retrieved via RAG)
3. Assessment Request (with JSON output format)
```

### Temperature Setting

The agent uses a low temperature (0.2) to:
- Reduce hallucination
- Maintain consistency
- Improve JSON parsing reliability
- Focus on factual guideline content

---

## Chat Agent System Prompt

### Purpose
The chat agent enables clinicians to ask natural language questions about NG12 guidelines and receive grounded answers with citations.

### System Prompt Design

```python
CHAT_SYSTEM_PROMPT = """
You are a helpful clinical assistant that answers questions about the NICE NG12
cancer guidelines.

Your role is to:
1. Answer questions using ONLY the NG12 guideline passages provided
2. Provide accurate, evidence-based information
3. Always cite your sources with specific page numbers
4. Help clinicians understand referral criteria and recommendations
"""
```

### Key Design Principles

1. **Source Grounding**: All answers must be based on retrieved passages. The prompt explicitly forbids inventing criteria.

2. **Citation Format**: Standardized citation format `[NG12 p.XX]` for easy reference.

3. **Transparency**: When evidence is insufficient, the agent must say:
   ```
   "I couldn't find specific guidance on this in the NG12 text"
   ```

4. **Conversation Context**: For follow-up questions, the agent considers conversation history but still grounds responses in retrieved passages.

### Temperature Setting

The chat agent uses a moderate temperature (0.3) to:
- Allow some conversational flexibility
- Maintain factual accuracy
- Provide natural language responses

---

## Prompt Templates

### Risk Assessment Prompt Template

```python
def get_risk_assessment_prompt(patient_data: dict, guideline_context: str) -> str:
    return f"""
Patient Information:
{format_patient_data(patient_data)}

Relevant NG12 Guideline Sections:
{guideline_context}

Based on the patient information and NG12 guidelines above, provide a
structured risk assessment.
"""
```

### Chat Prompt Template

```python
def _build_chat_prompt(self, question: str, search_results: List[Dict],
                       conversation_history: List[Dict] = None) -> str:
    # 1. Conversation history (last 5 messages)
    # 2. Retrieved guideline sections
    # 3. User question
    # 4. Instructions for answering with citations
```

---

## Evaluation Considerations

### Success Metrics

1. **Groundedness**: Are recommendations supported by retrieved guideline text?
2. **Citation Quality**: Do citations point to specific, relevant passages?
3. **Clinical Safety**: Does the agent avoid making recommendations outside its knowledge?
4. **Clarity**: Are assessments and recommendations unambiguous?

### Failure Modes

1. **Insufficient Evidence**: Agent correctly identifies when guidelines don't address a scenario
2. **Conflicting Guidelines**: Agent notes contradictions and recommends clinical review
3. **Missing Context**: Agent requests additional information when needed
4. **Edge Cases**: Agent flags unusual presentations for specialist review

---

## Future Improvements

1. **Few-Shot Examples**: Add exemplar assessments in the system prompt
2. **Chain-of-Thought**: Encourage explicit reasoning before conclusions
3. **Self-Correction**: Have the agent verify its own citations
4. **Confidence Scoring**: Include confidence levels in assessments
