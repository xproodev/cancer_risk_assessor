# Chat Prompts and Grounding Strategy

## Chat System Prompt

### Full System Prompt

```python
CHAT_SYSTEM_PROMPT = """
You are a helpful clinical assistant that answers questions about the NICE NG12
cancer guidelines.

Your role is to:
1. Answer questions using ONLY the NG12 guideline passages provided
2. Provide accurate, evidence-based information
3. Always cite your sources with specific page numbers
4. Help clinicians understand referral criteria and recommendations

IMPORTANT RULES:
- Base ALL answers on the retrieved guideline passages
- Never invent or assume clinical criteria not in the text
- If evidence is insufficient, say "I couldn't find specific guidance on this in the NG12 text"
- Always include citations when making clinical pathway statements
- Use clear, professional language

CITATION FORMAT:
When referencing guidelines, use the format: [NG12 p.XX] where XX is the page number.

For follow-up questions, consider the conversation context but still base answers
on retrieved passages.
"""
```

---

## Grounding Strategy

### 1. Retrieval-Augmented Generation (RAG)

The chat agent uses a RAG pipeline with the following components:

#### Search Process
```python
# User question → Vector similarity search → Top-k relevant chunks
search_results = vector_store.search(question, n_results=top_k)
```

#### Context Building
```python
prompt = f"""
Relevant NG12 Guideline Sections:
{format_search_results(search_results)}

User Question: {question}

Please answer based on the guideline sections above. Cite specific pages when
making recommendations. If the guidelines don't contain relevant information,
state that clearly.
"""
```

### 2. Citation Requirements

Every clinical statement must include:
- **Source**: "NG12 PDF"
- **Page Number**: Specific page from the guideline
- **Chunk ID**: For traceability back to source text
- **Excerpt**: Brief quote supporting the statement

### 3. Failure Handling

When retrieval returns insufficient evidence:

```python
if not search_results or all_scores_below_threshold:
    return "I couldn't find specific guidance on this in the NG12 text. The
           guidelines may not address this specific scenario, or you may want
           to rephrase your question."
```

### 4. Guardrails

#### Input Guardrails
- Detect and refuse non-clinical questions
- Flag questions seeking diagnostic advice outside NG12 scope

#### Output Guardrails
- Verify all claims have supporting citations
- Check for hallucinated thresholds or criteria
- Ensure age/gender-specific considerations are mentioned

---

## Multi-Turn Conversation Strategy

### Conversation Memory

```python
# Store last N messages for context
conversation_history = [
    {"role": "user", "content": "...", "timestamp": "..."},
    {"role": "assistant", "content": "...", "citations": [...], "timestamp": "..."},
    # ... more messages
]
```

### Context Window

The agent considers the last 5 messages when processing follow-ups:

```python
recent_history = conversation_history[-5:]
```

This allows:
- Reference to previous topics (e.g., "What about if the patient is under 40?")
- Clarification requests (e.g., "Can you quote the part about duration thresholds?")
- Progressive refinement of queries

### Follow-Up Handling

For follow-up questions, the agent:
1. Includes conversation context in the prompt
2. Performs a new RAG search (not just using previous results)
3. Synthesizes new and previous information
4. Maintains citation accuracy for each new claim

---

## Query Examples

### Example 1: Direct Symptom Query

**User Question**: "What symptoms trigger an urgent referral for lung cancer?"

**Search Query Generated**: `lung cancer urgent referral symptoms`

**Response Format**:
```
According to NG12, the following symptoms trigger urgent referral for suspected
lung cancer:

- Unexplained hemoptysis [NG12 p.45]
- Persistent cough or chest X-ray findings suggesting lung cancer [NG12 p.46]
- Unexplained weight loss with relevant symptoms [NG12 p.47]
```

### Example 2: Age-Specific Query

**User Question**: "Does persistent hoarseness require urgent referral, and at what age?"

**Search Query Generated**: `persistent hoarseness urgent referral age criteria`

**Response Format**:
```
According to NG12, persistent hoarseness requires urgent referral via the
suspected cancer pathway for patients aged 45 and over when there is no
obvious cause [NG12 p.52]. For patients under 45, consider non-urgent referral
if symptoms persist beyond a specified timeframe [NG12 p.53].
```

### Example 3: Follow-Up Question

**User Question**: "What about if the patient is under 40?"

**Context**: Previous question about dyspepsia referrals

**Search Query Generated**: `dyspepsia under 40 referral criteria`

**Response Format**:
```
For patients under 40 with dyspepsia, NG12 recommends [NG12 p.78]:
- Consider Helicobacter pylori testing and treatment
- Only refer urgently if there are additional red flag symptoms
- Non-urgent referral may be appropriate if symptoms persist after treatment
```

---

## Prompt Engineering Techniques

### 1. Explicit Citation Requirement

The system prompt explicitly states:
> "Always cite your sources with specific page numbers"

This reinforces the grounding requirement.

### 2. Uncertainty Expression

The agent is instructed to say:
> "I couldn't find specific guidance on this in the NG12 text"

This prevents hallucination when evidence is missing.

### 3. Structured Response Format

The API returns structured JSON:
```json
{
  "answer": "natural language response",
  "citations": [
    {
      "source": "NG12 PDF",
      "page": 123,
      "chunk_id": "ng12_0123_04",
      "excerpt": "relevant text excerpt"
    }
  ]
}
```

---

## Evaluation Criteria

### Groundedness
- ✓ Every clinical claim has a citation
- ✓ Citations accurately reflect the retrieved text
- ✓ No recommendations beyond NG12 scope

### Citation Quality
- ✓ Specific page numbers (not ranges)
- ✓ Direct quotes or accurate paraphrases
- ✓ Relevant to the question asked

### Multi-Turn Coherence
- ✓ Follow-ups are understood in context
- ✓ Contradictions with previous responses are avoided
- ✓ Conversation history improves response quality

### Failure Behavior
- ✓ "Not found" responses when appropriate
- ✓ Suggestions to rephrase or clarify
- ✓ No fabrication of criteria

---

## Best Practices

1. **Always search first**: Every chat message triggers a new RAG search
2. **Multiple citations**: When relevant, cite multiple sources
3. **Quote key passages**: Direct quotes increase trust
4. **Acknowledge limitations**: Be clear about what NG12 doesn't cover
5. **Suggest clinical review**: When guidelines are unclear, recommend expert review
