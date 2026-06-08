from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage
from graph.state import ComplianceState
from utils.rag_engine import NEPQARetriever

def get_llm():
    return ChatOllama(
        model="mistral",
        temperature=0,
        num_ctx=8192,
    )


def call_llm(system_prompt: str, user_prompt: str) -> str:
    llm = get_llm()
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ]
    response = llm.invoke(messages)
    return response.content.strip()

def classify_docs(state: ComplianceState) -> ComplianceState:
    """
    Reads the first ~3000 chars of each PDF and classifies what type of
    document it is before extraction. This prevents the LLM from trying
    to extract product specs from calibration lists or equipment inventories.

    Document types we expect:
    - IEC/safety test report (long, contains test procedures, equipment lists, results)
    - Product datasheet (short, contains specs table, efficiency curves)
    - Quality inspection certificate (medium, pass/fail summary)
    - Declaration of conformity (short, lists standards met)
    - Other (describe)
    """
    print("\n[Node] classify_docs -- understanding what each PDF actually is...")

    system = """You are a document analyst. Your job is to identify what type of 
technical document you are reading based on its content and structure.
Be precise and concise. Do not guess -- base your answer only on what is visible."""

    def classify_one(text: str, filename: str) -> tuple:
        # Use first 3000 chars -- enough to identify doc type without wasting context
        sample = text[:3000]

        user = f"""Read this excerpt from a PDF and answer two questions:

1. DOCUMENT TYPE: What type of document is this? Choose the best match:
   - IEC/safety test report (contains test procedures, measurement equipment lists, pass/fail results for specific standards)
   - Product datasheet (contains product specs, electrical parameters, dimensions, efficiency)
   - Quality inspection certificate (factory inspection result, sample pass/fail)
   - Declaration of conformity (lists standards the product claims to meet)
   - Combined document (multiple document types merged into one PDF)
   - Other (describe briefly)

2. DOCUMENT SUMMARY: In 2-3 sentences, what does this document contain and what product does it cover?
   Include: manufacturer name if visible, model number if visible, standards covered if visible.

3. EXTRACTION STRATEGY: Given the document type, which sections are most likely to contain
   compliance-relevant product specs (power, voltage, certifications, labeling)?
   Name the sections or page ranges if identifiable.

FILENAME: {filename}
DOCUMENT EXCERPT:
{sample}

Reply in this exact format:
TYPE: <document type>
SUMMARY: <2-3 sentence summary>
STRATEGY: <where to find compliance data>
"""
        result = call_llm(system, user)
        # Parse type and summary from response
        doc_type = "Unknown"
        doc_summary = result
        for line in result.split("\n"):
            if line.startswith("TYPE:"):
                doc_type = line.replace("TYPE:", "").strip()
            if line.startswith("SUMMARY:"):
                doc_summary = line.replace("SUMMARY:", "").strip()
        return doc_type, doc_summary, result

    errors = list(state.get("errors", []))

    try:
        t1, s1, full1 = classify_one(
            state["pdf1_text"], state["pdf1_meta"].get("filename", "PDF1"))
        print(f"  PDF 1 type: {t1}")
        print(f"  PDF 1 summary: {s1[:100]}...")
    except Exception as e:
        t1, s1 = "Unknown", "Classification failed"
        errors.append(f"classify pdf1 failed: {e}")

  
    try:
        t2, s2, full2 = classify_one(
            state["pdf2_text"], state["pdf2_meta"].get("filename", "PDF2"))
        print(f"  PDF 2 type: {t2}")
        print(f"  PDF 2 summary: {s2[:100]}...")
    except Exception as e:
        t2, s2 = "Unknown", "Classification failed"
        errors.append(f"classify pdf2 failed: {e}")

    return {
        **state,
        "pdf1_doc_type": t1,
        "pdf1_doc_summary": s1,
        "pdf2_doc_type": t2,
        "pdf2_doc_summary": s2,
        "errors": errors,
    }


def extract_pdf1(state: ComplianceState) -> ComplianceState:
    print("\n[Node] extract_pdf1 -- extracting compliance fields from PDF 1...")
    print(f"  Document type: {state.get('pdf1_doc_type', 'Unknown')}")
    

    system = """You are a technical compliance analyst extracting information from 
manufacturer documents for a Nepal solar inverter import review.
Extract only what is explicitly stated. Mark anything not found as 'Not stated'.
Do not infer or estimate values."""

    doc_type = state.get("pdf1_doc_type", "Unknown")
    doc_summary = state.get("pdf1_doc_summary", "")

    # Truncate to fit context -- test reports can be huge
    # For a 72-page test report, first 15000 chars covers cover page,
    # test item description, and key results
    text_sample = state["pdf1_text"][:15000]
    has_more = len(state["pdf1_text"]) > 15000

    user = f"""This document has been classified as: {doc_type}
Document summary: {doc_summary}

{"NOTE: This is a long document. The excerpt below covers the first portion. " if has_more else ""}
{"For a test report, focus on: test item description, rated parameters, standards tested, pass/fail results, lab name, certificate numbers." if "test report" in doc_type.lower() else ""}
{"For a datasheet, focus on: all electrical parameters, physical specs, certifications, labeling." if "datasheet" in doc_type.lower() else ""}

Extract the following compliance-relevant fields. For each field:
- Quote or closely paraphrase the exact value from the document
- If the field is not present, write 'Not stated'
- If the document type means this field would not normally appear here, write 'N/A for this doc type'

FIELDS:
1. Manufacturer name (exact legal name as it appears)
2. Manufacturer address
3. Product name / description
4. Model number (exact, including any suffix or variant)
5. Rated output power (W or kW)
6. AC output voltage (V)
7. AC frequency (Hz)
8. DC input voltage range (MPPT range)
9. Maximum DC input voltage
10. Maximum DC input current per MPPT
11. Number of MPPT trackers
12. Rated AC output current
13. Power factor
14. Total Harmonic Distortion (THD)
15. Peak conversion efficiency (%)
16. European or CEC efficiency (%)
17. IP protection rating
18. Operating temperature range
19. Altitude operating limit
20. Net weight (kg)
21. Dimensions (mm)
22. Standards tested or referenced (list all IEC, EN, GB numbers)
23. Test laboratory name
24. Test certificate number(s)
25. Test date(s)
26. Anti-islanding standard or method
27. DC injection limit
28. Label languages stated
29. Country of origin
30. HS code

DOCUMENT EXCERPT (from {state['pdf1_meta'].get('filename', 'PDF 1')}):
{text_sample}

Format: numbered list 1-30, one field per line.
"""

    try:
        result = call_llm(system, user)
        return {**state, "pdf1_extracted": result}
    except Exception as e:
        error = f"extract_pdf1 failed: {e}"
        print(f"  [ERROR] {error}")
        return {**state, "pdf1_extracted": "EXTRACTION FAILED", "errors": state.get("errors", []) + [error]}



def extract_pdf2(state: ComplianceState) -> ComplianceState:
    print("\n[Node] extract_pdf2 -- extracting compliance fields from PDF 2...")
    print(f"  Document type: {state.get('pdf2_doc_type', 'Unknown')}")

    system = """You are a technical compliance analyst extracting information from 
manufacturer documents for a Nepal solar inverter import review.
Extract only what is explicitly stated. Mark anything not found as 'Not stated'.
Do not infer or estimate values."""

    doc_type = state.get("pdf2_doc_type", "Unknown")
    doc_summary = state.get("pdf2_doc_summary", "")

    text_sample = state["pdf2_text"][:15000]
    has_more = len(state["pdf2_text"]) > 15000

    user = f"""This document has been classified as: {doc_type}
Document summary: {doc_summary}

{"NOTE: This is a long document. The excerpt below covers the first portion. " if has_more else ""}
{"For a test report, focus on: test item description, rated parameters, standards tested, pass/fail results, lab name, certificate numbers." if "test report" in doc_type.lower() else ""}
{"For a datasheet, focus on: all electrical parameters, physical specs, certifications, labeling." if "datasheet" in doc_type.lower() else ""}

Extract the following compliance-relevant fields. For each field:
- Quote or closely paraphrase the exact value from the document
- If the field is not present, write 'Not stated'
- If the document type means this field would not normally appear here, write 'N/A for this doc type'

FIELDS:
1. Manufacturer name (exact legal name as it appears)
2. Manufacturer address
3. Product name / description
4. Model number (exact, including any suffix or variant)
5. Rated output power (W or kW)
6. AC output voltage (V)
7. AC frequency (Hz)
8. DC input voltage range (MPPT range)
9. Maximum DC input voltage
10. Maximum DC input current per MPPT
11. Number of MPPT trackers
12. Rated AC output current
13. Rated AC output current
14. Total Harmonic Distortion (THD)
15. Peak conversion efficiency (%)
16. European or CEC efficiency (%)
17. IP protection rating
18. Operating temperature range
19. Altitude operating limit
20. Net weight (kg)
21. Dimensions (mm)
22. Standards tested or referenced (list all IEC, EN, GB numbers)
23. Test laboratory name
24. Test certificate number(s)
25. Test date(s)
26. Anti-islanding standard or method
27. DC injection limit
28. Label languages stated
29. Country of origin
30. HS code

DOCUMENT EXCERPT (from {state['pdf2_meta'].get('filename', 'PDF 2')}):
{text_sample}

Format: numbered list 1-30, one field per line.
"""

    try:
        result = call_llm(system, user)
        return {**state, "pdf2_extracted": result}
    except Exception as e:
        error = f"extract_pdf2 failed: {e}"
        print(f"  [ERROR] {error}")
        return {**state, "pdf2_extracted": "EXTRACTION FAILED", "errors": state.get("errors", []) + [error]}


def reconcile(state: ComplianceState) -> ComplianceState:
    print("\n[Node] reconcile -- comparing PDF 1 vs PDF 2 field by field...")

    system = """You are a compliance analyst performing document reconciliation.
Your job is to compare extracted fields across two documents and flag real inconsistencies.
Be precise. Account for document type -- a test report will not have dimensions, 
and that is not a mismatch. A mismatch is when both documents have a value and they differ."""

    user = f"""Compare extracted fields from two manufacturer documents.

IMPORTANT CONTEXT:
- PDF 1 is a: {state.get('pdf1_doc_type', 'Unknown')}
- PDF 2 is a: {state.get('pdf2_doc_type', 'Unknown')}

These may be different document types covering the same product.
Fields absent because of document type = mark as N/A FOR DOC TYPE, not a mismatch.
Fields present in both with different values = real mismatch, flag clearly.

For each of the 30 fields:
- MATCH: both sources agree -> show agreed value
- MISMATCH: both have a value but they differ -> show both values, explain significance
- ONE SOURCE: only one doc has this field (and the other doc type would not normally have it) -> note which
- CONFLICT: one doc has it, the other should have it but doesn't -> flag as gap
- NOT FOUND: neither source has it -> note as missing from both

PDF 1 ({state['pdf1_doc_type']}) EXTRACTED:
{state['pdf1_extracted']}

PDF 2 ({state['pdf2_doc_type']}) EXTRACTED:
{state['pdf2_extracted']}

After the field-by-field comparison, write a clear summary:
- How many genuine mismatches (same field, different values)?
- Which mismatches are most significant for Nepal import review?
- What does each document contribute that the other doesn't?
- Is there enough combined information to identify the product clearly?
"""

    try:
        result = call_llm(system, user)
        return {**state, "reconciliation": result}
    except Exception as e:
        error = f"reconcile failed: {e}"
        print(f"  [ERROR] {error}")
        return {**state, "reconciliation": "RECONCILIATION FAILED", "errors": state.get("errors", []) + [error]}



def retrieve_nepqa(state: ComplianceState) -> ComplianceState:
    print("\n[Node] retrieve_nepqa -- RAG retrieval from NEPQA 2025 guideline...")

    retriever = NEPQARetriever(state["nepqa_text"])

    compliance_topics = [
        "mandatory test certificates IEC 62109 62116 61727",
        "labeling requirements language English Nepali",
        "altitude derating Nepal high altitude",
        "anti-islanding protection requirement",
        "manufacturer documentation credentials authorization",
        "model number consistency across documents",
        "importer obligations documentation",
        "grid voltage frequency compatibility Nepal 230V 50Hz",
        "customs HS code import duty",
        "rejection reasons missing documents inconsistency",
    ]

    nepqa_context = retriever.retrieve_for_topics(
        compliance_topics, top_k_each=3)
    print(f"  Retrieved {len(nepqa_context)} chars of NEPQA context")

    return {**state, "nepqa_context": nepqa_context}


def gap_analysis(state: ComplianceState) -> ComplianceState:
    print("\n[Node] gap_analysis -- mapping against Nepal import requirements...")

    system = """You are a Nepal import compliance specialist.
    
    CRITICAL INSTRUCTIONS:
    1. The shipment contains ONLY Grid-Tied Inverters.
    2. IGNORE and completely filter out any text in the retrieved NEPQA context relating to batteries, solar PV modules, street lamps, solar cooking, or water pumps. They are completely unrelated to this shipment.
    3. Focus exclusively on Inverter Safety (IEC 62109-1/-2), Grid Interconnection (IEC 61727), and Anti-Islanding (IEC 62116).
    4. If any mandatory inverter standard is missing, flag it clearly as an action item.
    
Be honest about gaps. Do not assume missing information is available elsewhere.
Use only the NEPQA sections provided -- do not invent requirements.
Your analysis will be read by a Nepal import agent."""
    user = f"""Perform a gap analysis: manufacturer documents vs Nepal NEPQA 2025 requirements.

DOCUMENT CONTEXT:
- PDF 1 is a: {state.get('pdf1_doc_type', 'Unknown')} -- {state.get('pdf1_doc_summary', '')}
- PDF 2 is a: {state.get('pdf2_doc_type', 'Unknown')} -- {state.get('pdf2_doc_summary', '')}

For each requirement area, state:
STATUS: Satisfied / Partial / Missing / Unclear
EVIDENCE: What the docs say (or don't say), with reference to which PDF
ACTION: What SunBridge must do

REQUIREMENT AREAS:
1. Product identification (model number consistent and clear across docs?)
2. Manufacturer credentials (legal name consistent, address present?)
3. Test certificates -- IEC 62109-1 safety
4. Test certificates -- IEC 62109-2 PV inverter safety  
5. Test certificates -- IEC 61727 grid interface
6. Test certificates -- IEC 62116 anti-islanding
7. Test laboratory accreditation (is the lab name recognized? CNAS/DAkkS/UKAS accredited?)
8. Grid compatibility (230V, 50Hz, power factor >= 0.95, THD < 5%)
9. Anti-islanding compliance evidence
10. Altitude operating range (Nepal context: up to 3000m+ for highland installs)
11. Labeling compliance (English language, all required fields present?)
12. Country of origin documentation
13. Importer authorization letter from manufacturer
14. Document consistency (do both docs describe the same product?)

RECONCILED DATA:
{state['reconciliation']}

NEPQA 2025 REQUIREMENTS (retrieved):
{state['nepqa_context']}

End with a prioritized top 5 action list for SunBridge before agent submission.
"""

    try:
        result = call_llm(system, user)
        return {**state, "gap_analysis": result}
    except Exception as e:
        error = f"gap_analysis failed: {e}"
        print(f"  [ERROR] {error}")
        return {**state, "gap_analysis": "GAP ANALYSIS FAILED", "errors": state.get("errors", []) + [error]}

def generate_report(state: ComplianceState) -> ComplianceState:
    print("\n[Node] generate_report -- producing final draft for SunBridge...")

    system = """You are drafting a compliance review document for a trading company's Nepal import agent.
Write clearly and professionally. Be direct about uncertainties.
Do not pad with generic text. Use clean markdown."""

    user = f"""Write a Nepal import compliance draft for SunBridge Trading.

DOCUMENT CONTEXT:
- PDF 1 ({state['pdf1_meta'].get('filename')}): {state.get('pdf1_doc_type')} -- {state.get('pdf1_doc_summary', '')}
- PDF 2 ({state['pdf2_meta'].get('filename')}): {state.get('pdf2_doc_type')} -- {state.get('pdf2_doc_summary', '')}

Structure the document exactly as below. Be specific -- use actual values from the data, not placeholders.

---
# Nepal Import Compliance Draft
**Prepared for:** SunBridge Trading Pvt. Ltd., Kathmandu
**Product:** Grid-Tied Solar Inverter (China import)
**Source documents:** {state['pdf1_meta'].get('filename')}, {state['pdf2_meta'].get('filename')}
**Reference guideline:** NEPQA 2025
**Status:** Work in Progress -- for agent review

## 1. Product Overview
What product is being imported. Model number, manufacturer, product type.
Note clearly if there is uncertainty about the variant.

## 2. Manufacturer Information
Exact manufacturer name(s) as they appear across documents.
Flag clearly if name differs and what SunBridge needs to do about it.

## 3. Technical Specifications
Table of key specs from the documents. Include: power, voltage, frequency, 
IP rating, efficiency, altitude limit, weight. 
Mark each value with its source (PDF1 or PDF2).
If values conflict, show both.

## 4. Test Certificates and Standards
What certifications are documented, from which lab, covering which standards.
Flag which mandatory Nepal IEC requirements are covered and which are missing.

## 5. Document Consistency Issues
Specific mismatches found. Explain why each matters for Nepal import review.
Do not list equipment calibration data or test bench equipment as mismatches.

## 6. Labeling Review
What the documents say about labeling. What is missing for Nepal compliance.

## 7. Gap Summary
Clear table: Requirement | Status | Notes

## 8. Actions Required Before Submission
Numbered priority list. Specific and actionable.

## 9. Analyst Notes
What data sources were used, what the limitations of this draft are,
and what a complete submission would additionally require.
---

GAP ANALYSIS:
{state['gap_analysis']}

RECONCILIATION:
{state['reconciliation']}
"""

    try:
        result = call_llm(system, user)
        return {**state, "draft_report": result}
    except Exception as e:
        error = f"generate_report failed: {e}"
        print(f"  [ERROR] {error}")
        return {**state, "draft_report": "REPORT GENERATION FAILED", "errors": state.get("errors", []) + [error]}
