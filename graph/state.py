from typing import TypedDict


class ComplianceState(TypedDict):
    pdf1_text: str
    pdf2_text: str
    pdf1_meta: dict
    pdf2_meta: dict
    nepqa_text: str

    pdf1_doc_type: str  
    pdf2_doc_type: str
    pdf1_doc_summary: str  
    pdf2_doc_summary: str

    pdf1_extracted: str
    pdf2_extracted: str

    reconciliation: str
    nepqa_context: str
    gap_analysis: str
    draft_report: str

    errors: list
    
    