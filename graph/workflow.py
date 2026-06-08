from langgraph.graph import StateGraph, START, END
from graph.state import ComplianceState
from graph.nodes import (
    classify_docs,
    extract_pdf1,
    extract_pdf2,
    reconcile,
    retrieve_nepqa,
    gap_analysis,
    generate_report,
)


def build_workflow():
    try:
        graph = StateGraph(ComplianceState)
    except TypeError:
        graph = StateGraph(state_schema=ComplianceState)

    graph.add_node("classify_docs", classify_docs)
    graph.add_node("extract_pdf1", extract_pdf1)
    graph.add_node("extract_pdf2", extract_pdf2)
    graph.add_node("reconcile", reconcile)
    graph.add_node("retrieve_nepqa", retrieve_nepqa)
    graph.add_node("gap_analysis", gap_analysis)
    graph.add_node("generate_report", generate_report)

    graph.add_edge(START, "classify_docs")
    graph.add_edge("classify_docs", "extract_pdf1")
    graph.add_edge("extract_pdf1", "extract_pdf2")
    graph.add_edge("extract_pdf2", "reconcile")
    graph.add_edge("reconcile", "retrieve_nepqa")
    graph.add_edge("retrieve_nepqa", "gap_analysis")
    graph.add_edge("gap_analysis", "generate_report")
    graph.add_edge("generate_report", END)

    return graph.compile()
