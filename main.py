from graph.state import ComplianceState
from graph.workflow import build_workflow
from utils.pdf_loader import load_pdf1, load_pdf2, load_nepqa
import sys
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent))


def main():
    print("=" * 60)
    print("  SunBridge Nepal -- Compliance Workflow")
    print("  Powered by LangGraph + Ollama (llama3.2)")
    print("=" * 60)

    print("\n[1/3] Loading source documents...")

    try:
        pdf1_text, pdf1_meta = load_pdf1()
        print(f"  PDF 1 loaded: {len(pdf1_text)} chars")
    except RuntimeError as e:
        print(f"\n  PDF 1 load failed: {e}")
        sys.exit(1)

    try:
        pdf2_text, pdf2_meta = load_pdf2()
        print(f"  PDF 2 loaded: {len(pdf2_text)} chars")
    except RuntimeError as e:
        print(f"\n  PDF 2 load failed: {e}")
        sys.exit(1)

    try:
        nepqa_text, nepqa_meta = load_nepqa()
        print(f"  NEPQA loaded: {len(nepqa_text)} chars")
    except RuntimeError as e:
        print(f"\n  NEPQA load failed: {e}")
        sys.exit(1)

    print("\n[2/3] Building LangGraph workflow...")
    workflow = build_workflow()

    initial_state = ComplianceState(
        pdf1_text=pdf1_text,
        pdf2_text=pdf2_text,
        pdf1_meta=pdf1_meta,
        pdf2_meta=pdf2_meta,
        nepqa_text=nepqa_text,
       
        pdf1_doc_type="",
        pdf1_doc_summary="",
        pdf2_doc_type="",
        pdf2_doc_summary="",
      
        pdf1_extracted="",
        pdf2_extracted="",
        reconciliation="",
        nepqa_context="",
        gap_analysis="",
        draft_report="",
        errors=[],
    )

    print("\n[3/3] Running compliance pipeline...\n")
    final_state = workflow.invoke(initial_state)

    output_dir = Path(__file__).parent / "output"
    output_dir.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    report_path = output_dir / "draft_report.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(final_state["draft_report"])
    print(f"\n  Draft report saved: {report_path}")

    debug_path = output_dir / f"debug_{timestamp}.md"
    with open(debug_path, "w", encoding="utf-8") as f:
        f.write("# Debug Output -- Full Pipeline State\n\n")
        f.write("## Document Classification\n")
        f.write(f"PDF 1 type: {final_state['pdf1_doc_type']}\n")
        f.write(f"PDF 1 summary: {final_state['pdf1_doc_summary']}\n\n")
        f.write(f"PDF 2 type: {final_state['pdf2_doc_type']}\n")
        f.write(f"PDF 2 summary: {final_state['pdf2_doc_summary']}\n\n")
        f.write("## PDF 1 Extracted\n")
        f.write(final_state["pdf1_extracted"] + "\n\n")
        f.write("## PDF 2 Extracted\n")
        f.write(final_state["pdf2_extracted"] + "\n\n")
        f.write("## Reconciliation\n")
        f.write(final_state["reconciliation"] + "\n\n")
        f.write("## NEPQA Context (RAG Retrieved)\n")
        f.write(final_state["nepqa_context"] + "\n\n")
        f.write("## Gap Analysis\n")
        f.write(final_state["gap_analysis"] + "\n\n")
        f.write("## Final Draft Report\n")
        f.write(final_state["draft_report"] + "\n\n")
        if final_state["errors"]:
            f.write("## Errors\n")
            for err in final_state["errors"]:
                f.write(f"- {err}\n")

    print(f"  Debug output saved: {debug_path}")

    if final_state["errors"]:
        print("\n  Errors encountered:")
        for err in final_state["errors"]:
            print(f"    - {err}")
    else:
        print("\n  Pipeline completed with no errors.")

    print("\n" + "=" * 60)
    print("  Done. Share output/draft_report.md with the Nepal agent.")
    print("=" * 60)


if __name__ == "__main__":
    main()
