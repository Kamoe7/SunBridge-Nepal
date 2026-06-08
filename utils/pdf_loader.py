import pdfplumber
from pathlib import Path

REAL_PDF_DIR = Path(__file__).parent.parent / "data" / "pdfs"

PDF1_FILENAME = "DSS_GZES230100125901_combined-1.pdf"
PDF2_FILENAME = "188_1115.pdf"
NEPQA_FILENAME = "NEPQA_2025.pdf"


def extract_text_from_pdf(pdf_path) :
    pages_text = []
    pdf = pdfplumber.open(pdf_path)
    try:
        print(f"    Pages found: {len(pdf.pages)}")
        for i, page in enumerate(pdf.pages):
            try:
                page_text = page.extract_text()
                if page_text and page_text.strip():
                    pages_text.append(
                        f"--- Page {i+1} ---\n{page_text.strip()}")
            except Exception as pe:
                print(f"    Warning: page {i+1} error: {pe}")
    finally:
        pdf.close()

    

    if not pages_text:
        raise RuntimeError("PDF opened but no text extracted.")

    return "\n\n".join(pages_text)


def load_pdf1():
    real_path = REAL_PDF_DIR / PDF1_FILENAME
    if real_path.exists():
        print(f"[PDF Loader] Using real PDF file: {real_path}")
        return extract_text_from_pdf(str(real_path)), {"filename": PDF1_FILENAME, "source": "Manufacturer PDF 1 (real)"}
    print("[PDF Loader] Real PDF not found. Using mock data for PDF 1.")
   


def load_pdf2():
    real_path = REAL_PDF_DIR / PDF2_FILENAME
    if real_path.exists():
        print(f"[PDF Loader] Using real PDF file: {real_path}")
        return extract_text_from_pdf(str(real_path)), {"filename": PDF2_FILENAME, "source": "Manufacturer PDF 2 (real)"}
    print("[PDF Loader] Real PDF not found. Using mock data for PDF 2.")
    


def load_nepqa():
    real_path = REAL_PDF_DIR / NEPQA_FILENAME
    if real_path.exists():
        print(f"[PDF Loader] Using real PDF file: {real_path}")
        return extract_text_from_pdf(str(real_path)), {"filename": NEPQA_FILENAME, "source": "NEPQA 2025 (real)"}
    print("[PDF Loader] Real PDF not found. Using mock data for NEPQA 2025.")
   
