
import re
from pathlib import Path
from pypdf import PdfReader


def clean_text(text):
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    lines = [line.strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line).strip()


def extract_text_from_pdf(file_path):
    pdf_path = Path(file_path)

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported.")

    try:
        reader = PdfReader(str(pdf_path))

        if reader.is_encrypted:
            raise ValueError("Password-protected PDFs are not supported.")

        pages = []

        for page_number, page in enumerate(reader.pages, start=1):
            raw_text = page.extract_text() or ""
            cleaned_text = clean_text(raw_text)

            if cleaned_text:
                pages.append({
                    "source": pdf_path.name,
                    "page": page_number,
                    "text": cleaned_text
                })

        if not pages:
            raise ValueError(
                "No readable text found. This PDF may be scanned."
            )

        return pages

    except ValueError:
        raise
    except Exception as error:
        raise ValueError(
            f"Could not process {pdf_path.name}: {error}"
        ) from error


def extract_multiple_pdfs(file_paths):
    all_pages = []
    processed_files = set()
    errors = []

    for file_path in file_paths:
        path = Path(file_path)
        file_key = str(path.resolve()).lower()

        if file_key in processed_files:
            continue

        processed_files.add(file_key)

        try:
            pages = extract_text_from_pdf(path)
            all_pages.extend(pages)
        except Exception as error:
            errors.append({
                "document": path.name,
                "error": str(error)
            })

    return all_pages, errors
