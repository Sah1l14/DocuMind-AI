
from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_documents(pages, chunk_size=800, chunk_overlap=150):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    chunks = []

    for page in pages:
        page_chunks = splitter.split_text(page["text"])

        for chunk in page_chunks:
            if chunk.strip():
                chunks.append({
                    "text": chunk,
                    "source": page.get("source", "unknown.pdf"),
                    "page": page["page"]
                })

    return chunks
