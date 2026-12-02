
import re
import sys
from pathlib import Path


sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import DOCS_DIR, ROOT  

CHROMA_DIR = ROOT / ".chroma"
COLLECTION = "documents"
EMBED_MODEL = "all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

CHUNK_WORDS = 350    
OVERLAP_WORDS = 50    


def _clean(loc: str) -> str:
    """Tidy a heading so it reads well inside a citation."""
    loc = re.sub(r"\s+", " ", loc).strip()
    return loc[:60] if loc else loc


def load_pdf(path: Path):
    import pdfplumber
    blocks = []
    with pdfplumber.open(path) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                blocks.append({"text": text, "source": path.name, "loc": f"p{i}"})
    return blocks


def load_docx(path: Path):
    from docx import Document
    doc = Document(path)
    blocks, buf, section = [], [], "intro"
    for para in doc.paragraphs:
        txt = para.text.strip()
        if not txt:
            continue
        if (para.style.name or "").lower().startswith("heading"):
            if buf:
                blocks.append({"text": "\n".join(buf), "source": path.name, "loc": _clean(section)})
            buf, section = [], txt
        else:
            buf.append(txt)
    if buf:
        blocks.append({"text": "\n".join(buf), "source": path.name, "loc": _clean(section)})
    return blocks


def load_text(path: Path):
    text = path.read_text(encoding="utf-8", errors="ignore")
    if path.suffix.lower() != ".md":
        return [{"text": text, "source": path.name, "loc": None}]
  
    blocks, buf, section = [], [], "intro"
    for line in text.splitlines():
        m = re.match(r"^#+\s+(.*)", line)
        if m:
            if buf:
                blocks.append({"text": "\n".join(buf), "source": path.name, "loc": _clean(section)})
            buf, section = [], m.group(1)
        else:
            buf.append(line)
    if buf:
        blocks.append({"text": "\n".join(buf), "source": path.name, "loc": _clean(section)})
    return blocks


def load_all():
    """Walk documents/ and return a flat list of located text blocks."""
    blocks = []
    for path in sorted(Path(DOCS_DIR).iterdir()):
        if path.is_dir():
            continue
        ext = path.suffix.lower()
        try:
            if ext == ".pdf":
                blocks += load_pdf(path)
            elif ext == ".docx":
                blocks += load_docx(path)
            elif ext in (".md", ".txt"):
                blocks += load_text(path)
        except Exception as e:
            print(f"  ! skipped {path.name}: {e}")
    return blocks




def _citation(source, loc):
    return f"[DOC: {source}#{loc}]" if loc else f"[DOC: {source}]"


def chunk_blocks(blocks):
    chunks, step = [], CHUNK_WORDS - OVERLAP_WORDS
    for b in blocks:
        words = b["text"].split()
        if not words:
            continue
        for i in range(0, len(words), step):
            piece = " ".join(words[i:i + CHUNK_WORDS]).strip()
            if piece:
                chunks.append({
                    "text": piece,
                    "source": b["source"],
                    "citation": _citation(b["source"], b["loc"]),
                })
            if i + CHUNK_WORDS >= len(words):
                break
    return chunks




_embedder = None
_reranker = None


def embedder():
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        _embedder = SentenceTransformer(EMBED_MODEL)
    return _embedder


def reranker():
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder
        _reranker = CrossEncoder(RERANK_MODEL)
    return _reranker



def build_index():
    import chromadb
    chunks = chunk_blocks(load_all())
    print(f"Loaded + chunked: {len(chunks)} chunks")

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    col = client.create_collection(COLLECTION)

    embeddings = embedder().encode(
        [c["text"] for c in chunks], show_progress_bar=True
    ).tolist()
    col.add(
        ids=[str(i) for i in range(len(chunks))],
        documents=[c["text"] for c in chunks],
        embeddings=embeddings,
        metadatas=[{"source": c["source"], "citation": c["citation"]} for c in chunks],
    )
    print(f"Indexed {len(chunks)} chunks into Chroma at {CHROMA_DIR}")




class DocSearch:
    def __init__(self):
        import chromadb
        from rank_bm25 import BM25Okapi
        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        self.col = client.get_collection(COLLECTION)
        data = self.col.get(include=["documents", "metadatas"])
        self.ids = data["ids"]
        self.docs = data["documents"]
        self.metas = data["metadatas"]
        self.pos = {i: n for n, i in enumerate(self.ids)}
        self.bm25 = BM25Okapi([d.lower().split() for d in self.docs])

    def search(self, query, k=5, pool=20):
        # a) vector search (meaning)
        q_emb = embedder().encode([query]).tolist()
        vec_ids = self.col.query(query_embeddings=q_emb, n_results=pool)["ids"][0]

        # b) keyword search (exact terms, IDs)
        scores = self.bm25.get_scores(query.lower().split())
        bm_ids = [self.ids[n] for n in
                  sorted(range(len(scores)), key=lambda n: scores[n], reverse=True)[:pool]]

        # c) fuse the two rankings with Reciprocal Rank Fusion
        fused = {}
        for rank, i in enumerate(vec_ids):
            fused[i] = fused.get(i, 0) + 1.0 / (60 + rank)
        for rank, i in enumerate(bm_ids):
            fused[i] = fused.get(i, 0) + 1.0 / (60 + rank)
        candidates = sorted(fused, key=fused.get, reverse=True)[:pool]

        # d) rerank the pool, keep the best k
        pairs = [(query, self.docs[self.pos[i]]) for i in candidates]
        rr = reranker().predict(pairs)
        best = [i for i, _ in sorted(zip(candidates, rr), key=lambda x: x[1], reverse=True)[:k]]

        results = [self.docs[self.pos[i]] for i in best]
        citations = [self.metas[self.pos[i]]["citation"] for i in best]
        return {"results": results, "citations": citations}




_search = None


def search_documents(query, k=5):
    """Return {"results": [text...], "citations": ["[DOC: ...]", ...]}."""
    global _search
    if _search is None:
        _search = DocSearch()
    return _search.search(query, k=k)


if __name__ == "__main__":
    if "--build" in sys.argv or not CHROMA_DIR.exists():
        build_index()

    sample = "What is the payout policy for Partner tier creators?"
    print(f"\nQuery: {sample}")
    out = search_documents(sample)
    for text, cite in zip(out["results"], out["citations"]):
        print(f"\n{cite}\n{text[:300]}...")
