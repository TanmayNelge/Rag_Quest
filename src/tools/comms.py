"""
Phase 4 - Emails + Slack retrieval tool for the MWI RAG agent (Person B).

Searches corporate emails and Slack messages by meaning + keywords and returns
them WITH citations:
    [EMAIL: EM-0001]     (one email thread message)
    [SLACK: SL-0001]     (one Slack message)

Each message is one chunk (they're short), so a citation maps 1:1 to a message.
Email attachments (e.g. the HDFC fraud alert) are folded into their email's text
so they're searchable under that email's citation.

Reuses the same local models and hybrid+rerank search as the documents tool.

Usage:
    python src/tools/comms.py --build     # build the index, then run a sample query
    python src/tools/comms.py             # just query (index must already exist)

Import from the agent:
    from tools.comms import search_communications
    out = search_communications("HDFC fraud alert")
    # -> {"results": [...text...], "citations": ["[EMAIL: ...]", "[SLACK: ...]"]}
"""

import json
import sys
from pathlib import Path

# Make `config` and the sibling `tools.documents` importable.
sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import EMAILS_PATH, SLACK_DIR          # noqa: E402
from tools.documents import embedder, reranker     # reuse the loaded models  # noqa: E402

CHROMA_DIR = Path(EMAILS_PATH).resolve().parent.parent.parent / ".chroma"
COLLECTION = "communications"


# --------------------------------------------------------------------------
# 1. LOADERS  -  one chunk per message, citation stamped on each
# --------------------------------------------------------------------------

def load_emails():
    emails = json.loads(Path(EMAILS_PATH).read_text(encoding="utf-8"))
    att_dir = Path(EMAILS_PATH).parent / "attachments"
    out = []
    for m in emails:
        parts = [m.get("subject", ""), m.get("body", "")]
        # fold attachment text in, so it's searchable under this email
        for fn in m.get("attachments") or []:
            fp = att_dir / fn
            if fp.exists():
                parts.append(f"ATTACHMENT {fn}:\n{fp.read_text(encoding='utf-8', errors='ignore')}")
        cite = f"[EMAIL: {m['email_id']}]"
        out.append({
            "text": "\n".join(p for p in parts if p),
            "meta": {
                "source": "email", "citation": cite,
                "sender": m.get("sender") or "", "thread_id": m.get("thread_id") or "",
                "timestamp": m.get("timestamp_utc") or "",
            },
        })
    return out


def load_slack():
    msgs = json.loads((Path(SLACK_DIR) / "messages.json").read_text(encoding="utf-8"))
    users = json.loads((Path(SLACK_DIR) / "users.json").read_text(encoding="utf-8"))
    name = {u["user_id"]: (u.get("name") or u.get("display_name") or u.get("emp_id", "")) for u in users}
    out = []
    for m in msgs:
        who = name.get(m.get("user_id"), m.get("emp_id", ""))
        cite = f"[SLACK: {m['message_id']}]"
        out.append({
            # prepend sender + channel so searching a person or channel works
            "text": f"{who} in {m.get('channel_name', '')}: {m.get('text', '')}",
            "meta": {
                "source": "slack", "citation": cite,
                "emp_id": m.get("emp_id") or "", "channel": m.get("channel_name") or "",
                "thread_ts": m.get("thread_ts") or "", "timestamp": m.get("timestamp_utc") or "",
            },
        })
    return out


# --------------------------------------------------------------------------
# 2. BUILD THE INDEX  (run once; re-run with --build after data changes)
# --------------------------------------------------------------------------

def build_index():
    import chromadb
    items = load_emails() + load_slack()
    print(f"Loaded {len(items)} messages (emails + slack)")

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    col = client.create_collection(COLLECTION)

    embeddings = embedder().encode([c["text"] for c in items], show_progress_bar=True).tolist()
    col.add(
        ids=[str(i) for i in range(len(items))],
        documents=[c["text"] for c in items],
        embeddings=embeddings,
        metadatas=[c["meta"] for c in items],
    )
    print(f"Indexed {len(items)} messages into Chroma collection '{COLLECTION}'")


# --------------------------------------------------------------------------
# 3. SEARCH  -  hybrid (vector + BM25 via RRF) then cross-encoder rerank
# --------------------------------------------------------------------------

class CommsSearch:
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
        q_emb = embedder().encode([query]).tolist()
        vec_ids = self.col.query(query_embeddings=q_emb, n_results=pool)["ids"][0]

        scores = self.bm25.get_scores(query.lower().split())
        bm_ids = [self.ids[n] for n in
                  sorted(range(len(scores)), key=lambda n: scores[n], reverse=True)[:pool]]

        fused = {}
        for rank, i in enumerate(vec_ids):
            fused[i] = fused.get(i, 0) + 1.0 / (60 + rank)
        for rank, i in enumerate(bm_ids):
            fused[i] = fused.get(i, 0) + 1.0 / (60 + rank)
        candidates = sorted(fused, key=fused.get, reverse=True)[:pool]

        pairs = [(query, self.docs[self.pos[i]]) for i in candidates]
        rr = reranker().predict(pairs)
        best = [i for i, _ in sorted(zip(candidates, rr), key=lambda x: x[1], reverse=True)[:k]]

        results = [self.docs[self.pos[i]] for i in best]
        citations = [self.metas[self.pos[i]]["citation"] for i in best]
        return {"results": results, "citations": citations}


# --------------------------------------------------------------------------
# 4. PUBLIC API  -  the shape the whole team agreed on
# --------------------------------------------------------------------------

_search = None


def search_communications(query, k=5):
    """Return {"results": [text...], "citations": ["[EMAIL: ...]", "[SLACK: ...]"]}."""
    global _search
    if _search is None:
        _search = CommsSearch()
    return _search.search(query, k=k)


if __name__ == "__main__":
    needs_build = "--build" in sys.argv
    if not needs_build:
        import chromadb
        try:
            chromadb.PersistentClient(path=str(CHROMA_DIR)).get_collection(COLLECTION)
        except Exception:
            needs_build = True
    if needs_build:
        build_index()

    sample = "HDFC fraud alert"
    print(f"\nQuery: {sample}")
    out = search_communications(sample)
    for text, cite in zip(out["results"], out["citations"]):
        print(f"\n{cite}\n{text[:300]}...")
