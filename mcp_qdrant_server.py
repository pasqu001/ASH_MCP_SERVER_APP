import os, json, requests
from typing import Any, Dict, List, Union
from dotenv import load_dotenv
from openai import OpenAI
from mcp.server.fastmcp import FastMCP

# --- Load env ---
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
QDRANT_URL     = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
COLLECTION     = os.getenv("COLLECTION", "asha_chunks")

if not (OPENAI_API_KEY and QDRANT_URL and QDRANT_API_KEY):
    raise RuntimeError("Missing env vars: OPENAI_API_KEY, QDRANT_URL, QDRANT_API_KEY")

oai = OpenAI(api_key=OPENAI_API_KEY)
app = FastMCP("akasha-qdrant-mcp")

# --- helpers ---
def embed_query(text: str) -> List[float]:
    """Use the SAME embedding model as ingest (text-embedding-3-small, 1536-d)."""
    resp = oai.embeddings.create(model="text-embedding-3-small", input=text)
    return resp.data[0].embedding

def qdrant_search(vector: List[float],
                  traditions: Union[str, List[str]],
                  top_k: int = 6,
                  lang: str | None = None) -> Dict[str, Any]:
    """Search Qdrant with a filter that matches ANY of the selected traditions."""
    # Normalize to list
    tr_list = traditions if isinstance(traditions, list) else [traditions]

    must: List[Dict[str, Any]] = [
        {"key": "traditions", "match": {"any": tr_list}}
    ]
    if lang:
        must.append({"key": "lang", "match": {"value": lang}})

    body = {
        "vector": vector,
        "top": top_k,
        "with_payload": True,
        "filter": {"must": must}
    }

    resp = requests.post(
        f"{QDRANT_URL}/collections/{COLLECTION}/points/search",
        headers={"Content-Type": "application/json", "api-key": QDRANT_API_KEY},
        data=json.dumps(body),
        timeout=30,
    )
    resp.raise_for_status()
    data = resp.json()

    snippets = []
    for p in data.get("result", []):
        payload = p.get("payload", {}) or {}
        snippets.append({
            "text":        payload.get("text", ""),
            "title":       payload.get("title"),
            "verse_ref":   payload.get("verse_ref"),
            "source_type": payload.get("source_type"),
            "traditions":  payload.get("traditions"),
            "score":       p.get("score"),
        })
    return {"snippets": snippets}

# --- MCP tool: qdrant_search ---
@app.tool()  # FastMCP will infer JSON schema from type hints & docstring
def qdrant_search_tool(
    query: str,
    traditions: Union[str, List[str]],
    topK: int = 6,
    lang: str | None = None,
) -> Dict[str, Any]:
    """
    Embed the query with text-embedding-3-small and search Qdrant.
    traditions: a string (e.g., "Christian") OR a list like ["Christian","Hinduism"].
    Returns: {"snippets":[{"text","title","verse_ref","source_type","traditions","score"}]}
    """
    vector = embed_query(query)
    return qdrant_search(vector, traditions, top_k=topK, lang=lang)

if __name__ == "__main__":
    # Runs an MCP server over stdin/stdout (what Agent Builder expects)
    app.run()