import os, json, requests
from typing import List, Optional, Union, Dict, Any
from fastapi import FastAPI
from pydantic import BaseModel
from dotenv import load_dotenv

# Reuse the SAME helper functions you already wrote in the MCP server
# (these names must exist in mcp_qdrant_server.py)
from mcp_qdrant_server import embed_query, qdrant_search  # <- reuse

load_dotenv()
app = FastAPI(title="Akasha Qdrant API")

class QueryIn(BaseModel):
    query: str
    traditions: Union[str, List[str]]  # "Christian" or ["Christian","Hinduism"]
    topK: int = 6
    lang: Optional[str] = None

@app.get("/health")
def health():
    return {"ok": True}

@app.post("/query")
def query(body: QueryIn) -> Dict[str, Any]:
    vec = embed_query(body.query)                       # embeds with text-embedding-3-small
    return qdrant_search(vec, body.traditions, body.topK, body.lang)  # queries Qdrant with filter