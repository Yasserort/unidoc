"""Indexation : PDF -> texte -> chunks -> embeddings -> base vectorielle Chroma.

Les chunks sont aussi sauvegardés en JSON (storage/nodes.json) pour BM25 et GraphRAG.
"""
from __future__ import annotations

import json
import re

import chromadb
from llama_index.core import Document, StorageContext, VectorStoreIndex
from llama_index.core.node_parser import SemanticSplitterNodeParser, SentenceSplitter
from llama_index.core.schema import TextNode
from llama_index.vector_stores.chroma import ChromaVectorStore
from pypdf import PdfReader

from .config import CONFIG
from .models import get_embed_model

COLLECTION = "unidoc"


def _clean(text: str) -> str:
    text = re.sub(r"-\n(\w)", r"\1", text)        # mots coupés en fin de ligne
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)  # retours à la ligne internes aux paragraphes
    return re.sub(r"[ \t]+", " ", text).strip()


def load_documents() -> list[Document]:
    """Un Document LlamaIndex par page de PDF, avec le nom du fichier et le numéro de page."""
    pdfs = sorted(CONFIG.corpus_dir.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"Aucun PDF dans {CONFIG.corpus_dir}")
    docs = []
    for pdf in pdfs:
        for page_no, page in enumerate(PdfReader(str(pdf)).pages, start=1):
            text = _clean(page.extract_text() or "")
            if text:
                docs.append(Document(text=text, metadata={"file_name": pdf.name, "page_label": str(page_no)}))
    return docs


def chunk_documents(docs, strategy: str = "recursive") -> list[TextNode]:
    if strategy == "semantic":
        # Coupe quand la similarité entre phrases voisines chute (95e percentile des écarts)
        parser = SemanticSplitterNodeParser.from_defaults(
            embed_model=get_embed_model(), breakpoint_percentile_threshold=95, buffer_size=1)
    else:
        # Découpage récursif : paragraphes, puis phrases, puis mots, avec chevauchement
        parser = SentenceSplitter(chunk_size=CONFIG.chunk_size, chunk_overlap=CONFIG.chunk_overlap)
    nodes = parser.get_nodes_from_documents(docs)
    for i, n in enumerate(nodes):
        n.id_ = f"chunk-{i:04d}"
        n.excluded_embed_metadata_keys = ["file_name", "page_label"]
        n.excluded_llm_metadata_keys = ["file_name", "page_label"]
    return nodes


def _chroma_store(reset: bool = False) -> ChromaVectorStore:
    # On vide la collection plutôt que de supprimer le dossier : Chroma garde le client ouvert en
    # mémoire, et supprimer ses fichiers pendant qu'il tourne rend la base inutilisable.
    client = chromadb.PersistentClient(path=str(CONFIG.chroma_dir))
    if reset and COLLECTION in [c.name if hasattr(c, "name") else c for c in client.list_collections()]:
        client.delete_collection(COLLECTION)
    collection = client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})
    return ChromaVectorStore(chroma_collection=collection)


def build_index(strategy: str = "recursive") -> dict:
    docs = load_documents()
    nodes = chunk_documents(docs, strategy)
    CONFIG.storage_dir.mkdir(parents=True, exist_ok=True)
    store = _chroma_store(reset=True)
    VectorStoreIndex(nodes, storage_context=StorageContext.from_defaults(vector_store=store),
                     embed_model=get_embed_model(), show_progress=True)
    CONFIG.nodes_path.write_text(
        json.dumps([n.to_dict() for n in nodes], ensure_ascii=False), encoding="utf-8")
    stats = {"documents": len({d.metadata["file_name"] for d in docs}), "pages": len(docs),
             "chunks": len(nodes), "strategy": strategy}
    (CONFIG.storage_dir / "index_stats.json").write_text(json.dumps(stats), encoding="utf-8")
    return stats


def index_exists() -> bool:
    return CONFIG.nodes_path.exists() and CONFIG.chroma_dir.exists()


def load_index() -> tuple[VectorStoreIndex, list[TextNode]]:
    if not index_exists():
        raise FileNotFoundError("Index absent : lancez d'abord `python -m unidoc ingest`.")
    nodes = [TextNode.from_dict(d) for d in json.loads(CONFIG.nodes_path.read_text(encoding="utf-8"))]
    index = VectorStoreIndex.from_vector_store(_chroma_store(), embed_model=get_embed_model())
    return index, nodes


def node_to_chunk(node, score=None):
    from .schema import Chunk

    md = node.metadata or {}
    return Chunk(text=node.get_content(), source=md.get("file_name", ""), page=str(md.get("page_label", "")),
                 score=None if score is None else float(score), chunk_id=node.node_id)
