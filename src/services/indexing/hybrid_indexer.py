"""Service for indexing legal documents with chunking and embeddings for hybrid search."""

import logging
from typing import Dict, List

from src.services.embeddings.jina_client import JinaEmbeddingsClient
from src.services.opensearch.client import OpenSearchClient

from .text_chunker import TextChunker

logger = logging.getLogger(__name__)


class HybridIndexingService:
    """Orchestrates chunking, embedding generation, and OpenSearch indexing."""

    def __init__(self, chunker: TextChunker, embeddings_client: JinaEmbeddingsClient, opensearch_client: OpenSearchClient):
        self.chunker = chunker
        self.embeddings_client = embeddings_client
        self.opensearch_client = opensearch_client
        logger.info("Hybrid indexing service initialized")

    async def index_document(self, document_data: Dict) -> Dict[str, int]:
        """Index a single legal document with chunking and embeddings."""
        document_id = document_data.get("document_id")
        db_id = str(document_data.get("id", ""))

        if not document_id:
            logger.error("Document missing document_id")
            return {"chunks_created": 0, "chunks_indexed": 0, "embeddings_generated": 0, "errors": 1}

        try:
            # Step 1: Chunk the document
            chunks = self.chunker.chunk_document(
                title=document_data.get("title", ""),
                summary=document_data.get("summary", ""),
                full_text=document_data.get("raw_text", ""),
                document_id=document_id,
                db_id=db_id,
                sections=document_data.get("sections"),
            )

            if not chunks:
                logger.warning(f"No chunks created for document {document_id}")
                return {"chunks_created": 0, "chunks_indexed": 0, "embeddings_generated": 0, "errors": 0}

            logger.info(f"Created {len(chunks)} chunks for document {document_id}")

            # Step 2: Generate embeddings
            chunk_texts = [chunk.text for chunk in chunks]
            embeddings = await self.embeddings_client.embed_passages(texts=chunk_texts, batch_size=50)

            if len(embeddings) != len(chunks):
                logger.error(f"Embedding count mismatch: {len(embeddings)} != {len(chunks)}")
                return {"chunks_created": len(chunks), "chunks_indexed": 0, "embeddings_generated": len(embeddings), "errors": 1}

            # Step 3: Prepare and index chunks
            chunks_with_embeddings = []
            for chunk, embedding in zip(chunks, embeddings):
                chunk_data = {
                    "document_id": chunk.document_id,
                    "db_id": chunk.db_id,
                    "chunk_index": chunk.metadata.chunk_index,
                    "chunk_text": chunk.text,
                    "chunk_word_count": chunk.metadata.word_count,
                    "start_char": chunk.metadata.start_char,
                    "end_char": chunk.metadata.end_char,
                    "section_title": chunk.metadata.section_title,
                    "embedding_model": "jina-embeddings-v3",
                    # Denormalized document metadata
                    "title": document_data.get("title", ""),
                    "document_type": document_data.get("document_type", ""),
                    "jurisdiction": document_data.get("jurisdiction", ""),
                    "court": document_data.get("court", ""),
                    "date_filed": document_data.get("date_filed"),
                    "citations": document_data.get("citations", []),
                    "summary": document_data.get("summary", ""),
                    "source_url": document_data.get("source_url", ""),
                }
                chunks_with_embeddings.append({"chunk_data": chunk_data, "embedding": embedding})

            results = self.opensearch_client.bulk_index_chunks(chunks_with_embeddings)
            logger.info(f"Indexed document {document_id}: {results['success']} chunks successful")

            return {
                "chunks_created": len(chunks),
                "chunks_indexed": results["success"],
                "embeddings_generated": len(embeddings),
                "errors": results["failed"],
            }

        except Exception as e:
            logger.error(f"Error indexing document {document_id}: {e}")
            return {"chunks_created": 0, "chunks_indexed": 0, "embeddings_generated": 0, "errors": 1}

    async def index_documents_batch(self, documents: List[Dict], replace_existing: bool = False) -> Dict[str, int]:
        """Index multiple documents in batch."""
        total_stats = {
            "documents_processed": 0,
            "total_chunks_created": 0,
            "total_chunks_indexed": 0,
            "total_embeddings_generated": 0,
            "total_errors": 0,
        }

        for doc in documents:
            document_id = doc.get("document_id")

            if replace_existing and document_id:
                self.opensearch_client.delete_document_chunks(document_id)

            stats = await self.index_document(doc)

            total_stats["documents_processed"] += 1
            total_stats["total_chunks_created"] += stats["chunks_created"]
            total_stats["total_chunks_indexed"] += stats["chunks_indexed"]
            total_stats["total_embeddings_generated"] += stats["embeddings_generated"]
            total_stats["total_errors"] += stats["errors"]

        logger.info(
            f"Batch indexing complete: {total_stats['documents_processed']} documents, "
            f"{total_stats['total_chunks_indexed']} chunks indexed"
        )
        return total_stats

    async def reindex_document(self, document_id: str, document_data: Dict) -> Dict[str, int]:
        """Reindex a document by deleting old chunks and creating new ones."""
        self.opensearch_client.delete_document_chunks(document_id)
        return await self.index_document(document_data)
