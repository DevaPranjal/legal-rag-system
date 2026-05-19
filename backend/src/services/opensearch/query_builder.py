"""OpenSearch query builder for legal document search."""

from typing import Dict, List, Optional


class QueryBuilder:
    """Build OpenSearch queries for legal document search."""

    @staticmethod
    def build_bm25_query(
        query: str,
        size: int = 10,
        from_: int = 0,
        jurisdiction: Optional[str] = None,
        court: Optional[str] = None,
        document_type: Optional[str] = None,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
        latest: bool = False,
    ) -> Dict:
        """Build a BM25 text search query with optional filters."""
        must = [
            {
                "multi_match": {
                    "query": query,
                    "fields": ["chunk_text^3", "title^2", "summary"],
                    "type": "best_fields",
                }
            }
        ]

        filters = QueryBuilder._build_filters(jurisdiction, court, document_type, date_from, date_to)

        body = {
            "size": size,
            "from": from_,
            "query": {
                "bool": {
                    "must": must,
                    "filter": filters,
                }
            },
        }

        if latest:
            body["sort"] = [{"date_filed": {"order": "desc"}}]

        return body

    @staticmethod
    def build_vector_query(
        query_embedding: List[float],
        size: int = 10,
        jurisdiction: Optional[str] = None,
        court: Optional[str] = None,
        document_type: Optional[str] = None,
    ) -> Dict:
        """Build a pure vector similarity search query."""
        filters = QueryBuilder._build_filters(jurisdiction, court, document_type)

        body = {
            "size": size,
            "query": {
                "knn": {
                    "embedding": {
                        "vector": query_embedding,
                        "k": size,
                    }
                }
            },
        }

        if filters:
            body["query"] = {
                "bool": {
                    "must": [{"knn": {"embedding": {"vector": query_embedding, "k": size}}}],
                    "filter": filters,
                }
            }

        return body

    @staticmethod
    def build_hybrid_query(
        query: str,
        query_embedding: List[float],
        size: int = 10,
        jurisdiction: Optional[str] = None,
        court: Optional[str] = None,
        document_type: Optional[str] = None,
        min_score: float = 0.0,
    ) -> Dict:
        """Build a hybrid query combining BM25 and vector search."""
        filters = QueryBuilder._build_filters(jurisdiction, court, document_type)

        body = {
            "size": size,
            "query": {
                "hybrid": {
                    "queries": [
                        {
                            "multi_match": {
                                "query": query,
                                "fields": ["chunk_text^3", "title^2", "summary"],
                                "type": "best_fields",
                            }
                        },
                        {
                            "knn": {
                                "embedding": {
                                    "vector": query_embedding,
                                    "k": size,
                                }
                            }
                        },
                    ]
                }
            },
        }

        if filters:
            body["query"]["hybrid"]["filter"] = {"bool": {"filter": filters}}

        if min_score > 0:
            body["min_score"] = min_score

        return body

    @staticmethod
    def _build_filters(
        jurisdiction: Optional[str] = None,
        court: Optional[str] = None,
        document_type: Optional[str] = None,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
    ) -> List[Dict]:
        """Build filter clauses for legal document queries."""
        filters = []

        if jurisdiction:
            filters.append({"term": {"jurisdiction": jurisdiction}})
        if court:
            filters.append({"term": {"court": court}})
        if document_type:
            filters.append({"term": {"document_type": document_type}})
        if date_from or date_to:
            date_range: Dict = {"range": {"date_filed": {}}}
            if date_from:
                date_range["range"]["date_filed"]["gte"] = date_from
            if date_to:
                date_range["range"]["date_filed"]["lte"] = date_to
            filters.append(date_range)

        return filters
