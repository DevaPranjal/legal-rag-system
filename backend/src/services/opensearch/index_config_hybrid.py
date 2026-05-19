"""OpenSearch index configuration for hybrid legal document search."""

# Hybrid index mapping supporting BM25 text search + kNN vector search
LEGAL_DOCUMENTS_CHUNKS_MAPPING = {
    "settings": {
        "index": {
            "knn": True,
            "knn.algo_param.ef_search": 100,
            "number_of_shards": 1,
            "number_of_replicas": 0,
        },
        "analysis": {
            "analyzer": {
                "legal_analyzer": {
                    "type": "custom",
                    "tokenizer": "standard",
                    "filter": ["lowercase", "stop", "legal_synonyms"],
                },
            },
            "filter": {
                "legal_synonyms": {
                    "type": "synonym",
                    "synonyms": [
                        "plaintiff,petitioner,complainant",
                        "defendant,respondent",
                        "court,tribunal,bench",
                        "statute,law,act,legislation",
                        "ruling,decision,judgment,verdict",
                        "appeal,appellate",
                        "brief,memorandum",
                        "motion,petition,request",
                        "tort,wrong",
                        "liability,responsibility",
                        "damages,compensation,remedy",
                        "injunction,restraint",
                        "subpoena,summons",
                        "deposition,testimony",
                        "jurisdiction,authority",
                        "precedent,stare",
                        "amicus,friend",
                        "habeas,writ",
                    ],
                },
            },
        },
    },
    "mappings": {
        "properties": {
            # Chunk content
            "chunk_text": {
                "type": "text",
                "analyzer": "legal_analyzer",
                "fields": {
                    "raw": {"type": "keyword", "ignore_above": 32766},
                },
            },
            # Vector embedding for semantic search
            "embedding": {
                "type": "knn_vector",
                "dimension": 1024,
                "method": {
                    "name": "hnsw",
                    "space_type": "cosinesimil",
                    "engine": "nmslib",
                    "parameters": {
                        "ef_construction": 128,
                        "m": 24,
                    },
                },
            },
            # Chunk metadata
            "document_id": {"type": "keyword"},
            "db_id": {"type": "keyword"},
            "chunk_index": {"type": "integer"},
            "chunk_word_count": {"type": "integer"},
            "start_char": {"type": "integer"},
            "end_char": {"type": "integer"},
            "section_title": {"type": "keyword"},
            "embedding_model": {"type": "keyword"},
            # Denormalized document metadata
            "title": {
                "type": "text",
                "analyzer": "legal_analyzer",
                "fields": {"keyword": {"type": "keyword", "ignore_above": 512}},
            },
            "document_type": {"type": "keyword"},
            "jurisdiction": {"type": "keyword"},
            "court": {"type": "keyword"},
            "date_filed": {"type": "date", "format": "strict_date_optional_time||epoch_millis"},
            "citations": {"type": "keyword"},
            "summary": {"type": "text", "analyzer": "legal_analyzer"},
            "source_url": {"type": "keyword"},
        }
    },
}


# Hybrid search pipeline using Reciprocal Rank Fusion (RRF)
HYBRID_RRF_PIPELINE = {
    "description": "Hybrid search pipeline combining BM25 and kNN scores using RRF",
    "phase_results_processors": [
        {
            "normalization-processor": {
                "normalization": {"technique": "min_max"},
                "combination": {
                    "technique": "arithmetic_mean",
                    "parameters": {"weights": [0.4, 0.6]},
                },
            }
        }
    ],
}
