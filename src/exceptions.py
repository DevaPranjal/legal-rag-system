"""Custom exceptions for the Legal RAG System."""


class LegalRAGException(Exception):
    """Base exception for Legal RAG System."""
    pass


# Legal API Exceptions
class LegalAPIException(LegalRAGException):
    """Exception raised for legal data source API errors."""
    pass


class LegalAPITimeoutError(LegalAPIException):
    """Exception raised when legal API request times out."""
    pass


class LegalParseError(LegalRAGException):
    """Exception raised when parsing legal API response fails."""
    pass


# Document Processing Exceptions
class DocumentParseError(LegalRAGException):
    """Exception raised when document parsing fails."""
    pass


class PDFDownloadException(LegalRAGException):
    """Exception raised when PDF download fails."""
    pass


class PDFDownloadTimeoutError(PDFDownloadException):
    """Exception raised when PDF download times out."""
    pass


# Search Exceptions
class SearchException(LegalRAGException):
    """Exception raised for search-related errors."""
    pass


class IndexingException(LegalRAGException):
    """Exception raised for indexing-related errors."""
    pass


# LLM Exceptions
class LLMException(LegalRAGException):
    """Exception raised for LLM-related errors."""
    pass


class LLMTimeoutError(LLMException):
    """Exception raised when LLM request times out."""
    pass


# Cache Exceptions
class CacheException(LegalRAGException):
    """Exception raised for cache-related errors."""
    pass
