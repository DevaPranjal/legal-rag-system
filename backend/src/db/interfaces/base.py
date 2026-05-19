"""Base database interface."""

from abc import ABC, abstractmethod
from contextlib import contextmanager
from typing import Generator

from sqlalchemy.orm import Session


class BaseDatabase(ABC):
    """Abstract base class for database implementations."""

    @abstractmethod
    def get_session(self) -> Generator[Session, None, None]:
        """Get a database session."""
        pass

    @abstractmethod
    def teardown(self) -> None:
        """Clean up database resources."""
        pass

    @abstractmethod
    def health_check(self) -> bool:
        """Check database connectivity."""
        pass
