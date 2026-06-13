"""Memory store - agent state persistence."""

from typing import Any


class MemoryStore:
    """Simple in-memory store for agent state.

    In production, replace with Redis or Firestore
    for persistence across Cloud Run instances.
    """

    def __init__(self) -> None:
        """Initialize empty store."""
        self._store: dict[str, Any] = {}

    async def get(self, key: str) -> Any | None:
        """Get a value by key."""
        return self._store.get(key)

    async def set(self, key: str, value: Any, ttl: int | None = None) -> None:
        """Set a value by key.

        Args:
            key: Storage key.
            value: Value to store.
            ttl: Time-to-live in seconds (not implemented in memory store).
        """
        self._store[key] = value

    async def delete(self, key: str) -> None:
        """Delete a value by key."""
        self._store.pop(key, None)

    async def exists(self, key: str) -> bool:
        """Check if a key exists."""
        return key in self._store
