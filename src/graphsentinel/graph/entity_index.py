"""Dual-vocabulary inductive entity indexer for heterogeneous graphs.

Implements Architectural Decision A10 requirements:
- Separate namespaces for USER and HOST entities.
- Monotonically increasing, deterministic integer IDs.
- Deterministic chronological interning: entities are assigned sequential IDs
  strictly upon their first observation in time order.
- Rejection of shared unknown sink node: every newly encountered entity
  receives its own unique, deterministic ID.
- Dual-vocabulary semantics:
    - Frozen Training Vocabulary V_train: entities observed during Days 0-7.
    - Streaming Inductive Vocabulary V(t): newly interned entities at time t
      receive sequential IDs N_train + k and are tracked as novel_vs_training.
- Bidirectional mapping: string name <-> integer index.
"""

from __future__ import annotations

from typing import Any

from graphsentinel.graph.schema import NODE_HOST, NODE_TYPES, NODE_USER


class EntityNamespace:
    """Deterministic, monotonic string-to-integer namespace for a single entity type."""

    def __init__(self, name: str) -> None:
        self.name = name
        self._str_to_id: dict[str, int] = {}
        self._id_to_str: list[str] = []
        self._frozen_count: int | None = None

    def intern(self, entity: str) -> int:
        """Intern an entity string, assigning a new sequential ID if unseen."""
        existing = self._str_to_id.get(entity)
        if existing is not None:
            return existing

        new_id = len(self._id_to_str)
        self._str_to_id[entity] = new_id
        self._id_to_str.append(entity)
        return new_id

    def lookup(self, entity: str) -> int | None:
        """Return the integer ID of an entity, or None if uninterned."""
        return self._str_to_id.get(entity)

    def get_name(self, entity_id: int) -> str:
        """Return the entity string for a given integer ID."""
        if 0 <= entity_id < len(self._id_to_str):
            return self._id_to_str[entity_id]
        raise IndexError(
            f"Entity ID {entity_id} out of bounds for namespace '{self.name}' "
            f"(size: {len(self._id_to_str)})"
        )

    def freeze(self) -> int:
        """Freeze the current vocabulary boundary (e.g. at end of training split).

        Returns the number of entities in the frozen vocabulary.
        """
        if self._frozen_count is None:
            self._frozen_count = len(self._id_to_str)
        return self._frozen_count

    @property
    def is_frozen(self) -> bool:
        """Whether the namespace has a frozen training vocabulary boundary."""
        return self._frozen_count is not None

    @property
    def frozen_count(self) -> int:
        """Number of entities present when the vocabulary was frozen."""
        return self._frozen_count if self._frozen_count is not None else len(self._id_to_str)

    def is_novel_vs_training(self, entity: str) -> bool:
        """Return True if entity was unseen prior to the frozen vocabulary boundary."""
        eid = self._str_to_id.get(entity)
        if eid is None:
            return True
        if self._frozen_count is not None:
            return eid >= self._frozen_count
        return False

    def __len__(self) -> int:
        return len(self._id_to_str)

    def __contains__(self, entity: str) -> bool:
        return entity in self._str_to_id

    def to_dict(self) -> dict[str, Any]:
        """Serialize namespace state."""
        return {
            "name": self.name,
            "entities": list(self._id_to_str),
            "frozen_count": self._frozen_count,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EntityNamespace:
        """Restore namespace state from dictionary."""
        ns = cls(data["name"])
        for entity in data["entities"]:
            ns.intern(entity)
        ns._frozen_count = data.get("frozen_count")
        return ns


class EntityIndexer:
    """Dual-vocabulary manager coordinating separate namespaces for USER and HOST entities."""

    def __init__(self) -> None:
        self.users = EntityNamespace(NODE_USER)
        self.hosts = EntityNamespace(NODE_HOST)

    def intern_user(self, user: str) -> int:
        """Intern a user entity, assigning a unique sequential integer ID."""
        return self.users.intern(user)

    def intern_host(self, host: str) -> int:
        """Intern a host entity, assigning a unique sequential integer ID."""
        return self.hosts.intern(host)

    def intern(self, entity_type: str, entity: str) -> int:
        """Intern an entity given its type ('user' or 'host')."""
        if entity_type == NODE_USER:
            return self.intern_user(entity)
        if entity_type == NODE_HOST:
            return self.intern_host(entity)
        raise ValueError(f"Unknown entity type '{entity_type}'. Expected one of {NODE_TYPES}")

    def lookup_user(self, user: str) -> int | None:
        """Return integer ID for user, or None if uninterned."""
        return self.users.lookup(user)

    def lookup_host(self, host: str) -> int | None:
        """Return integer ID for host, or None if uninterned."""
        return self.hosts.lookup(host)

    def lookup(self, entity_type: str, entity: str) -> int | None:
        """Return integer ID for entity given its type, or None if uninterned."""
        if entity_type == NODE_USER:
            return self.lookup_user(entity)
        if entity_type == NODE_HOST:
            return self.lookup_host(entity)
        raise ValueError(f"Unknown entity type '{entity_type}'. Expected one of {NODE_TYPES}")

    def get_user_name(self, user_id: int) -> str:
        """Return user string name for integer ID."""
        return self.users.get_name(user_id)

    def get_host_name(self, host_id: int) -> str:
        """Return host string name for integer ID."""
        return self.hosts.get_name(host_id)

    def freeze_training_vocabulary(self) -> tuple[int, int]:
        """Freeze vocabulary at end of training split (T1 = 691,200s).

        Returns:
            tuple of (frozen_user_count, frozen_host_count).
        """
        n_users = self.users.freeze()
        n_hosts = self.hosts.freeze()
        return (n_users, n_hosts)

    @property
    def is_frozen(self) -> bool:
        """Whether the training vocabulary is frozen."""
        return self.users.is_frozen and self.hosts.is_frozen

    @property
    def frozen_user_count(self) -> int:
        """Number of users in the frozen training vocabulary."""
        return self.users.frozen_count

    @property
    def frozen_host_count(self) -> int:
        """Number of hosts in the frozen training vocabulary."""
        return self.hosts.frozen_count

    def is_novel_user(self, user: str) -> bool:
        """Return True if user was absent from the frozen training vocabulary."""
        return self.users.is_novel_vs_training(user)

    def is_novel_host(self, host: str) -> bool:
        """Return True if host was absent from the frozen training vocabulary."""
        return self.hosts.is_novel_vs_training(host)

    @property
    def num_users(self) -> int:
        """Current total number of interned users."""
        return len(self.users)

    @property
    def num_hosts(self) -> int:
        """Current total number of interned hosts."""
        return len(self.hosts)

    def to_dict(self) -> dict[str, Any]:
        """Serialize indexer state."""
        return {
            "users": self.users.to_dict(),
            "hosts": self.hosts.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EntityIndexer:
        """Restore indexer from dictionary."""
        indexer = cls()
        indexer.users = EntityNamespace.from_dict(data["users"])
        indexer.hosts = EntityNamespace.from_dict(data["hosts"])
        return indexer
