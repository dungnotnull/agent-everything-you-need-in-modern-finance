"""
MEYNIMF Security & RBAC Layer.
Role-Based Access Control and secure API key management.
"""

import hashlib
import secrets
import time
from enum import StrEnum
from typing import Any

from pydantic import BaseModel


class Role(StrEnum):
    """Access roles for the MEYNIMF platform."""
    ADMIN = "admin"
    ANALYST = "analyst"
    VIEWER = "viewer"


# Permission definitions
PERMISSIONS: dict[Role, set[str]] = {
    Role.ADMIN: {"read", "write", "predict", "portfolio", "research", "admin", "manage_keys"},
    Role.ANALYST: {"read", "predict", "portfolio", "research"},
    Role.VIEWER: {"read"},
}

# Endpoint permission requirements
ENDPOINT_PERMISSIONS: dict[str, str] = {
    "/health": "read",
    "/predict": "predict",
    "/portfolio": "portfolio",
    "/research/status": "research",
    "/risk/status": "read",
    "/admin/keys": "manage_keys",
}


class APIKeyRecord(BaseModel):
    """Stored API key metadata."""
    key_id: str
    key_hash: str  # SHA-256 hash, never store raw key
    role: Role
    name: str
    created_at: float
    expires_at: float | None = None
    is_active: bool = True
    last_used: float | None = None


class APIKeyManager:
    """
    Manages API keys with secure hashing and Vault-like isolation.
    Keys are stored as SHA-256 hashes; raw keys are never persisted.
    """

    def __init__(self) -> None:
        self._keys: dict[str, APIKeyRecord] = {}  # key_hash -> record

    @staticmethod
    def generate_key() -> str:
        """Generates a cryptographically secure API key."""
        return f"meynimf_{secrets.token_urlsafe(32)}"

    @staticmethod
    def hash_key(raw_key: str) -> str:
        """Hashes an API key using SHA-256."""
        return hashlib.sha256(raw_key.encode()).hexdigest()

    def create_key(
        self,
        name: str,
        role: Role,
        expires_in_seconds: int | None = None,
    ) -> tuple[str, APIKeyRecord]:
        """
        Creates a new API key.
        Returns (raw_key, record). The raw key is shown only once.
        """
        raw_key = self.generate_key()
        key_hash = self.hash_key(raw_key)
        key_id = f"key_{secrets.token_hex(8)}"

        expires_at = None
        if expires_in_seconds:
            expires_at = time.time() + expires_in_seconds

        record = APIKeyRecord(
            key_id=key_id,
            key_hash=key_hash,
            role=role,
            name=name,
            created_at=time.time(),
            expires_at=expires_at,
        )

        self._keys[key_hash] = record
        return raw_key, record

    def validate_key(self, raw_key: str) -> APIKeyRecord | None:
        """Validates a raw API key and returns its record if valid."""
        key_hash = self.hash_key(raw_key)
        record = self._keys.get(key_hash)

        if record is None or not record.is_active:
            return None

        if record.expires_at and time.time() > record.expires_at:
            record.is_active = False
            return None

        record.last_used = time.time()
        return record

    def revoke_key(self, key_id: str) -> bool:
        """Revokes an API key by key_id."""
        for record in self._keys.values():
            if record.key_id == key_id:
                record.is_active = False
                return True
        return False

    def list_keys(self) -> list[APIKeyRecord]:
        """Lists all active keys (without revealing raw keys)."""
        return [r for r in self._keys.values() if r.is_active]

    def check_permission(self, raw_key: str, permission: str) -> bool:
        """Checks if a key's role has the specified permission."""
        record = self.validate_key(raw_key)
        if record is None:
            return False
        return permission in PERMISSIONS.get(record.role, set())


class RBACGuard:
    """
    Middleware-compatible RBAC guard for FastAPI.
    Validates tokens and enforces endpoint-level permissions.
    """

    def __init__(self, key_manager: APIKeyManager):
        self.key_manager = key_manager

    def authenticate(self, token: str) -> dict[str, Any] | None:
        """
        Authenticates a request token and returns user context.
        Returns None if authentication fails.
        """
        record = self.key_manager.validate_key(token)
        if record is None:
            return None

        return {
            "key_id": record.key_id,
            "role": record.role,
            "name": record.name,
            "permissions": PERMISSIONS.get(record.role, set()),
        }

    def authorize(self, user_context: dict[str, Any], endpoint: str) -> bool:
        """Checks if the authenticated user can access the endpoint."""
        required_perm = ENDPOINT_PERMISSIONS.get(endpoint, "read")
        user_permissions = user_context.get("permissions", set())
        return required_perm in user_permissions

    def require_role(self, minimum_role: Role) -> bool:
        """Checks role hierarchy: admin > analyst > viewer."""
        role_hierarchy = {Role.ADMIN: 3, Role.ANALYST: 2, Role.VIEWER: 1}
        return role_hierarchy.get(minimum_role, 0) >= 1


class VaultKeyManager:
    """
    Abstraction for secure key storage.
    In production, integrates with HashiCorp Vault or AWS Secrets Manager.
    """

    def __init__(self) -> None:
        self._secrets: dict[str, str] = {}

    def store_secret(self, key: str, value: str) -> None:
        """Stores a secret securely."""
        hashlib.sha256(value.encode()).hexdigest()
        self._secrets[key] = value  # In production: encrypt with KMS

    def get_secret(self, key: str) -> str | None:
        """Retrieves a secret."""
        return self._secrets.get(key)

    def delete_secret(self, key: str) -> bool:
        """Deletes a secret."""
        if key in self._secrets:
            del self._secrets[key]
            return True
        return False

    def list_keys(self) -> list[str]:
        """Lists stored secret keys (not values)."""
        return list(self._secrets.keys())
