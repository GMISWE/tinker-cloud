"""
Authentication utilities for the training API.

This module provides API key verification and authentication helpers.
"""
import hmac
import logging
from typing import AbstractSet, Optional

from fastapi import HTTPException
from starlette.datastructures import Headers

from ..config import AuthConfig

logger = logging.getLogger(__name__)


def key_matches(provided: str, keys: AbstractSet[str]) -> bool:
    """Whether `provided` is one of `keys`. Every configured key is compared, with no early return on a match,
    and each comparison (`hmac.compare_digest`) does not stop at the first byte that differs."""
    matched = False
    for key in keys:
        matched |= hmac.compare_digest(provided.encode(), key.encode())
    return matched


class APIKeyAuth:
    """
    API key authentication manager.

    Handles API key verification with support for multiple keys
    and optional authentication bypass for development.
    """

    def __init__(self, config: AuthConfig):
        """
        Initialize API key authentication.

        Args:
            config: The auth settings; the valid keys are config.parsed_keys()
        """
        self.enabled = config.enabled
        self.header_name = config.api_key_header
        keys, _ = config.parsed_keys()
        self.valid_keys = set(keys or ())

        if not self.valid_keys and self.enabled:
            logger.warning("No API keys configured but authentication is enabled")

    def verify(self, provided_key: Optional[str] = None) -> None:
        """
        Verify the provided API key.

        Args:
            provided_key: The API key to verify

        Raises:
            HTTPException: If authentication fails
        """
        if self.is_valid(provided_key):
            # Success - log at debug level only
            logger.debug("API key validated successfully")
            return

        if not provided_key:
            logger.warning("API key not provided in request")
            raise HTTPException(
                status_code=401,
                detail=f"Missing API key (provide via {self.header_name} header)"
            )

        logger.warning("Invalid API key provided")   # no part of it: a mistyped key is mostly a real one
        raise HTTPException(
            status_code=401,
            detail="Invalid API key"
        )

    def key_in(self, headers: Headers) -> Optional[str]:
        """The key a request carries: its `api_key_header` header, the name matched in any case."""
        return headers.get(self.header_name)

    def is_valid(self, provided_key: Optional[str]) -> bool:
        """The decision verify() makes, as a boolean that logs nothing (for routes that also serve keyless callers)."""
        return not self.enabled or (bool(provided_key) and key_matches(provided_key, self.valid_keys))
