"""
Storage layer for the training API.

This module provides storage abstractions for futures, metadata, and session management.
"""
from .futures import FuturesStorage
from .sample_futures import SampleFutureStore

__all__ = ["FuturesStorage", "SampleFutureStore"]