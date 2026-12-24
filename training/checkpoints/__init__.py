"""Checkpoint kinds (`kinds`), identity, location and records (`store`), and the cross-backend adapter interchange
format (`interchange`). Backends receive resolved directories and never parse a tinker:// URI themselves.

This file imports nothing: a backend's worker imports `interchange` in an environment without the state client that
`store` needs.
"""
