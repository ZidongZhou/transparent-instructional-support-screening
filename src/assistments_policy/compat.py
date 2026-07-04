"""Compatibility exports for historical entry scripts.

New code should import from the domain modules. This facade is intentionally
temporary and keeps the validated manuscript pipeline backward compatible.
"""

from ._legacy import *  # noqa: F401,F403
