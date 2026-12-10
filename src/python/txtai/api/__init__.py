"""
API imports
"""

# Conditional import
try:
    import fastapi
except ImportError:
    fastapi = None

from .base import API
from .cluster import Cluster
from .extension import Extension
from .factory import APIFactory

if fastapi:
    from .authorization import Authorization
    from .application import app, start
    from .responses import *
    from .routers import *
    from .route import EncodingAPIRoute
