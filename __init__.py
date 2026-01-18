"""
UNIMIB AI Bot
AI-powered university application automation with intelligent form filling
"""

__version__ = "2.0.0"
__author__ = "UNIMIB Automation Team"

from .orchestrator import UnimibOrchestrator
from .data import ApplicantProfile, MockProfileGenerator
from .config import config

__all__ = [
    'UnimibOrchestrator',
    'ApplicantProfile', 
    'MockProfileGenerator',
    'config'
]

