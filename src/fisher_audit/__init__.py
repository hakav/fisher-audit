"""Audit the local effects of steering directions in causal language models."""

from .adapter import HFSuffixAdapter, PromptState
from .diagnostics import FisherAuditor, VectorAuditReport, audit_vector, prefix_token_split, quiet_wrap
from .verify import VerificationError, verify_adapter

__version__ = "0.1.0"
__all__ = [
    "HFSuffixAdapter", "PromptState", "FisherAuditor", "VectorAuditReport",
    "audit_vector", "quiet_wrap", "prefix_token_split", "verify_adapter", "VerificationError",
]
