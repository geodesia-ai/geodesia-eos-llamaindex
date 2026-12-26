"""Geodesia EOS for LlamaIndex: every sentence of an AI answer checked against your documents."""
from .engine import EOSContextPostprocessor, EOSEvaluator, EOSQueryEngine
from .eos import GeodesiaEOS
from .tools import eos_tools

__all__ = ["GeodesiaEOS", "EOSQueryEngine", "EOSContextPostprocessor", "EOSEvaluator", "eos_tools"]
