"""Optional LLM-assisted prose compiler and bounded CEGIS hypothesis proposer."""

from spec2sim.compiler.backend import (
    DEFAULT_GEMINI_MODEL,
    FixtureBackend,
    GeminiBackend,
    LLMCallError,
    LLMConfig,
    StructuredLLMBackend,
    resolve_model,
)
from spec2sim.compiler.clauses import split_markdown_clauses, verify_source_grounding
from spec2sim.compiler.prose import (
    CEGISResult,
    CEGISRound,
    CompileFailedError,
    HypothesisBatch,
    ProseCompileResult,
    compile_prose_to_spec,
    propose_and_verify_cegis,
)

__all__ = [
    "DEFAULT_GEMINI_MODEL",
    "CEGISResult",
    "CEGISRound",
    "CompileFailedError",
    "FixtureBackend",
    "GeminiBackend",
    "HypothesisBatch",
    "LLMCallError",
    "LLMConfig",
    "ProseCompileResult",
    "StructuredLLMBackend",
    "compile_prose_to_spec",
    "propose_and_verify_cegis",
    "resolve_model",
    "split_markdown_clauses",
    "verify_source_grounding",
]
