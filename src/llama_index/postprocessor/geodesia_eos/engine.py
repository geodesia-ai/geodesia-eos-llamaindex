"""The query engine that verifies, the postprocessor that checks the context, the evaluator."""
from typing import Any, List, Optional

from llama_index.core.base.base_query_engine import BaseQueryEngine
from llama_index.core.base.response.schema import AsyncStreamingResponse, Response, StreamingResponse
from llama_index.core.bridge.pydantic import Field
from llama_index.core.evaluation import BaseEvaluator, EvaluationResult
from llama_index.core.postprocessor.types import BaseNodePostprocessor
from llama_index.core.schema import NodeWithScore, QueryBundle

from .eos import GeodesiaEOS, arewriter, rewriter


class EOSQueryEngine(BaseQueryEngine):
    """Your query engine, with every answer verified against its source_nodes before it is returned.
    The response text is the text to show; the full result is in response.metadata["eos"].
    With llm (your model) the sentences that do not hold are rewritten once and checked again."""

    def __init__(self, query_engine: BaseQueryEngine, eos: GeodesiaEOS, llm: Any = None) -> None:
        super().__init__(getattr(query_engine, "callback_manager", None)); self._engine, self._eos, self._llm = query_engine, eos, llm

    def _get_prompt_modules(self): return {"query_engine": self._engine}

    def retrieve(self, query_bundle: QueryBundle) -> List[NodeWithScore]: return self._engine.retrieve(query_bundle)

    def _closed(self, r, v):
        context = next((n.node.metadata["eos_context"] for n in r.source_nodes if "eos_context" in n.node.metadata), None)
        return Response(response=v["output"], source_nodes=r.source_nodes, metadata={**(r.metadata or {}), "eos": v, **({"eos_context": context} if context else {})})

    def _query(self, query_bundle: QueryBundle):
        r = self._engine.query(query_bundle)
        if isinstance(r, StreamingResponse): r = r.get_response()                    # the draft is read to the end: nobody has checked it yet
        return self._closed(r, self._eos.verify(query_bundle.query_str, _text(r), r.source_nodes, rewrite=rewriter(self._llm)))

    async def _aquery(self, query_bundle: QueryBundle):
        r = await self._engine.aquery(query_bundle)
        if isinstance(r, AsyncStreamingResponse): r = await r.get_response()
        elif isinstance(r, StreamingResponse): r = r.get_response()
        return self._closed(r, await self._eos.averify(query_bundle.query_str, _text(r), r.source_nodes, rewrite=arewriter(self._llm)))


def _text(r): return str(r) if r.response is not None else ""


class EOSContextPostprocessor(BaseNodePostprocessor):
    """Checks the context before the answer: are the nodes enough, what is missing, hidden instructions.
    Takes out the nodes that are repeated or carry hidden instructions; when they are not enough it adds passages from the EOS graph. Put it last in node_postprocessors.
    The result is in metadata["eos_context"] of the first node (the model does not see it) and, with EOSQueryEngine, in response.metadata["eos_context"]."""

    eos: Any = Field(exclude=True, description="GeodesiaEOS")
    searches: bool = Field(default=False, description="Also the new searches that EOS suggests when the nodes are not enough. Slower.")

    @classmethod
    def class_name(cls) -> str: return "EOSContextPostprocessor"

    def _postprocess_nodes(self, nodes: List[NodeWithScore], query_bundle: Optional[QueryBundle] = None) -> List[NodeWithScore]:
        if query_bundle is None: raise ValueError("the context check needs the question")
        r = self.eos.check_context(query_bundle.query_str, nodes, searches=self.searches); out = r.pop("documents")
        if out:                                                                      # on a copy: your index keeps its nodes as they are
            n = out[0].node; hide = lambda keys: [*keys, "eos_context"]
            out[0] = NodeWithScore(score=out[0].score, node=n.model_copy(update={"metadata": {**n.metadata, "eos_context": r}, "excluded_llm_metadata_keys": hide(n.excluded_llm_metadata_keys), "excluded_embed_metadata_keys": hide(n.excluded_embed_metadata_keys)}))
        return out


class EOSEvaluator(BaseEvaluator):
    """LlamaIndex evaluator: passing is True only when EOS accepts the whole answer without reserve, feedback is the report.
    When EOS gives no judgement the result is invalid (invalid_result), never passing."""

    def __init__(self, eos: GeodesiaEOS) -> None: self._eos = eos

    def _get_prompts(self): return {}

    def _update_prompts(self, prompts): pass

    async def aevaluate(self, query=None, response=None, contexts=None, **kwargs) -> EvaluationResult:
        v = await self._eos.averify(query or "", response or "", contexts); on = v["verified"]
        return EvaluationResult(query=query, response=response, contexts=[c if isinstance(c, str) else c.get_content() for c in contexts or []], passing=v["deliverable"], score=float(v["deliverable"]) if on else None,
                                feedback=v["report"], invalid_result=not on, invalid_reason=None if on else v["message"] or "EOS is off: nobody checked this answer.")

    def evaluate_response(self, query=None, response=None, **kwargs): return self.evaluate(query, _text(response) if response else None, response.source_nodes if response else None, **kwargs)      # the nodes, with their titles

    async def aevaluate_response(self, query=None, response=None, **kwargs): return await self.aevaluate(query, _text(response) if response else None, response.source_nodes if response else None, **kwargs)
