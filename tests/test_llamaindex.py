"""Query engine, postprocessor, evaluator and tools, with a fake EOS and a fake model."""
import asyncio

import pytest
from fake_eos import KEY
from llama_index.core import SummaryIndex
from llama_index.core.evaluation import BatchEvalRunner
from llama_index.core.llms import CompletionResponse, CustomLLM, LLMMetadata
from llama_index.core.schema import MetadataMode
from test_common import D, F, Q, T

from llama_index.postprocessor.geodesia_eos import EOSContextPostprocessor, EOSEvaluator, EOSQueryEngine, eos_tools


class Model(CustomLLM):
    replies: list
    prompts: list = []
    @property
    def metadata(self): return LLMMetadata()
    def complete(self, prompt, **k): self.prompts.append(prompt); return CompletionResponse(text=self.replies.pop(0))
    def stream_complete(self, prompt, **k):
        t = ""
        for w in self.replies.pop(0).split(" "): t += w + " "; yield CompletionResponse(text=t, delta=w + " ")


class Slow(Model):
    async def acomplete(self, prompt, **k): return await asyncio.to_thread(self.complete, prompt)


def engine(eos, *replies, llm=None, streaming=False, post=()):
    m = Model(replies=list(replies)); e = SummaryIndex.from_documents(D).as_query_engine(llm=m, streaming=streaming, node_postprocessors=list(post)); return EOSQueryEngine(e, eos, llm), m


def test_query_engine(eos):
    r = engine(eos, T)[0].query(Q); v = r.metadata["eos"]; assert v["deliverable"] and r.response.startswith(T) and "**With EOS**" in r.response and len(r.source_nodes) == 1
    r = engine(eos, F)[0].query(Q); assert r.metadata["eos"]["action"] == "REGENERATE" and F not in r.response.split("\n---\n")[0]
    r = engine(eos, F, llm=Model(replies=[T]))[0].query(Q); assert r.metadata["eos"]["rewritten"] == [F] and r.metadata["eos"]["deliverable"]
    r = engine(eos, F, streaming=True)[0].query(Q); assert not r.metadata["eos"]["deliverable"] and F not in str(r).split("\n---\n")[0]


async def test_query_engine_async(eos):
    for streaming in (False, True):
        r = await engine(eos, F, llm=Model(replies=[T]), streaming=streaming)[0].aquery(Q); assert r.metadata["eos"]["rewritten"] == [F] and r.metadata["eos"]["deliverable"]


def test_nothing_found(eos):
    e = SummaryIndex([]).as_query_engine(llm=Model(replies=[])); r = EOSQueryEngine(e, eos).query(Q); assert r.metadata["eos"]["action"] == "NOT_VERIFIED" and "not verified" in r.response


def test_postprocessor(eos, fake):
    p = EOSContextPostprocessor(eos=eos); assert KEY not in repr(p) + str(p.to_dict())
    e, m = engine(eos, T, post=[p]); r = e.query(Q); assert r.metadata["eos_context"]["enough"] and len(r.source_nodes) == 1 and "eos_context" not in m.prompts[0]
    fake.enough = False; e, m = engine(eos, T, post=[p]); r = e.query(Q)
    assert r.metadata["eos_context"]["missing"] == ["the price"] and len(r.source_nodes) == 2 and "The price is 5 euro." in m.prompts[0] and "added_by" not in m.prompts[0]
    assert [d["source"]["id"] for d in fake.bodies("/v2/evaluate")[-1]["documents"]] == ["docs/leaflet.pdf", "prices.pdf"]
    nodes = SummaryIndex.from_documents(D).as_retriever().retrieve(Q); out = p.postprocess_nodes(nodes, query_str=Q); assert "eos_context" not in nodes[0].node.metadata and "eos_context" in out[0].node.metadata and "eos_context" not in out[0].node.get_content(MetadataMode.LLM)
    with pytest.raises(ValueError): p.postprocess_nodes(nodes)


async def test_evaluator(eos):
    e = EOSEvaluator(eos); C = [D[0].text]
    r = await e.aevaluate(query=Q, response=T, contexts=C); assert r.passing and r.score == 1 and "✅" in r.feedback and not r.invalid_result
    r = await e.aevaluate(query=Q, response=F, contexts=C); assert r.passing is False and r.score == 0 and "🔴" in r.feedback
    r = await e.aevaluate(query=Q, response=T, contexts=[]); assert r.passing is False and r.invalid_result and r.score is None
    r = await EOSEvaluator(eos.with_options(eos=False)).aevaluate(query=Q, response=T, contexts=C); assert not r.passing and r.invalid_result and "nobody checked" in r.invalid_reason
    b = await BatchEvalRunner({"eos": e}, workers=2).aevaluate_response_strs([Q, Q], [T, F], [C, C]); assert [x.passing for x in b["eos"]] == [True, False]


def test_evaluator_sync(eos, fake):
    r = engine(eos.with_options(eos=False, show_report=False), T)[0].query(Q); x = EOSEvaluator(eos).evaluate_response(Q, r); assert x.passing and fake.bodies("/v2/evaluate")[-1]["documents"][0]["title"] == "Leaflet"


async def test_tools(eos, fake):
    t = {x.metadata.name: x for x in eos_tools(eos)}; P = [{"text": D[0].text, "title": "Leaflet"}]
    assert "load_documents" not in t and "load_documents" in [x.metadata.name for x in eos_tools(eos, load=True)]
    o = t["verify_answer"].call(question=Q, answer=F, documents=P); assert o.raw_output["action"] == "REGENERATE" and "🔴" in o.content
    assert "deliverable" not in o.content and "enough" in (await t["check_context"].acall(question=Q, documents=P)).content
    assert "ready" in t["eos_status"].call().content and "intact yes" in t["memory_and_receipts"].call(what="receipt", evaluation_id="ev_1").content and "Better" in t["correct_prompt"].call(prompt_template="[[CONTEXT]]", documents=P, answer=F).content
    fake.enough = False; assert "5 euro" in t["check_context"].call(question=Q, documents=P).content
    assert "Do not use, off topic: Parking" in t["check_context"].call(question=Q, documents=[*P, {"text": "Visitor parking is behind.", "title": "Parking"}]).content


async def test_many_at_once(eos):
    """More answers at once than the common threads of asyncio, with a model that has no async code: nobody waits for ever."""
    V = await asyncio.wait_for(asyncio.gather(*(engine(eos, F, llm=Slow(replies=[T]))[0].aquery(Q) for _ in range(60))), 60); assert all(v.metadata["eos"]["deliverable"] for v in V)
