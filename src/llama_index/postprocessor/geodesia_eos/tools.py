"""The functions of EOS as tools for a LlamaIndex agent."""
from typing import List, Literal

from llama_index.core.bridge.pydantic import BaseModel, Field
from llama_index.core.tools import FunctionTool

from ._eos_client import REASONS


class Passage(BaseModel):
    text: str = Field(description="The passage, word for word")
    title: str = Field(default="", description="Title or file name of the document")


def eos_tools(eos, load=False):
    """The functions of EOS as tools for an agent. The full result is in raw_output of the ToolOutput.
    load=True adds load_documents: the model can then write into the EOS graph."""
    def rows(P): return [p if isinstance(p, dict) else p.model_dump() for p in P or []]
    def check_context(question: str, documents: List[Passage]) -> dict:
        """Call BEFORE writing an answer, with the question and the retrieved documents. Says whether the context is enough, which facts are missing, which new searches to run, whether documents contain hidden instructions, and which documents to leave out of the answer."""
        r = eos.check_context(question, rows(documents)); r["documents"] = [{"text": n.node.get_content(), "title": n.node.metadata.get("title", "")} for n in r["documents"][len(r["documents"]) - r["added_from_graph"]:]]; return r
    def context_text(r): return r["text"] + "".join(f"\n- Suggested search: {x}" for x in r["searches"][:4]) + "".join(f"\n- Do not use, {REASONS.get(d['reason'], d['reason'])}: {d['title'] or d['text'][:80]}" for d in r["removed"]) + "".join(f"\n\nFrom the graph, {d['title']}:\n{d['text']}" for d in r["documents"])
    def verify_answer(question: str, answer: str, documents: List[Passage]) -> dict:
        """Call AFTER writing an answer, with the question, the same documents and the answer word for word. Returns the text that can be given to the person and the outcome of each sentence. Never call an answer verified unless the action is ACCEPT without a flag."""
        return eos.verify(question, answer, rows(documents))
    def correct_prompt(prompt_template: str, documents: List[Passage], answer: str) -> dict:
        """Given the prompt template with [[CONTEXT]] exactly once, the documents and the wrong answer, returns a corrected prompt to generate again."""
        return eos.correct_prompt(prompt_template, rows(documents), answer)
    def memory_and_receipts(what: Literal["conflicts", "proposals", "history", "to_review", "receipt"], evaluation_id: str = "") -> dict:
        """Reads the EOS memory of the application (conflicts between sources, proposals, history, reviews to do) or the signed receipt of an evaluation, which needs evaluation_id."""
        return eos.receipt(evaluation_id) if what == "receipt" else eos.memory(what)
    def eos_status() -> dict:
        """Tells whether the EOS service is ready and which modules are on."""
        return eos.status()
    def load_documents(documents: List[Passage]) -> dict:
        """Loads documents into the EOS knowledge graph."""
        return eos.load_documents(rows(documents))
    text = lambda r: r["text"]
    T = [(check_context, context_text), (verify_answer, lambda v: v["output"]), (correct_prompt, lambda r: r["text"] if r["verified"] else "Not corrected: " + r["message"]), (memory_and_receipts, text), (eos_status, text), (load_documents, text)]
    return [FunctionTool.from_defaults(f, callback=c, description=f.__doc__) for f, c in T[:6 if load else 5]]
