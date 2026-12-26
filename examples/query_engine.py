"""A query engine with EOS around it.
EOS_URL, EOS_API_KEY: your EOS. OPENAI_BASE_URL, OPENAI_API_KEY, MODEL: any OpenAI-compatible chat model. Needs llama-index-llms-openai-like."""
import os

from llama_index.core import Document, SummaryIndex
from llama_index.llms.openai_like import OpenAILike

from llama_index.postprocessor.geodesia_eos import EOSContextPostprocessor, EOSQueryEngine, GeodesiaEOS

docs = [Document(text="Knee replacement surgery\nThe recommended duration of treatment is 10 to 14 days.", metadata={"title": "Leaflet", "file_path": "leaflet.pdf"}),
        Document(text="Storage\nKeep the tablets below 30 °C, away from children.", metadata={"title": "Storage", "file_path": "storage.pdf"})]
llm = OpenAILike(model=os.environ["MODEL"], api_base=os.environ["OPENAI_BASE_URL"], api_key=os.environ["OPENAI_API_KEY"], is_chat_model=True, temperature=0)

eos = GeodesiaEOS(application="llamaindex-example")
print(eos.load_documents(docs)["text"])
engine = SummaryIndex.from_documents(docs).as_query_engine(llm=llm, node_postprocessors=[EOSContextPostprocessor(eos=eos)])     # use your own index
print(EOSQueryEngine(engine, eos, llm).query("How long is the treatment after knee replacement surgery?"))
