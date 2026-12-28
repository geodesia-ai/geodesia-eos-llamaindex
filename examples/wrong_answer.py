"""A wrong answer, checked and corrected. EOS_URL, EOS_API_KEY: your EOS. OPENAI_BASE_URL, OPENAI_API_KEY, MODEL: any OpenAI-compatible chat model, which writes the correction."""
import os

from llama_index.core import Document
from llama_index.llms.openai_like import OpenAILike

from llama_index.postprocessor.geodesia_eos import GeodesiaEOS

docs = [Document(text="X200 pump, manual\nThe warranty lasts 24 months from delivery. The maximum working pressure is 9 bar.", metadata={"title": "X200 manual"}),
        Document(text="X300 pump, manual\nThe warranty lasts 60 months from delivery. The maximum working pressure is 12 bar.", metadata={"title": "X300 manual"})]
llm = OpenAILike(model=os.environ["MODEL"], api_base=os.environ["OPENAI_BASE_URL"], api_key=os.environ["OPENAI_API_KEY"], is_chat_model=True, temperature=0)

question = "How long does the warranty of the X200 pump last, and what is its maximum working pressure?"
answer = "The warranty of the X200 pump lasts 60 months. Its maximum working pressure is 9 bar."          # the first figure is wrong

result = GeodesiaEOS().verify(question, answer, docs, rewrite=lambda prompt: llm.complete(prompt).text)
print(result["output"])
