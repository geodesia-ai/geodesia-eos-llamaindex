# Compared with the Dify plugin

LlamaIndex is a library: there is no interface, so there are no pages, buttons or colours to match. What is the same: the functions, the names of the options, the outcomes, and the words, marks and order of the report. The report is made by the client shared by all the Python integrations and checked on fixed cases (`tests/golden.json`).

| Dify | Here | What is missing and why |
|---|---|---|
| Check the context | `check_context`, `EOSContextPostprocessor`, tool `check_context` | The system prompt of the model (`istruzioni`) is not sent |
| Clean the context | `check_context`, `EOSContextPostprocessor` | Same function as the check: the nodes are already clean |
| Verify the answer | `verify`, `EOSQueryEngine`, `EOSEvaluator`, tool `verify_answer` | The highlighted answer and the link to the panel: they need pages |
| Single rewrite with the host's model | `llm` of `EOSQueryEngine` | |
| Correct the prompt | `correct_prompt`, tool | |
| Memory and receipts (Conflicts, Proposals, History, Reviews to do, Signed receipt) | `memory`, `receipt`, tool `memory_and_receipts` | Read only. Proposals are approved in EOS or in the pages of the Dify plugin |
| EOS status | `status`, tool `eos_status` | |
| Load documents | `load_documents`, tool only with `load=True` | Not automatic: a library has no background work. Call it when your documents change |
| Tables and scans read from the original file | `originals` of `load_documents` | You give the files: a library does not know where they are |
| EOS – Epistemic Operating System | `eos`, option of `GeodesiaEOS` | |
| Think deeper | `think_deeper`, option of `GeodesiaEOS` | |
| Online check | `online_check`, option of `GeodesiaEOS` | |
| Evaluate as of (YYYY-MM-DD) | `as_of`, option of `GeodesiaEOS` | |
| Show the report | `show_report`, option of `GeodesiaEOS` | |
| EOS application name, EOS address, EOS key | `application`, `url`, `api_key`, option of `GeodesiaEOS` | |
| Branches on the action | Your code, on `response.metadata["eos"]["action"]` | |
| Round (`giro`) and case identifier (`caso`) | Not here: a query engine makes one round | EOS receives round 0, and 1 after the rewrite; no case identifier |
| Language (`lingua`) | English | The shared report exists only in English |
| Button in the chat | Change the option for one request | No chat |
| Pages: answer panel, Knowledge, Chat, Lab, Memory, Dashboard | | No interface |
