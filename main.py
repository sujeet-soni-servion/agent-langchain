

import os
from fastapi import FastAPI
from pypdf import PdfReader
from pydantic import BaseModel
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings, ChatOllama


app = FastAPI(title="AI Agent")

store=Chroma(collection_name="document", persist_directory="chroma_db", 
             embedding_function=OllamaEmbeddings(model=os.getenv("EMBED_MODEL", "nomic-embed-text")))
SOURCES=[]

def get_model(name:str):
    return ChatOllama(model="llama3.2" if name == "ollama" else name, temperature=0)   # name: llama3.2 | gemma4


@app.post("/post")
def ingest():
    texts, metas=[], []
    for f in os.listdir("upload"):
        path=os.path.join("upload", f)
        pages=[p.extract_text() for p in PdfReader(path).pages] if f.endswith(".pdf") else [open(path, encoding="utf-8").read()]
        for n, text in enumerate(pages, 1):
            for line in (l.strip() for l in text.splitlines() if l.strip()):
                texts.append(line)
                metas.append({ "page": n, "source": f })
    store.add_texts(texts, metadatas=metas)
    return { "chunks": len(texts) }

@tool
def search_documents(query: str) -> str:
    """Search the company documents (HR policies). Use for any company fact. Input: a short search query."""
    docs = store.similarity_search(query=query, k=3)
    SOURCES.extend(f"{d.metadata['source']} (page {d.metadata['page']})" for d in docs)
    return "\n".join(f"{d.page_content} [{d.metadata["source"]} page {d.metadata["page"]}]" for d in docs) or "No records found"

def make_parse_tool(model):
    @tool
    def parse_requirements(text: str) -> str:
        """Break a complex or vague user request into a goal and sub-questions. Input: the user's text."""
        return model.invoke(f"Extract the goal and a list of sub-questions from this request:\n{text}").content
    return parse_requirements

class AskQuestion(BaseModel):
    question: str
    model: str = "llama3.2"

@app.post("/agent")
def run_agent(req: AskQuestion):
    SOURCES.clear()
    model=get_model(req.model)
    agent=create_agent(model, tools=[make_parse_tool(model), search_documents], 
                       system_prompt="You answer questions about company policy. Use parse_requirements for multi-part "
                                       "requests and search_documents for facts; never guess. Cite sources as (file, page). "
                                       "If the documents don't contain the answer, say so.")
    results=agent.invoke({ "messages": [{ "role": "user", "content": req.question}]})

    traces=[]
    for m in results["messages"]:
        if getattr(m, "tool_calls", None):
            traces += [{ "action": c["name"], "input": c["args"]} for c in m.tool_calls]
        elif m.type == "tool":
            traces[-1]["observation"] = m.content

    answer = results["messages"][-1].content
    if isinstance(answer, list):   # content blocks -> text
        answer = "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in answer)
    return {"trace": traces, "answer": answer or "No answer.", "sources": sorted(set(SOURCES))}


    


