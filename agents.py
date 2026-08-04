from typing import TypedDict
from langgraph.graph import StateGraph, END
from langchain_ollama import OllamaLLM
from db import get_retriever

retriever = get_retriever()
llm = OllamaLLM(model="llama3")

class GraphState(TypedDict):
    query: str
    research: str
    report: str
    final: str

def researcher_node(state: GraphState):
    docs = retriever.invoke(state["query"])
    context = "\n\n".join([doc.page_content for doc in docs])
    return {"research": context}

def writer_node(state: GraphState):
    prompt = f"""
    Use ONLY the following facts to write a professional report.

    Facts:
    {state['research']}

    Report:
    """
    response = llm.invoke(prompt)
    return {"report": response}

def editor_node(state: GraphState):
    prompt = f"""
    Check the report for hallucinations.
    Remove anything not supported by the facts.

    Facts:
    {state['research']}

    Report:
    {state['report']}

    Final Answer:
    """
    response = llm.invoke(prompt)
    return {"final": response}

def build_graph():
    graph = StateGraph(GraphState)

    graph.add_node("researcher", researcher_node)
    graph.add_node("writer", writer_node)
    graph.add_node("editor", editor_node)

    graph.set_entry_point("researcher")

    graph.add_edge("researcher", "writer")
    graph.add_edge("writer", "editor")
    graph.add_edge("editor", END)

    return graph.compile()