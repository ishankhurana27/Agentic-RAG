from langgraph import Graph, Node
from langchain_ollama.llms import OllamaLLM
from pdf_utils import find_related_documents, DOCUMENT_VECTOR_DB
from duckduckgo_search import ddg

LANGUAGE_MODEL = OllamaLLM(model="deepseek-r1:1.5b")

PROMPT_TEMPLATE = """
You are an expert research assistant. Use the provided context to answer the query. 
If unsure, state that you don't know. Be concise and factual (max 3 sentences).

Query: {user_query} 
Context: {document_context} 
Answer:
"""

# Node 1: PDF Retriever
def pdf_retriever(user_query):
    docs = find_related_documents(user_query)
    if len(docs) == 0 or all(len(doc.page_content) < 50 for doc in docs):
        return None
    return docs

pdf_node = Node(func=pdf_retriever, name="PDF Retriever")

# Node 2: DuckDuckGo Search
def web_search(user_query):
    results = ddg(user_query, max_results=3)
    if results:
        return "\n".join([res['body'] for res in results if 'body' in res])
    return "No relevant web results found."

duck_node = Node(func=web_search, name="DuckDuckGo Search")

# Node 3: LLM Answer Generation
def agentic_answer(user_query, context_docs_or_webtext):
    if isinstance(context_docs_or_webtext, list):
        context_text = "\n\n".join([doc.page_content for doc in context_docs_or_webtext])
    else:
        context_text = context_docs_or_webtext
    return LANGUAGE_MODEL.invoke({"user_query": user_query, "document_context": context_text})

llm_node = Node(func=agentic_answer, name="LLM")

# Build Graph
rag_graph = Graph()
rag_graph.add_node(pdf_node)
rag_graph.add_node(duck_node)
rag_graph.add_node(llm_node)

# Connections
rag_graph.connect("PDF Retriever", "LLM")
rag_graph.connect("PDF Retriever", "DuckDuckGo Search", condition=lambda x: x is None)
rag_graph.connect("DuckDuckGo Search", "LLM")

def get_answer(user_query):
    return rag_graph.run(user_query)
