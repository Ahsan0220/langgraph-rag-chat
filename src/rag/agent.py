import glob
import operator
import os
from typing import Annotated, Literal

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.messages import AnyMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict

DOCS_DIR = "sample_docs"
INDEX_DIR = "faiss_index"
EMBEDDING_MODEL = "models/gemini-embedding-001"
LLM_MODEL = "openai/gpt-oss-20b"

SYSTEM_PROMPT = (
    "You are a helpful assistant that can use tools to answer questions "
    "about AI/ML concepts, LangGraph, RAG, embeddings, transformers, and related topics. "
    "Use the search_docs tool to search the knowledge base for those topics."
)


def _load_and_split(docs_dir: str) -> list[Document]:
    chunks: list[Document] = []
    for path in glob.glob(os.path.join(docs_dir, "*.txt")):
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
        source = os.path.basename(path)
        paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
        current = ""
        for para in paragraphs:
            if len(current) + len(para) + 2 <= 500:
                current = (current + "\n" + para).strip()
            else:
                if current:
                    chunks.append(Document(page_content=current, metadata={"source": source}))
                current = para
        if current:
            chunks.append(Document(page_content=current, metadata={"source": source}))
    return chunks


def get_embeddings() -> GoogleGenerativeAIEmbeddings:
    return GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)


def get_vectorstore() -> FAISS:
    embeddings = get_embeddings()
    index_path = os.path.join(INDEX_DIR, "index.faiss")
    if os.path.exists(index_path):
        return FAISS.load_local(
            INDEX_DIR, embeddings, allow_dangerous_deserialization=True
        )
    chunks = _load_and_split(DOCS_DIR)
    if not chunks:
        raise FileNotFoundError(f"No .txt files found in {DOCS_DIR}/")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(INDEX_DIR)
    return vectorstore


def build_agent(vectorstore: FAISS | None = None):
    vs = vectorstore or get_vectorstore()

    @tool
    def add(a: int, b: int) -> int:
        """Adds a and b."""
        return a + b

    @tool
    def multiply(a: int, b: int) -> int:
        """Multiplies a and b."""
        return a * b

    @tool
    def divide(a: int, b: int) -> float:
        """Divides a by b."""
        return a / b

    @tool
    def search_docs(query: str) -> str:
        """Search the knowledge base for information about AI/ML concepts,
        LangGraph, RAG, embeddings, transformers, and related topics."""
        docs = vs.as_retriever(search_kwargs={"k": 3}).invoke(query)
        return "\n\n---\n\n".join(doc.page_content for doc in docs)

    tools = [add, multiply, divide, search_docs]
    tools_by_name = {t.name: t for t in tools}

    model = ChatGroq(model=LLM_MODEL, temperature=0)
    model_with_tools = model.bind_tools(tools)

    class MessagesState(TypedDict):
        messages: Annotated[list[AnyMessage], operator.add]
        llm_calls: int

    def llm_call(state: MessagesState) -> dict:
        response = model_with_tools.invoke(
            [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
        )
        return {
            "messages": [response],
            "llm_calls": state.get("llm_calls", 0) + 1,
        }

    def tool_node(state: MessagesState) -> dict:
        result = []
        for tool_call in state["messages"][-1].tool_calls:
            t = tools_by_name[tool_call["name"]]
            observation = t.invoke(tool_call["args"])
            result.append(ToolMessage(content=str(observation), tool_call_id=tool_call["id"]))
        return {"messages": result}

    def should_continue(state: MessagesState) -> Literal["tool_node", "__end__"]:
        last = state["messages"][-1]
        if hasattr(last, "tool_calls") and last.tool_calls:
            return "tool_node"
        return END

    agent_builder = StateGraph(MessagesState)
    agent_builder.add_node("llm_call", llm_call)
    agent_builder.add_node("tool_node", tool_node)
    agent_builder.add_edge(START, "llm_call")
    agent_builder.add_conditional_edges("llm_call", should_continue, ["tool_node", END])
    agent_builder.add_edge("tool_node", "llm_call")
    return agent_builder.compile()
