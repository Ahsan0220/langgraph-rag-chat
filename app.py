import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "True"

from dotenv import load_dotenv

load_dotenv()

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from rag.agent import build_agent, get_vectorstore

st.set_page_config(page_title="RAG Chat", page_icon="💬", layout="centered")
st.title("RAG Chat")
st.caption("Ask about AI/ML, RAG, LangGraph — or do simple math.")

with st.sidebar:
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()


@st.cache_resource(show_spinner="Loading knowledge base and agent…")
def load_agent():
    vectorstore = get_vectorstore()
    return build_agent(vectorstore)


agent = load_agent()

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    if isinstance(msg, HumanMessage):
        with st.chat_message("user"):
            st.markdown(msg.content)
    elif isinstance(msg, AIMessage) and msg.content:
        with st.chat_message("assistant"):
            st.markdown(msg.content)
    elif isinstance(msg, ToolMessage):
        with st.chat_message("assistant"):
            with st.expander("Tool result"):
                st.markdown(msg.content)

if prompt := st.chat_input("Ask a question…"):
    st.session_state.messages.append(HumanMessage(content=prompt))
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            prior = [
                m
                for m in st.session_state.messages[:-1]
                if isinstance(m, (HumanMessage, AIMessage)) and m.content
            ]
            result = agent.invoke(
                {
                    "messages": prior + [HumanMessage(content=prompt)],
                    "llm_calls": 0,
                }
            )

        new_messages = result["messages"][len(prior) + 1 :]
        for msg in new_messages:
            if isinstance(msg, AIMessage) and msg.tool_calls:
                for tc in msg.tool_calls:
                    st.caption(f"Used `{tc['name']}` · {tc['args']}")
            if isinstance(msg, ToolMessage):
                with st.expander("Tool result"):
                    st.markdown(msg.content)
            if isinstance(msg, AIMessage) and msg.content:
                st.markdown(msg.content)

        st.session_state.messages.extend(new_messages)
