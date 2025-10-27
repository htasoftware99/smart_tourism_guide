import streamlit as st
from langchain.chat_models import ChatOllama
from langchain.schema import SystemMessage, HumanMessage
from langchain.memory import ConversationBufferMemory
from langchain.callbacks.base import BaseCallbackHandler
from typing import Any

class StreamHandler(BaseCallbackHandler):
    def __init__(self, placeholder):
        self.placeholder = placeholder
        self.final_text = ""

    def on_llm_new_token(self, token: str, **kwargs: Any) -> None:
        self.final_text += token
        self.placeholder.markdown(self.final_text + " ")

st.set_page_config(page_title="Smart Travel Guide (Live)", page_icon="🌍")
st.title("🌍 Smart Travel Guide (Streaming Mode)")
st.markdown("Ask questions about tourist attractions, cities, local foods, and activities in Turkey.")

if "memory" not in st.session_state:
    st.session_state.memory = ConversationBufferMemory(return_messages=True)

user_input = st.chat_input("Ask about a city, place, food, or activity...")

for msg in st.session_state.memory.chat_memory.messages:
    if isinstance(msg, HumanMessage):
        with st.chat_message("🧑‍💼 User"):
            st.markdown(msg.content)
    else:
        with st.chat_message("🧭 Smart Guide"):
            st.markdown(msg.content)

if user_input:
    st.session_state.memory.chat_memory.add_user_message(user_input)
    with st.chat_message("🧑‍💼 User"):
        st.markdown(user_input)

    with st.chat_message("🧭 Smart Guide"):
        response_placeholder = st.empty()
        stream_handler = StreamHandler(response_placeholder)

        llm = ChatOllama(model="llama3.2:3b", streaming=True, callbacks=[stream_handler])

        messages = [
            SystemMessage(content="You are a smart travel guide. Provide useful information about cities, historical sites, local cuisine, transportation, and vacation tips in Turkey.")
        ] + st.session_state.memory.load_memory_variables({})["history"] + [HumanMessage(content=user_input)]

        response = llm(messages)
        st.session_state.memory.chat_memory.add_ai_message(response.content)