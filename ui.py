import streamlit as st
from langchain.chat_models import ChatOllama
from langchain.schema import SystemMessage, HumanMessage
from langchain.memory import ConversationBufferMemory
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(page_title="Smart Travel Guide", page_icon="🌍")
st.title("🌍 Smart Travel Guide")
st.markdown("Ask questions about tourist attractions, cities, local foods, and activities in Turkey.")

if "memory" not in st.session_state:
    st.session_state.memory = ConversationBufferMemory(return_messages=True)

llm = ChatOllama(model="llama3.2:3b")

user_input = st.chat_input("Ask about a city, place, food, or activity...")

if user_input:
    st.session_state.memory.chat_memory.add_user_message(user_input)

    messages = [
        SystemMessage(content="You are a smart travel guide. Provide useful information about cities, historical sites, local cuisine, transportation, and vacation tips in Turkey.")
    ] + st.session_state.memory.load_memory_variables({})["history"] + [HumanMessage(content=user_input)]

    response = llm(messages)
    st.session_state.memory.chat_memory.add_ai_message(response.content)

for msg in st.session_state.memory.chat_memory.messages:
    if isinstance(msg, HumanMessage):
        with st.chat_message("🧑‍💼 User"):
            st.markdown(msg.content)
    else:
        with st.chat_message("🧭 Smart Guide"):
            st.markdown(msg.content)