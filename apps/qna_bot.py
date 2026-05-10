from dotenv import load_dotenv
load_dotenv()

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.utilities import GoogleSerperAPIWrapper
from langchain.agents import create_agent
from langgraph.checkpoint.memory import MemorySaver
import streamlit as st


llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite", streaming = True)

search = GoogleSerperAPIWrapper()
tools = [search.run]   

if "memory" not in st.session_state:
    st.session_state.memory = MemorySaver()
    
if "history" not in st.session_state:
    st.session_state.history = []

agent = create_agent(
    model=llm,
    tools=tools,
    checkpointer=st.session_state.memory,
    system_prompt="You are an amazing AI agent and can search on Google as well"
)

print(st.session_state.memory)
st.subheader("QuickAnswer - Answer at the speed of thought")

for message in st.session_state.history:
    role = message["role"]
    content = message["content"]
    st.chat_message(role).markdown(content)

query = st.chat_input("Ask Anything")
if query:
    st.chat_message("user").markdown(query)
    st.session_state.history.append({"role":"user", "content":query})

    response = agent.stream(
        {
            "messages": [{"role": "user", "content": query}]
        },
        config={"configurable": {"thread_id": "1"}},
        stream_mode='messages'
    )

    ai_container = st.chat_message("ai")
    with ai_container:
        space = st.empty()

        message = ""

        for chunk in response:
            message = message + chunk[0].content
            space.write(message)


        st.session_state.history.append({"role":"ai", "content":message})