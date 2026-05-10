from dotenv import load_dotenv
load_dotenv()

from  pydantic import BaseModel
from langchain_huggingface import HuggingFaceEmbeddings, ChatHuggingFace
from langchain_mistralai import ChatMistralAI
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import InMemorySaver
from typing import Annotated

class ChatState(BaseModel):
    messages:Annotated[list, add_messages]
    
    
llm = ChatMistralAI(model = "mistral-small-2506")
    
def ChatBotNode(state:ChatState) -> ChatState:
        res = llm.invoke(state.messages)
        state.messages = [res]
        return state
    
memory = InMemorySaver()

graph = StateGraph(ChatState)
graph.add_node("chatBot", ChatBotNode)

graph.add_edge(START, "chatBot")
graph.add_edge("chatBot", END)

graph = graph.compile(checkpointer=memory)

config = {"configurable":{"thread_id":"my-bot-1"}}

while True:
    query = input("User: ")
    if query.lower() in ['quite', 'exit', 'bye']:
        print("Thanks for using me !")
        break
    
    res = graph.invoke(
        {"messages":[{"role":"user", "content":query}]},
        config
        )
    
    ans = res["messages"][-1].content
    print("AI: ", ans)