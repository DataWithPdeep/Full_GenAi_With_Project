from dotenv import load_dotenv
load_dotenv()

from langchain_community.utilities import GoogleSerperAPIWrapper
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import create_agent
from langgraph.checkpoint.memory import MemorySaver

model = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite")
search = GoogleSerperAPIWrapper()
memory = MemorySaver()

agent = create_agent(
    model=model,
    tools=[search.run],
    checkpointer= memory,
    system_prompt="You are a agent can search for any question on google"
)

while True:
    query = input("User: ")
    if query.lower() == "quite":
        print("Good Bye ")
        break
    
    response = agent.invoke({"messages":[{"role":"user", "content":query}]},  
                            {"configurable": {"thread_id": "1"}})
    print("AI: ",response['messages'][-1].content)
