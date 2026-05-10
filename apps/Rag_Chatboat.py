from dotenv import load_dotenv
load_dotenv()


from langchain_community.document_loaders import PyPDFLoader 
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings, ChatHuggingFace
from langchain_community.vectorstores import InMemoryVectorStore

from langchain_mistralai import ChatMistralAI
from langchain.agents import create_agent
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

##Load the document
loader = PyPDFLoader("../data/medical_report.pdf")
docs = loader.load()


##split into chunks
splitter = RecursiveCharacterTextSplitter(chunk_size = 1000, chunk_overlap = 200)
docs= splitter.split_documents(documents=docs)

##embendding and vectorDb
embedding = HuggingFaceEmbeddings()
vector_db = InMemoryVectorStore.from_documents(
    documents=docs,
    embedding=embedding
)

##Create a agent, tool, llm, prompt
llm = ChatMistralAI(model = "mistral-small-2506")

@tool
def retrieve_context(query: str) -> str:
    """Retrieve documents relevant to a query from the knowledge base"""
    results = vector_db.similarity_search(query, k=4)
    return "\n\n".join(doc.page_content for doc in results)

System_Prompt = """
You are a helpful assistant.

IMPORTANT RULES:
- You MUST use the retrieve_context tool before answering
- Do NOT answer from your own knowledge
- Always base your answer only on retrieved context
"""

memory = InMemorySaver()

agents = create_agent(
    model = llm,
    tools = [retrieve_context],
    system_prompt= System_Prompt,
    checkpointer=memory
)

while True:
    query = input("User: ")
    if query.lower() == "quit":
        break
    response = agents.invoke(...)

result = response[...] 
print("AI:", result)     

