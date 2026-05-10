from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import InMemoryVectorStore
from langchain_mistralai import ChatMistralAI
from langchain.agents import create_agent
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

# Dummy text डालें
dummy_text = """
Patient Name: Rahul Sharma
Age: 45
Diagnosis: Type 2 Diabetes
Treatment: Metformin 500mg twice daily
Notes: Patient advised to follow a low sugar diet and regular exercise.
"""

# Document बनाएं
docs = [Document(page_content=dummy_text)]

# Splitter
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
docs = splitter.split_documents(docs)

# Embedding और Vector DB
embedding = HuggingFaceEmbeddings()
vector_db = InMemoryVectorStore.from_documents(docs, embedding)

# LLM
llm = ChatMistralAI(model="mistral-small-2506")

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
    model=llm,
    tools=[retrieve_context],
    system_prompt=System_Prompt,
    checkpointer=memory
)

# Chat loop
while True:
    query = input("User: ")
    if query.lower() == "quit":
        break
    
    response = agents.invoke({"input": query})
    result = response.get("output", "")
    print("AI:", result)
