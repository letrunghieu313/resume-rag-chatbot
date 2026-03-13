from langchain_ollama import OllamaLLM
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

print("Loading your resume...")
loader = PyPDFLoader("/home/hieule/ai-project/resume.pdf")
documents = loader.load()

print("Splitting into chunks...")
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)
chunks = splitter.split_documents(documents)
print(f"Created {len(chunks)} chunks from your resume")

print("Creating embeddings and storing in ChromaDB...")
embeddings = SentenceTransformerEmbeddings(
    model_name="all-MiniLM-L6-v2"
)
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="./resume_db"
)

retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

print("Connecting to GLM-4.7...")
llm = OllamaLLM(model="glm4:latest")

prompt = PromptTemplate.from_template("""
Use the following resume content to answer the question.
If you don't know, say you don't know.

Resume content:
{context}

Question: {question}

Answer:""")

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

print("\n✓ Ready! Ask me anything about your resume.")
print("Type 'quit' to exit\n")

while True:
    question = input("You: ")
    if question.lower() == "quit":
        break
    results = vectorstore.similarity_search_with_score(question, k=3)

    # get the best (lowest) score
    best_score = min(score for _, score in results)
    print(best_score)

    if best_score > 1.5:
        # too far away = not about resume = just chat
        response = llm.invoke(question)
    else:
        # close enough = about resume = use RAG
        response = chain.invoke(question)

    print(f"\nAI: {response}\n")
    
    