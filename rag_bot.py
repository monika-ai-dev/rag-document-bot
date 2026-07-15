from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import Ollama
from langchain.chains import ConversationalRetrievalChain

# Step 1: Load the PDF
print("Loading PDF...")
loader = PyPDFLoader("sample.pdf")
documents = loader.load()

# Step 2: Split into chunks
print("Splitting text...")
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
chunks = splitter.split_documents(documents)

# Step 3: Create embeddings and store in FAISS
print("Creating embeddings (this may take a minute)...")
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = FAISS.from_documents(chunks, embeddings)
retriever = vectorstore.as_retriever()

# Step 4: Connect to local Ollama model
print("Connecting to Ollama...")
llm = Ollama(model="mistral")

# Step 5: Build the conversational chain
chain = ConversationalRetrievalChain.from_llm(llm, retriever)

# Step 6: Chat loop
print("\nBot is ready! Ask questions about your PDF (type 'exit' to quit)\n")
chat_history = []
while True:
    query = input("You: ")
    if query.lower() == "exit":
        break
    result = chain.invoke({"question": query, "chat_history": chat_history})
    print("Bot:", result["answer"])
    chat_history.append((query, result["answer"]))