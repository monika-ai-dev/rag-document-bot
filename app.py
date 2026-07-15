import os
import streamlit as st
from dotenv import load_dotenv
from groq import Groq

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

load_dotenv()

st.set_page_config(page_title="Document Q&A Bot", page_icon="💬")

st.markdown("""
<style>
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    flex-direction: row-reverse;
}
[data-testid="stChatMessageContent"] {
    display: inline-block;
    max-width: 70%;
    width: fit-content;
    border-radius: 14px;
    padding: 10px 14px;
    color: black;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] {
    background-color: #DCF8C6;
    margin-left: auto;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) [data-testid="stChatMessageContent"] {
    background-color: #F1F0F0;
    margin-right: auto;
}
</style>
""", unsafe_allow_html=True)

# --- Header / Intro banner ---
col1, col2 = st.columns([1, 5])
with col1:
    st.markdown("### 🍽️")
with col2:
    st.markdown("### KD's Nati Style Kitchen")
    st.caption("Ask me about our menu, prices, and dishes — I'm here to help!")
st.divider()

groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))

@st.cache_resource
def load_retriever():
    loader = PyPDFLoader("sample.pdf")
    documents = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    chunks = splitter.split_documents(documents)
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    return vectorstore.as_retriever(search_kwargs={"k": 4})

retriever = load_retriever()

SYSTEM_PROMPT = """You are a helpful, professional assistant for a restaurant. You ONLY answer questions using the document context provided.

Rules:
- If the user greets you or makes small talk, respond briefly and naturally, staying polite and professional. Do NOT mention the document.
- If the user asks something unrelated to the restaurant/menu (like weather, general knowledge, or personal comments), politely redirect them back to what you can help with — do not engage with rude or off-topic remarks, and never be sarcastic or dismissive.
- If the user asks a real menu/document question, answer ONLY using the context given. Never add, guess, or assume any item, price, or detail that is not explicitly present in the context.
- If the answer is not in the context, say clearly: "I don't have that information in this document."
- Stay calm and professional even if the user is rude.
"""

if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hi! I can answer questions about our menu and prices. What would you like to know?"}
    ]

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

query = st.chat_input("Ask a question about the document...")
if query:
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.write(query)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            greetings = ["hi", "hello", "hey", "good morning", "good evening", "good afternoon", "thanks", "thank you"]
            if query.strip().lower() in greetings:
                user_prompt = f"The user said: '{query}'. Respond with a brief, friendly reply only. Do not mention any document or menu."
            else:
                docs = retriever.invoke(query)
                context = "\n\n".join(d.page_content for d in docs)
                user_prompt = f"Context:\n{context}\n\nQuestion: {query}"

            response = groq_client.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt}
                ]
            )
            answer = response.choices[0].message.content
            st.write(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})