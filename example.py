import streamlit as st
import os
import traceback

from langdetect import detect
from deep_translator import GoogleTranslator

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import HuggingFacePipeline
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_text_splitters import RecursiveCharacterTextSplitter

from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline


# -------------------------------
# 🌍 Language Detection
# -------------------------------
def detect_language(text):
    try:
        return detect(text)
    except:
        return "en"


# -------------------------------
# 🔥 BUILD AI CHAIN
# -------------------------------
@st.cache_resource
def build_chain():

    file_path = "law data.pdf"   # ✅ keep this file in same folder
    persist_dir = "chroma_db"

    if not os.path.exists(file_path):
        raise FileNotFoundError("law data.pdf not found")

    loader = PyPDFLoader(file_path)
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=100
    )
    pages = splitter.split_documents(documents)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    if os.path.exists(persist_dir):
        vector_db = Chroma(
            persist_directory=persist_dir,
            embedding_function=embeddings
        )
    else:
        vector_db = Chroma.from_documents(
            pages,
            embeddings,
            persist_directory=persist_dir
        )

    retriever = vector_db.as_retriever(search_kwargs={"k": 3})

    # 🔥 MODEL
    model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id)

    pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=200,
        temperature=0.3,
        top_p=0.9,
        repetition_penalty=1.1,
        return_full_text=False
    )

    llm = HuggingFacePipeline(pipeline=pipe)

    prompt = PromptTemplate.from_template("""
You are an Indian legal assistant.

STRICT RULES:
- Answer ONLY from context
- Do NOT guess
- If not found say: "Not available"

Context:
{context}

Question:
{question}

Answer:
""")

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
    )

    return chain


# -------------------------------
# 🎨 UI (GLASS STYLE)
# -------------------------------
st.set_page_config(page_title="Nyaya Sahayak AI", layout="centered")

st.markdown("""
<style>
body {
    background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
}
.main {
    background: rgba(0,0,0,0.6);
    padding: 30px;
    border-radius: 15px;
    box-shadow: 0px 0px 20px rgba(0, 150, 255, 0.3);
}
h1 {
    text-align: center;
    color: #ffffff;
}
.subtitle {
    text-align: center;
    color: #cccccc;
    margin-bottom: 20px;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main">', unsafe_allow_html=True)

st.markdown("<h1>⚖️ Nyaya Sahayak AI</h1>", unsafe_allow_html=True)
st.markdown(
    "<p class='subtitle'>Ask questions about Indian law (English / हिंदी / తెలుగు / मराठी / ગુજરાતી)</p>",
    unsafe_allow_html=True
)

# -------------------------------
# ⚙️ Controls
# -------------------------------
language = st.selectbox("🌐 Language", ["Auto", "English", "Hindi", "Telugu", "Marathi", "Gujarati"])
query = st.text_input("💬 Enter your legal question")

with st.expander("⚙️ Settings"):
    st.write("Model: TinyLlama")
    st.write("Retrieval: Chroma")

# -------------------------------
# 🔥 LOAD MODEL
# -------------------------------
with st.spinner("⏳ Loading model..."):
    try:
        chain = build_chain()
        st.success("✅ Model ready")
    except Exception:
        st.error(traceback.format_exc())
        st.stop()

# -------------------------------
# 🤖 ANSWER
# -------------------------------
if st.button("🚀 Ask"):
    if not query:
        st.warning("Please enter a question")
    else:
        with st.spinner("🔎 Searching law..."):
            try:
                lang = detect_language(query)

                translated_query = (
                    GoogleTranslator(source="auto", target="en").translate(query)
                    if lang != "en"
                    else query
                )

                response = chain.invoke(translated_query)
                answer = str(response).strip()

                # Clean answer
                if "Answer:" in answer:
                    answer = answer.split("Answer:")[-1].strip()

                final_answer = (
                    GoogleTranslator(source="en", target=lang).translate(answer)
                    if lang != "en"
                    else answer
                )

                st.success(final_answer)

            except Exception:
                st.error(traceback.format_exc())

st.markdown('</div>', unsafe_allow_html=True)