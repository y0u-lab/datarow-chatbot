import streamlit as st
import os
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
# from langchain_ollama import OllamaEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings

@st.cache_resource
def create_vector_db(check_privacy, check_network, check_credit):
    documents = []
    file_info = [
        ("privacy_act.txt", check_privacy, "개인정보보호법"),
        ("network_act.txt", check_network, "정보통신망법"),
        ("credit_info_act.txt", check_credit, "신용정보법")
    ]

    for file_path, is_checked, law_name in file_info:
        if is_checked and os.path.exists(file_path):
            loader = TextLoader(file_path, encoding="utf-8-sig")
            loaded_docs = loader.load()
            for doc in loaded_docs:
                doc.metadata["law_title"] = law_name
            documents.extend(loaded_docs)

    if not documents: return None

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50, separators=["\n제", "\n\n", ". ", " "])
    split_docs = text_splitter.split_documents(documents)
    # embeddings = OllamaEmbeddings(model="all-minilm")
    embeddings = HuggingFaceEmbeddings(
        model_name="jhgan/ko-sroberta-multitask",
        model_kwargs={'device': 'cpu'}, # GPU가 있다면 'cuda'로 변경 가능
        encode_kwargs={'normalize_embeddings': True}
    )
    
    vector_db = Chroma.from_documents(documents=split_docs, embedding=embeddings)
    
    return vector_db.as_retriever(search_kwargs={"k": 10})