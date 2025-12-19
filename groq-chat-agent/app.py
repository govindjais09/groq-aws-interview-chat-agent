import streamlit as st
import os
from langchain_groq import ChatGroq
from langchain_community.document_loaders import WebBaseLoader
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from bs4 import BeautifulSoup
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains import create_retrieval_chain
from langchain_community.vectorstores import FAISS
from dotenv import load_dotenv
import time

load_dotenv()
groq_api_key = os.environ['GROQ_API_KEY']


if 'vector' not in st.session_state:
    st.session_state.embeddings = OllamaEmbeddings(
    model="nomic-embed-text",
    base_url="http://localhost:11434"
)
    st.session_state.loader=WebBaseLoader("https://www.netcomlearning.com/blog/aws-interview-questions")
    st.session_state.docs= st.session_state.loader.load()
    st.session_state.text_splitter=RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    st.session_state.final_documents=st.session_state.text_splitter.split_documents(st.session_state.docs[:50])
    st.session_state.vectors= FAISS.from_documents( st.session_state.final_documents , st.session_state.embeddings)

st.title("Groq Chat Agent for AWS Interview Prep")
from langchain_groq import ChatGroq

llm = ChatGroq(
    groq_api_key=groq_api_key,
    model="openai/gpt-oss-20b",
    temperature=0.7
)


prompt=ChatPromptTemplate.from_template(
"""
Answer the question based on the provided context only.
Please provide the most accurate response based on the Question.
<context>{context} </context>
Question : {input}
"""
)
document_chain = create_stuff_documents_chain(llm, prompt)
retriever = st.session_state.vectors.as_retriever()
retrieval_chain = create_retrieval_chain(retriever, document_chain)


prompt=st.text_input("Enter your prompt here")

if prompt:
    start = time.process_time()
    response = retrieval_chain.invoke({"input" : prompt})
    print("Response Time:", time.process_time()-start)
    st.write(response['answer'])
print("Successfully Executed")