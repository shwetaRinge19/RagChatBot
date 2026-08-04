# # RAG PIPELINE
 
# import os
# from dotenv import load_dotenv
# import pathlib
# from pathlib import Path
# from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_community.vectorstores import FAISS
# # from langchain_community.embeddings import HuggingFaceEmbeddings
# from langchain_huggingface import HuggingFaceEmbeddings
# from langchain_openai import ChatOpenAI
# from langchain_classic.chains import RetrievalQA

# from config import API_BASE, API_KEY, MODEL_NAME

# BASE_DIR = Path(__file__).parent
# knowledge_file_path = BASE_DIR / "knowledge" / "knowledge.txt"
# def ask_rag(question):
 
#     # load_dotenv()
#     # api_key = os.getenv("API_KEY")
 
#     # Read TXT file
#     with open(knowledge_file_path, "r", encoding ="utf-8") as f:
#         text=f.read()
 
#     #split document
#     splitter = RecursiveCharacterTextSplitter(
#         chunk_size = 50,
#         chunk_overlap = 5
#     )
#     docs = splitter.create_documents([text])
 
#     # Embedding model
#     embedding_model = HuggingFaceEmbeddings(
#         model_name="sentence-transformers/all-MiniLM-L6-v2"
#     )
 
#     # Create a Vector DB
#     vector_db = FAISS.from_documents(
#         docs,
#         embedding_model
#     )
 
#     retriever = vector_db.as_retriever(
#         search_kwargs={"k":3}
#     )
 
#     #LLM
#     llm = ChatOpenAI(
#         model=MODEL_NAME,
#         openai_api_key= API_KEY,
#         openai_api_base=API_BASE
#     )
 
#     # RAG Chain
#     qa_chain = RetrievalQA.from_chain_type(
#         llm=llm,
#         retriever=retriever,
#         chain_type = "stuff"
#     )
 
#     # Terminal Chat Loop
#     print("\n RAG System Ready")
#     print("Type exit to quit\n")
 
#     answer = qa_chain.invoke({"query": question})
#     result = qa_chain.invoke({"query": question})
#     print("\n Answer: ")
#     print(result["result"])
 
# while True:
#     question = input("Ask Question: ")
#     if question.lower() == 'exit':
#         break
#     ask_rag(question)


from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
# from langchain.chains import RetrievalQA
from langchain_classic.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate
 
from config import API_KEY, API_BASE, MODEL_NAME

prompt = PromptTemplate(
input_variables=["context", "question"],
template="""
You are a QA assistant.
 
Answer ONLY using the context below.
 
If the answer is not present,
reply exactly:
 
"I don't know based on the provided knowledge."
 
Context:
{context}
 
Question:
{question}
 
Answer:
"""
)

BASE_DIR = Path(__file__).parent
 
knowledge_file = BASE_DIR / "knowledge" / "knowledge.txt"
 
with open(knowledge_file, encoding="utf-8") as f:
    text = f.read()
 
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)
 
docs = splitter.create_documents([text])
 
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
 
vector_db = FAISS.from_documents(
    docs,
    embedding_model
)
 
retriever = vector_db.as_retriever(
    search_kwargs={"k":3}
)
 
llm = ChatOpenAI(
    model=MODEL_NAME,
    openai_api_key=API_KEY,
    openai_api_base=API_BASE
)
 
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    chain_type="stuff",
    chain_type_kwargs={
        "prompt": prompt
    }
)
 
def ask_rag(question: str):
 
    result = qa_chain.invoke(
        {
            "query":question
        }
    )
 
    return result["result"]
