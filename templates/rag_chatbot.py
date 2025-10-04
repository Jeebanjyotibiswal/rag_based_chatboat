from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.output_parsers import StrOutputParser
from langchain.prompts import PromptTemplate
from langchain_community.document_loaders import TextLoader, CSVLoader

import sqlite3
import os

class HealthcareRAGChatbot:
    def __init__(self):
        # Initialize embeddings using Gemini API
        self.embeddings = GoogleGenerativeAIEmbeddings(
            model="models/embedding-001",
            google_api_key="AIzaSyBSUnlUr-74-ZawaQw47RUKLWpyAam_i4s"
        )
        
        # Initialize vector store
        self.persist_directory = "healthcare_chroma_db"
        self.vectorstore = None
        
        # Initialize QA chain
        self.qa_chain = None
        
        # Initialize database connection for user context
        self.conn = sqlite3.connect('users.db')
        
        # Load or create vector store
        self.setup_knowledge_base()
        
    def setup_knowledge_base(self):
        # Check if we have a persisted vector store
        if os.path.exists(self.persist_directory):
            self.vectorstore = Chroma(
                persist_directory=self.persist_directory,
                embedding_function=self.embeddings
            )
        else:
            # Create knowledge base from documents
            self.create_knowledge_base()
        
        # Set up the QA chain
        self.setup_qa_chain()
    
    # ...existing code...
    def create_knowledge_base(self):
        csv_loder1 = CSVLoader(file_path=r"D:\Data_science\PROJECT2\excelllll\Training.csv")
        csv_loder2 = CSVLoader(file_path=r"D:\Data_science\PROJECT2\excelllll\patient_priority.csv")
        csv_loder3 = CSVLoader(file_path=r"D:\Data_science\PROJECT2\excelllll\stroke_risk_dataset.csv")
        
        csvdoc1 = csv_loder1.load()
        csvdoc2 = csv_loder2.load()
        csvdoc3 = csv_loder3.load()
        
        healthcare_knowledge = [doc.page_content for doc in (csvdoc1 + csvdoc2 + csvdoc3)]
        
        # Only load text.txt if it exists
        if os.path.exists("text.txt"):
            txt_loder = TextLoader("text.txt")
            txt = txt_loder.load()
            healthcare_knowledge += [doc.page_content for doc in txt]
        
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        
        docs = text_splitter.create_documents(healthcare_knowledge)
        
        self.vectorstore = Chroma.from_documents(
            documents=docs,
            embedding=self.embeddings,
            persist_directory=self.persist_directory
        )
        
        self.vectorstore.persist()
# ...existing code...
    
    def setup_qa_chain(self):
        prompt_template = """You are a helpful healthcare assistant. Use the following context to answer the user's question.
        If you don't know the answer, say you don't know. Don't try to make up an answer.
        
        Context: {context}
        
        Question: {question}
        
        Answer in a helpful and informative manner:"""
        
        PROMPT = PromptTemplate(
            template=prompt_template, input_variables=["context", "question"]
        )
        
        # Use Gemini model for LLM
        llm = ChatGoogleGenerativeAI(
            model="gemini-1.5-flash",
            google_api_key="AIzaSyBSUnlUr-74-ZawaQw47RUKLWpyAam_i4s"
        )
        
        from langchain.chains import RetrievalQA
        
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=self.vectorstore.as_retriever(search_kwargs={"k": 3}),
            chain_type_kwargs={"prompt": PROMPT},
            return_source_documents=True
        )
    
    def get_response(self, question, user_email=None):
        if user_email:
            user_context = self.get_user_context(user_email)
            enhanced_question = f"{question} (User context: {user_context})"
        else:
            enhanced_question = question
        
        result = self.qa_chain({"query": enhanced_question})
        
        return {
            "answer": result["result"],
            "source_documents": result["source_documents"]
        }
    
    def get_user_context(self, user_email):
        cursor = self.conn.cursor()
        cursor.execute("SELECT name, age, medical_history FROM users WHERE email = ?", (user_email,))
        user = cursor.fetchone()
        
        if user:
            name, age, medical_history = user
            return f"User: {name}, Age: {age}, Medical History: {medical_history or 'None provided'}"
        return "No user context available"
    
    def add_document(self, document_text):
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        
        docs = text_splitter.create_documents([document_text])
        
        self.vectorstore.add_documents(docs)
        self.vectorstore.persist()
        
        self.setup_qa_chain()

# Initialize the

healthcare_chatbot = HealthcareRAGChatbot()