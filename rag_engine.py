import os
from typing import List, Dict, Any, Tuple
from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableBranch, RunnableLambda

from config import get_config

class RAGEngine:
    def __init__(self):
        self.config = get_config()
        self.db = None
        self.retriever = None
        self.llm = None
        self.chain = None
        self.current_provider = None
        self._initialize_engine()

    def _initialize_engine(self):
        """Initializes embeddings, LLM, and vector store based on current config."""
        self.config = get_config()
        provider = self.config["LLM_PROVIDER"]
        self.current_provider = provider
        
        # 1. Initialize Embeddings and LLM
        if provider == "gemini":
            from langchain_google_genai import ChatGoogleGenerativeAI
            from langchain_community.embeddings import HuggingFaceEmbeddings
            
            api_key = self.config["GOOGLE_API_KEY"]
            if not api_key:
                raise ValueError("GOOGLE_API_KEY is required for Gemini provider.")
                
            self.embeddings = HuggingFaceEmbeddings(
                model_name="all-MiniLM-L6-v2"
            )
            self.llm = ChatGoogleGenerativeAI(
                model="gemini-3.5-flash",
                google_api_key=api_key,
                temperature=0.2,
                streaming=True
            )
            embed_subdir = "local_huggingface_minilm"
            
        elif provider == "openai":
            from langchain_openai import OpenAIEmbeddings, ChatOpenAI
            
            api_key = self.config["OPENAI_API_KEY"]
            if not api_key:
                raise ValueError("OPENAI_API_KEY is required for OpenAI provider.")
                
            self.embeddings = OpenAIEmbeddings(
                model="text-embedding-3-small",
                openai_api_key=api_key
            )
            self.llm = ChatOpenAI(
                model="gpt-4o-mini",
                openai_api_key=api_key,
                temperature=0.2,
                streaming=True
            )
            embed_subdir = "openai_text_embedding_3_small"
            
        elif provider == "ollama":
            from langchain_community.embeddings import OllamaEmbeddings
            from langchain_community.chat_models import ChatOllama
            
            base_url = self.config["OLLAMA_BASE_URL"]
            chat_model = self.config["OLLAMA_CHAT_MODEL"]
            embed_model = self.config["OLLAMA_EMBEDDING_MODEL"]
            
            self.embeddings = OllamaEmbeddings(
                base_url=base_url,
                model=embed_model
            )
            self.llm = ChatOllama(
                base_url=base_url,
                model=chat_model,
                temperature=0.2
            )
            # Replace unsafe characters for folder names
            safe_embed_name = "".join([c if c.isalnum() else "_" for c in embed_model])
            embed_subdir = f"ollama_{safe_embed_name}"
            
        else:
            raise ValueError(f"Unsupported LLM provider: {provider}")

        # 2. Setup Vector Database Path (Partitioned by provider/embeddings to avoid vector size mismatch)
        self.persist_directory = os.path.join(self.config["DB_DIR"], embed_subdir)
        os.makedirs(self.persist_directory, exist_ok=True)
        
        # Load Chroma DB
        self.db = Chroma(
            persist_directory=self.persist_directory,
            embedding_function=self.embeddings
        )
        self.retriever = self.db.as_retriever(search_kwargs={"k": 5})
        
        # 3. Build LangChain Conversational Chain
        self._build_chain()

    def reload_engine(self):
        """Reloads the engine to pick up config modifications."""
        self._initialize_engine()

    def _build_chain(self):
        """Builds the LCEL Conversational RAG chain."""
        # A chain to rewrite questions using conversation history
        contextualize_q_system_prompt = (
            "Given a chat history and the latest user question "
            "which might reference context in the chat history, "
            "formulate a standalone question which can be understood "
            "without the chat history. Do NOT answer the question, "
            "just reformulate it if needed and otherwise return it as is."
        )
        contextualize_q_prompt = ChatPromptTemplate.from_messages([
            ("system", contextualize_q_system_prompt),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{input}"),
        ])
        contextualize_q_chain = contextualize_q_prompt | self.llm | StrOutputParser()

        # QA chain template
        qa_system_prompt = (
            "You are a highly capable document analyst and RAG assistant.\n"
            "You will be given a section of retrieved document context. Use it to answer the user's question.\n"
            "If the context contains markdown tables, charts descriptions, formatting, or bullet lists, "
            "ensure that you preserve and render them beautifully using markdown in your output.\n"
            "If the context does not contain the answer, politely state that you cannot find the information in "
            "the provided documents. Do not make up answers.\n\n"
            "Retrieved Document Context:\n{context}"
        )
        qa_prompt = ChatPromptTemplate.from_messages([
            ("system", qa_system_prompt),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{input}"),
        ])

        # Formatting retrieved docs
        def format_docs(docs: List[Document]) -> str:
            formatted = []
            for doc in docs:
                source = doc.metadata.get("source", "Unknown")
                headers = [val for key, val in doc.metadata.items() if key.startswith("Header")]
                header_str = " > ".join(headers) if headers else ""
                loc_info = f"Source: {os.path.basename(source)}"
                if header_str:
                    loc_info += f" ({header_str})"
                formatted.append(f"--- {loc_info} ---\n{doc.page_content}")
            return "\n\n".join(formatted)

        # Contextualizing retriever: If chat history exists, rewrite question first, then retrieve
        retriever_chain = RunnableBranch(
            (
                lambda x: len(x.get("chat_history", [])) > 0,
                contextualize_q_chain | self.retriever
            ),
            RunnableLambda(lambda x: x["input"]) | self.retriever
        )

        # Main QA generator chain
        rag_chain_from_docs = (
            RunnablePassthrough.assign(context=lambda x: format_docs(x["context"]))
            | qa_prompt
            | self.llm
            | StrOutputParser()
        )

        # Combine: output will contain 'context' (raw docs list) and 'answer' (string)
        self.chain = (
            RunnablePassthrough.assign(context=retriever_chain)
            | RunnablePassthrough.assign(answer=rag_chain_from_docs)
        )

    def ingest_document(self, file_path: str, markdown_content: str, status_callback=None):
        """Splits the markdown document and adds it to the Chroma vector store."""
        import time
        
        # 1. Split markdown by headers to preserve semantic hierarchy (especially tables)
        headers_to_split_on = [
            ("#", "Header 1"),
            ("##", "Header 2"),
            ("###", "Header 3"),
            ("####", "Header 4"),
        ]
        
        markdown_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=headers_to_split_on,
            strip_headers=False  # Keep headers in the chunk text to maintain structure
        )
        header_splits = markdown_splitter.split_text(markdown_content)
        
        # 2. Split further using Recursive Character Text Splitter
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1200,
            chunk_overlap=200
        )
        splits = text_splitter.split_documents(header_splits)
        
        # 3. Add metadata (e.g. source filepath)
        for chunk in splits:
            chunk.metadata["source"] = file_path
            
        # 4. Ingest into Chroma in batches (to respect free-tier rate limits)
        if self.db is None:
            self._initialize_engine()
        
        BATCH_SIZE = 80  # Stay under 100 requests/minute free tier limit
        total = len(splits)
        
        for i in range(0, total, BATCH_SIZE):
            batch = splits[i:i + BATCH_SIZE]
            batch_num = (i // BATCH_SIZE) + 1
            total_batches = (total + BATCH_SIZE - 1) // BATCH_SIZE
            
            if status_callback:
                status_callback(f"Indexing batch {batch_num}/{total_batches} ({len(batch)} chunks)...")
            
            self.db.add_documents(batch)
        
    def query(self, user_query: str, chat_history: list) -> Dict[str, Any]:
        """Queries the conversational RAG chain."""
        if self.chain is None:
            self._initialize_engine()
            
        # Call the chain. LCEL returns dict with 'context' and 'answer'
        return self.chain.invoke({
            "input": user_query,
            "chat_history": chat_history
        })

    def get_indexed_documents(self) -> List[str]:
        """Returns list of unique document sources currently indexed in this active database."""
        if self.db is None:
            return []
        
        try:
            data = self.db.get()
            if not data or "metadatas" not in data or not data["metadatas"]:
                return []
            
            sources = set()
            for meta in data["metadatas"]:
                if meta and "source" in meta:
                    sources.add(meta["source"])
            return list(sources)
        except Exception:
            return []

    def clear_database(self):
        """Resets the vector database."""
        if self.db is not None:
            # Simple reset: delete files in the persist directory
            self.db = None
            self.retriever = None
            self.chain = None
            
            import shutil
            if os.path.exists(self.persist_directory):
                shutil.rmtree(self.persist_directory)
                
            self._initialize_engine()
