import os
import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings, ChatHuggingFace, HuggingFaceEndpoint
from langchain_astradb import AstraDBVectorStore
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

st.set_page_config(page_title='Assignment 37 - AstraDB PDF RAG', page_icon='PDF')
st.title('Assignment 37: AstraDB PDF Query RAG')

if 'history' not in st.session_state:
    st.session_state.history = []

astra_endpoint = os.getenv('ASTRA_DB_API_ENDPOINT')
astra_token = os.getenv('ASTRA_DB_APPLICATION_TOKEN')
astra_keyspace = os.getenv('ASTRA_DB_KEYSPACE', 'default_keyspace')
collection = os.getenv('ASTRA_COLLECTION', 'assignment37_pdf_rag')

hf_token = os.getenv('HF_TOKEN')
hf_model = os.getenv('HF_MODEL', 'mistralai/Mistral-7B-Instruct-v0.2')
hf_provider = os.getenv('HF_PROVIDER', 'auto')

uploaded_pdf = st.file_uploader('Upload PDF', type=['pdf'])

@st.cache_resource
def init_models_and_store(_pdf_path: str):
    loader = PyPDFLoader(_pdf_path)
    docs = loader.load()
    # chunk_size=1000 keeps enough context per chunk while avoiding oversized retrieval units.
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = splitter.split_documents(docs)

    # all-MiniLM-L6-v2 is lightweight and fast for educational RAG workflows.
    embeddings = HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')
    vector_store = AstraDBVectorStore(
        embedding=embeddings,
        collection_name=collection,
        api_endpoint=astra_endpoint,
        token=astra_token,
        namespace=astra_keyspace,
    )
    vector_store.add_documents(chunks)
    # k=4 balances recall and context length for concise answers.
    retriever = vector_store.as_retriever(search_kwargs={'k': 4})

    endpoint_llm = HuggingFaceEndpoint(
        repo_id=hf_model,
        huggingfacehub_api_token=hf_token,
        provider=hf_provider,
        max_new_tokens=250,
        # low temperature keeps answers grounded in retrieved context.
        temperature=0.2,
    )
    chat_model = ChatHuggingFace(llm=endpoint_llm)

    prompt = ChatPromptTemplate.from_messages([
        ('system', 'Use only provided context. If not found, say you could not find it in the document.'),
        ('human', 'Question: {question}\n\nContext:\n{context}'),
    ])
    parser = StrOutputParser()
    return docs, chunks, vector_store, retriever, chat_model, prompt, parser


if uploaded_pdf is not None:
    os.makedirs('data', exist_ok=True)
    pdf_path = os.path.join('data', uploaded_pdf.name)
    with open(pdf_path, 'wb') as f:
        f.write(uploaded_pdf.getbuffer())

    docs, chunks, vector_store, retriever, chat_model, prompt, parser = init_models_and_store(pdf_path)
    st.caption(f'Loaded pages: {len(docs)} | Chunk count: {len(chunks)}')

    question = st.text_input('Ask a question from the PDF')
    if question:
        scored_docs = vector_store.similarity_search_with_score(question, k=4)
        ctx_docs = [item[0] for item in scored_docs]
        scores = [float(item[1]) for item in scored_docs]
        context = '\n\n'.join([d.page_content for d in ctx_docs])
        chain = prompt | chat_model | parser
        answer = chain.invoke({'question': question, 'context': context})

        st.session_state.history.append(
            {
                'question': question,
                'answer': answer,
                'retrieved_chunks': len(ctx_docs),
                'context_length': len(context),
                'similarity_scores': scores,
            }
        )

for item in st.session_state.history:
    st.markdown(f"**Q:** {item['question']}")
    st.markdown(f"**A:** {item['answer']}")
    st.caption(
        f"Retrieved chunks: {item['retrieved_chunks']} | "
        f"Context length: {item['context_length']} chars | "
        f"Similarity scores: {item['similarity_scores']}"
    )
