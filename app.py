import os
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_classic.chains import RetrievalQA

# Carrega chave da OpenAI
load_dotenv()

# Nome do PDF
arquivo_pdf = "Inteligencia_Artificial.pdf"

# Carrega PDF
print("Carregando PDF...")

loader = PyPDFLoader(arquivo_pdf)

documentos = loader.load()

print(f"PDF carregado com {len(documentos)} páginas.")

# Divide texto em chunks
print("Dividindo texto em chunks...")

divisor = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = divisor.split_documents(documentos)

print(f"Foram criados {len(chunks)} chunks.")

# Cria embeddings
print("Gerando embeddings...")

embeddings = OpenAIEmbeddings()

# Cria banco vetorial
print("Criando banco vetorial FAISS...")

vectorstore = FAISS.from_documents(
    chunks,
    embeddings
)

print("Banco vetorial criado com sucesso!")

# Modelo de IA
llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)

# Configuração RetrievalQA
qa = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=vectorstore.as_retriever(search_kwargs={"k": 3}),
    return_source_documents=True
)

print("\nSistema pronto!")
print("Digite sua pergunta.")
print("Digite 'sair' para encerrar.\n")

while True:

    pergunta = input("Pergunta: ")

    if pergunta.lower() == "sair":
        print("Encerrando sistema...")
        break

    resposta = qa.invoke({"query": pergunta})

    print("\nRESPOSTA:")
    print(resposta["result"])

    print("\nFONTES UTILIZADAS:")

    for i, doc in enumerate(resposta["source_documents"]):
        print(f"\nFonte {i+1}:")
        print(doc.page_content[:500])

    print("\n" + "="*50 + "\n")