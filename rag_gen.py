import os
import glob
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain.chains import RetrievalQA

# Charger la clé API depuis le fichier .env
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# Charger les documents PDF
def pdf_loader(directory_path):
    documents = []
    pdf_files = glob.glob(os.path.join(directory_path, "*.pdf"))
    for pdf_file in pdf_files:
        loader = PyPDFLoader(pdf_file)
        docs = loader.load()
        documents.extend(docs)
    return documents

# Diviser les documents en chunks
def split_document(documents):
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=30)
    return splitter.split_documents(documents)

# Créer la base vectorielle FAISS
def vector_db(chunks):
    embedding_model = HuggingFaceEmbeddings(model_name='all-MiniLM-L6-v2')
    vdb = FAISS.from_documents(chunks, embedding_model)
    return vdb

# Fonction RAG (Retrieval-Augmented Generation)
def rag(vdb, question):
    retriever = vdb.as_retriever()
    llm = ChatGroq(api_key=GROQ_API_KEY, model="llama-3.3-70b-versatile")
    rag_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        return_source_documents=True
    )
    return rag_chain.invoke({'query': question})

# Fonction principale
def main():
    print("Clé API GROQ chargée.")

    print("Lecture des PDF...")
    documents = pdf_loader('knowledge_docs')

    print("Découpage du texte (chunking)...")
    chunks = split_document(documents)

    print("Création de la base vectorielle (FAISS)...")
    vdb = vector_db(chunks)

    print("Prêt à répondre aux questions depuis tes documents PDF !")

    while True:
        question = input("\nPose ta question (ou tape 'exit' pour quitter) : ")
        if question.lower() == "exit":
            print("Fin de session.")
            break

        try:
            print("Question envoyée au RAG...")
            result = rag(vdb, question)
            print("\n✅ Réponse de l'IA :")
            print(result['result'])

            print("\n📄 PDF(s) utilisés pour cette réponse :")
            sources = set(doc.metadata.get('source', 'Inconnu') for doc in result['source_documents'])
            for src in sources:
                print("-", src)

        except Exception as e:
            print("❌ Erreur pendant l'exécution du RAG :", e)

# Point d'entrée
if __name__ == "__main__":
    main()