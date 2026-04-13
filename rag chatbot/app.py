from flask import Flask, render_template, request, jsonify
import os, shutil, json, uuid
from datetime import datetime
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

app = Flask(__name__)

# --- CONFIGURATION
GROQ_API_KEY = "gsk_xxxxxxxxxxxxxxxx"#upload your api
MODEL_DIRS = {"uploads": "uploads", "vs": "vectorstore/faiss_index"}
CHATS_FILE = "chat_history.json"
[os.makedirs(d, exist_ok=True) for d in ["uploads", "vectorstore"]]

# Models
embed_model = HuggingFaceEmbeddings(model_name='all-MiniLM-L6-v2')
llms = {"groq": ChatGroq(groq_api_key=GROQ_API_KEY, model_name="llama-3.1-8b-instant"),
        "ollama": OllamaLLM(model="llama3.2:1b")}

def get_vs():
    return FAISS.load_local(MODEL_DIRS["vs"], embed_model, allow_dangerous_deserialization=True) if os.path.exists(MODEL_DIRS["vs"]) else None

# loading Chat History
def load_chats():
    if os.path.exists(CHATS_FILE):
        with open(CHATS_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)#json to py
    return {}

def save_chats(chats):
    with open(CHATS_FILE, 'w', encoding='utf-8') as f:
        json.dump(chats, f, ensure_ascii=False, indent=2)# py to json


@app.route('/')
def home(): return render_template('index.html')

# Get all chat sessions (for sidebar)
@app.route('/chats', methods=['GET'])
def get_all_chats():
    chats = load_chats()
    # Return list sorted by last updated (newest first)
    chat_list = []
    for chat_id, chat_data in chats.items():
        chat_list.append({
            "id": chat_id,
            "title": chat_data.get("title", "New Chat"),
            "updated_at": chat_data.get("updated_at", "")
        })
    chat_list.sort(key=lambda x: x["updated_at"], reverse=True)
    return jsonify(chat_list)

# single chat session's messages using id
@app.route('/chats/<chat_id>', methods=['GET'])
def get_chat(chat_id):
    chats = load_chats()
    if chat_id in chats:
        return jsonify(chats[chat_id])
    return jsonify({"error": "Chat not found"}), 404

# Save/update a chat session
@app.route('/chats/<chat_id>', methods=['POST'])
def save_chat(chat_id):
    chats = load_chats()
    data = request.json #from fend to bend
    chats[chat_id] = {
        "title": data.get("title", "New Chat"),
        "messages": data.get("messages", []),
        "updated_at": datetime.now().isoformat()
    }
    save_chats(chats)
    return jsonify({"message": "Saved"})

# Delete a chat session
@app.route('/chats/<chat_id>', methods=['DELETE'])
def delete_chat(chat_id):
    chats = load_chats()
    if chat_id in chats:
        del chats[chat_id]
        save_chats(chats)
    return jsonify({"message": "Deleted"})

#upload file from frontend
@app.route('/upload', methods=['POST'])
def upload():
    file = request.files.get('file')
    if not file or file.filename == '': return jsonify({"error": "No file"}), 400
    
    path = os.path.join(MODEL_DIRS["uploads"], file.filename)
    file.save(path)
    
    loaders = {'pdf': PyPDFLoader, 'docx': Docx2txtLoader, 'txt': TextLoader}
    ext = file.filename.split('.')[-1].lower()
    if ext not in loaders: return jsonify({"error": "Invalid format"}), 400
    
    chunks = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100).split_documents(loaders[ext](path).load())
    vs = get_vs()
    if vs: vs.add_documents(chunks)
    else: vs = FAISS.from_documents(chunks, embed_model)
    
    vs.save_local(MODEL_DIRS["vs"])
    return jsonify({"message": "Uploaded Successfully"})

@app.route('/ask', methods=['POST'])
def ask():
    query = request.json.get('question')
    vs = get_vs()
    if not query or not vs: return jsonify({"error": "Query or Docs missing"}), 400
    
    def run_qa(mode_label, llm):
        retriever = vs.as_retriever()
        
        def format_docs(docs):
            return "\n\n".join(doc.page_content for doc in docs)

        prompt = ChatPromptTemplate.from_messages([
            ("system",
             "You are a helpful assistant. "
             "Use the following context to answer the question.\n\n"
             "{context}"),
            ("human", "{question}"),
        ])

        rag = (
            {
                "context": retriever | format_docs,
                "question": RunnablePassthrough()
            }
            | prompt
            | llm
            | StrOutputParser()
        )
        
        answer = rag.invoke(query)
        
        # Build context with page numbers separately for the UI
        docs = retriever.invoke(query)
        context_parts = []
        for doc in docs:
            page = doc.metadata.get("page", None)
            source = doc.metadata.get("source", "Unknown")
            filename = os.path.basename(source)
            if page is not None:
                header = f"📄 {filename} — Page {page + 1}"
            else:
                header = f"📄 {filename}"
            context_parts.append(f"{header}\n{doc.page_content}")
            
        return answer, mode_label, "\n\n---\n\n".join(context_parts)

    try: return jsonify(dict(zip(["answer", "mode", "context"], run_qa("Online Mode", llms["groq"]))))
    except Exception as e:
        try: return jsonify(dict(zip(["answer", "mode", "context"], run_qa("Offline Mode", llms["ollama"]))))
        except Exception as oe: return jsonify({"error": f"Failed: {e} | {oe}"}), 500

@app.route('/clear', methods=['POST'])
def clear():
    [shutil.rmtree(d, ignore_errors=True) for d in ["uploads", "vectorstore"]]
    [os.makedirs(d, exist_ok=True) for d in ["uploads", "vectorstore"]]
    return jsonify({"message": "Cleared"})

if __name__ == '__main__': app.run(debug=True, port=5000)
