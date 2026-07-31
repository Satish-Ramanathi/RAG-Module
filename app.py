import os
import uuid
import logging
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from werkzeug.utils import secure_filename
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Import local RAG engine components
import rag_engine

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

app = Flask(__name__, static_folder='static', static_url_path='')
CORS(app) # Enable CORS for developer ease

# Limit file upload size to 16MB
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

# Initialize vector database
db = rag_engine.VectorDB()

@app.route('/')
def serve_index():
    return app.send_static_file('index.html')

# ----------------------------------------------------
# Document Management API
# ----------------------------------------------------

@app.route('/api/documents', methods=['GET'])
def list_documents():
    """
    Returns a list of all indexed documents in the database.
    """
    try:
        docs = db.get_documents()
        return jsonify({"success": True, "documents": docs})
    except Exception as e:
        logging.error(f"Error listing documents: {str(e)}")
        return jsonify({"success": False, "error": str(e)}), 500


@app.route('/api/upload', methods=['POST'])
def upload_file():
    """
    Handles uploading a file, parsing it, chunking it, and indexing it.
    Supports txt, md, csv, json, pdf.
    Always succeeds with text-only indexing even if embedding API quota is exhausted.
    """
    if 'file' not in request.files:
        return jsonify({"success": False, "error": "No file part in the request"}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({"success": False, "error": "No file selected"}), 400

    # Get configuration parameter defaults from request body
    chunk_size = int(request.form.get('chunk_size', 500))
    chunk_overlap = int(request.form.get('chunk_overlap', 100))
    provider = request.form.get('provider', 'offline')
    api_key = request.form.get('api_key', '')

    # Fall back to environment keys if none passed or placeholder passed
    if not api_key or api_key == "DEFAULT_PLACEHOLDER_KEY":
        if provider == 'gemini':
            api_key = os.getenv("GEMINI_API_KEY", "")
        elif provider == 'openai':
            api_key = os.getenv("OPENAI_API_KEY", "")

    if file:
        filename = secure_filename(file.filename)
        doc_id = str(uuid.uuid4())
        
        # Save raw file to data folder
        file_path = os.path.join(rag_engine.DATA_DIR, f"{doc_id}_{filename}")
        file.save(file_path)
        
        try:
            # Step 1: Parse the file
            content = rag_engine.load_document(file_path)
            if not content or not content.strip():
                raise ValueError("Parsed file content is empty. The file may be blank or unreadable.")
            
            # Step 2: Split text into chunks
            text_chunks = rag_engine.chunk_text(content, chunk_size, chunk_overlap)
            if not text_chunks:
                raise ValueError("No text chunks generated. Try increasing chunk size.")
            
            # Step 3: Attempt batch embeddings; gracefully fall back to text-only
            embeddings = []
            embedding_mode = "text_only"   # default: no embedding
            embedding_warning = None

            if provider != 'offline' and api_key:
                try:
                    logging.info(f"Generating batch embeddings for {len(text_chunks)} chunks...")
                    batch_size = 100
                    for offset in range(0, len(text_chunks), batch_size):
                        chunk_batch = text_chunks[offset:offset + batch_size]
                        batch_embeddings = rag_engine.get_embeddings_batch(chunk_batch, provider, api_key)
                        embeddings.extend(batch_embeddings)
                    embedding_mode = "vector"
                    logging.info(f"Embeddings generated for {len(embeddings)} chunks.")
                except Exception as emb_err:
                    err_msg = str(emb_err)
                    if "RESOURCE_EXHAUSTED" in err_msg or "quota" in err_msg.lower():
                        embedding_warning = "Embedding API quota exceeded. Document indexed for keyword search only. Vector search will not work until quota resets (usually in 24h)."
                    else:
                        embedding_warning = f"Embedding failed ({err_msg[:120]}). Document indexed for keyword search only."
                    logging.warning(f"Embedding skipped: {err_msg}")

            # Step 4: Build processed chunks (with or without embeddings)
            processed_chunks = []
            for i, chunk_text_val in enumerate(text_chunks):
                chunk_data = {"text": chunk_text_val}
                if i < len(embeddings):
                    chunk_data["embedding"] = embeddings[i]
                processed_chunks.append(chunk_data)

            # Step 5: Save to vector database
            db.add_document(doc_id, filename, processed_chunks)
            
            response = {
                "success": True, 
                "document": {
                    "id": doc_id,
                    "filename": filename,
                    "chunks": len(processed_chunks),
                    "embedding_mode": embedding_mode
                }
            }
            if embedding_warning:
                response["warning"] = embedding_warning
            return jsonify(response)
            
        except Exception as e:
            logging.error(f"Error indexing file {filename}: {str(e)}")
            # Cleanup saved file if failed
            if os.path.exists(file_path):
                os.remove(file_path)
            return jsonify({"success": False, "error": str(e)}), 500


@app.route('/api/documents/<doc_id>', methods=['DELETE'])
def delete_document(doc_id):
    """
    Deletes a document and its chunks from the database index, and removes raw file.
    """
    try:
        # Find document name first
        filename = None
        for doc in db.get_documents():
            if doc["id"] == doc_id:
                filename = doc["filename"]
                break
        
        if not filename:
            return jsonify({"success": False, "error": "Document not found"}), 404
        
        # Remove from index
        db.remove_document(doc_id)
        
        # Remove raw file from disk
        file_path = os.path.join(rag_engine.DATA_DIR, f"{doc_id}_{filename}")
        if os.path.exists(file_path):
            os.remove(file_path)
            
        return jsonify({"success": True, "message": f"Successfully deleted {filename}"})
    except Exception as e:
        logging.error(f"Error deleting document {doc_id}: {str(e)}")
        return jsonify({"success": False, "error": str(e)}), 500

# ----------------------------------------------------
# Query & Retrieval RAG API
# ----------------------------------------------------

@app.route('/api/query', methods=['POST'])
def query_rag():
    """
    RAG Endpoint. Receives the query, retrieves matching chunks, 
    and sends chunks + prompt to selected LLM to generate response.
    """
    data = request.json or {}
    query = data.get('query', '')
    provider = data.get('provider', 'offline')
    api_key = data.get('api_key', '')
    search_type = data.get('search_type', 'keyword') # 'keyword' (TF-IDF) or 'vector' (Cosine similarity)
    top_k = int(data.get('top_k', 3))
    temperature = float(data.get('temperature', 0.7))
    model = data.get('model', None)

    # Fall back to environment keys if none passed or placeholder passed
    if not api_key or api_key == "DEFAULT_PLACEHOLDER_KEY":
        if provider == 'gemini':
            api_key = os.getenv("GEMINI_API_KEY", "")
        elif provider == 'openai':
            api_key = os.getenv("OPENAI_API_KEY", "")

    if not query:
        return jsonify({"success": False, "error": "Query string is empty"}), 400

    try:
        # Step 1: Retrieval
        context_chunks = []
        actual_search_type = search_type
        
        if search_type == 'vector':
            if provider == 'offline' or not api_key:
                return jsonify({
                    "success": False, 
                    "error": "Vector search requires an API key and online provider (Gemini/OpenAI)."
                }), 400
            
            try:
                # Embed the query
                query_vector = rag_engine.get_embedding(query, provider, api_key)
                # Find closest vectors
                context_chunks = db.search_vector(query_vector, top_k)
                # If no chunks have embeddings, fall back to keyword
                if not context_chunks:
                    logging.info("No vector-embedded chunks found, falling back to keyword search.")
                    context_chunks = db.search_keyword(query, top_k)
                    actual_search_type = 'keyword'
            except Exception as emb_err:
                err_msg = str(emb_err)
                if "RESOURCE_EXHAUSTED" in err_msg or "quota" in err_msg.lower():
                    # Quota exceeded — silently fall back to keyword search
                    logging.warning(f"Query embedding quota exceeded, falling back to keyword search: {err_msg[:120]}")
                    context_chunks = db.search_keyword(query, top_k)
                    actual_search_type = 'keyword'
                else:
                    raise  # re-raise unexpected errors
        else:
            # Keyword / TF-IDF Search
            context_chunks = db.search_keyword(query, top_k)
            actual_search_type = 'keyword'

        # Extract only chunk metadata/contents for LLM
        retrieved_chunks = [item["chunk"] for item in context_chunks]
        # Store corresponding scores alongside
        scores = [item["score"] for item in context_chunks]

        # Step 2: Generation
        if retrieved_chunks:
            answer = rag_engine.generate_answer(
                query=query,
                context_chunks=retrieved_chunks,
                provider=provider,
                api_key=api_key,
                model_name=model,
                temperature=temperature
            )
        else:
            answer = ("No documents are currently indexed in your database. "
                      "Please upload files in the left sidebar first to query the database.")

        # Construct final payload
        response_payload = {
            "success": True,
            "answer": answer,
            "search_type_used": actual_search_type,
            "citations": [
                {
                    "filename": rc["filename"],
                    "chunk_index": rc["chunk_index"],
                    "text": rc["text"],
                    "score": round(score, 4)
                }
                for rc, score in zip(retrieved_chunks, scores)
            ]
        }

        
        return jsonify(response_payload)

    except Exception as e:
        logging.error(f"Error during RAG query processing: {str(e)}")
        return jsonify({"success": False, "error": str(e)}), 500


if __name__ == '__main__':
    # Run server on port 5000
    logging.info("Starting InterviewPrep AI RAG Backend server...")
    import webbrowser
    if not os.environ.get("WERKZEUG_RUN_MAIN"):
        webbrowser.open("http://127.0.0.1:5000")
    app.run(host='127.0.0.1', port=5000, debug=True)
