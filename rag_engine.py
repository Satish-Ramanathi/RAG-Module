import os
import json
import math
import re
import csv
import requests

# Set up paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if os.environ.get("VERCEL"):
    DATA_DIR = "/tmp/data"
    DB_DIR = "/tmp/db"
else:
    DATA_DIR = os.path.join(BASE_DIR, 'data')
    DB_DIR = os.path.join(BASE_DIR, 'db')

# Ensure directories exist
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(DB_DIR, exist_ok=True)

DB_PATH = os.path.join(DB_DIR, 'vector_db.json')

# ----------------------------------------------------
# 1. Document Loaders & Chunking
# ----------------------------------------------------

def load_document(file_path):
    """
    Loads text content from a file depending on its extension.
    """
    ext = os.path.splitext(file_path)[1].lower()
    content = ""

    if ext == '.txt' or ext == '.md':
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            content = f.read()

    elif ext == '.csv':
        rows = []
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            reader = csv.reader(f)
            for row in reader:
                rows.append(" | ".join(row))
        content = "\n".join(rows)

    elif ext == '.json':
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            try:
                data = json.load(f)
                content = json.dumps(data, indent=2)
            except Exception:
                f.seek(0)
                content = f.read()

    elif ext == '.pdf':
        try:
            from pypdf import PdfReader
            reader = PdfReader(file_path)
            pages_text = []
            for page in reader.pages:
                text = page.extract_text()
                if text:
                    pages_text.append(text)
            content = "\n".join(pages_text)
        except ImportError:
            content = f"[Error: pypdf not installed. Could not extract text from PDF: {os.path.basename(file_path)}]"
        except Exception as e:
            content = f"[Error reading PDF: {str(e)}]"

    else:
        # Fallback to plain text
        try:
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()
        except Exception:
            content = f"[Unsupported file type and text load failed for: {os.path.basename(file_path)}]"

    return content.strip()


def chunk_text(text, chunk_size=500, chunk_overlap=100):
    """
    Splits text into chunks of roughly `chunk_size` characters, 
    with a sliding overlap of `chunk_overlap` characters.
    Splits are made intelligently on paragraph/sentence bounds when possible.
    """
    if not text:
        return []

    # Clean up excess whitespace
    text = re.sub(r'\s+', ' ', text)
    
    chunks = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = start + chunk_size
        
        # If we are not at the end of the text, try to find a natural boundary (e.g. space, period)
        if end < text_len:
            # Look backwards up to chunk_size // 4 characters for a sentence boundary or space
            lookback = chunk_size // 4
            boundary = -1
            
            # Look for sentence boundary
            for i in range(end, max(start, end - lookback), -1):
                if text[i] in ('.', '?', '!'):
                    boundary = i + 1  # include punctuation
                    break
            
            # If no sentence boundary, look for space
            if boundary == -1:
                for i in range(end, max(start, end - lookback), -1):
                    if text[i] == ' ':
                        boundary = i
                        break
            
            if boundary != -1:
                end = boundary

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
            
        # Move forward by size minus overlap
        start = end - chunk_overlap
        if start >= text_len or end >= text_len:
            break
            
        # Safety catch if overlap is too large
        if start <= end - chunk_size:
            start = end

    return chunks

# ----------------------------------------------------
# 2. Local TF-IDF Search Engine
# ----------------------------------------------------

class TFIDFEngine:
    """
    A pure Python implementation of a TF-IDF retrieval system.
    Requires no external dependencies.
    """
    STOPWORDS = set([
        "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", 
        "any", "are", "arent", "as", "at", "be", "because", "been", "before", "being", 
        "below", "between", "both", "but", "by", "cant", "cannot", "could", "couldnt", 
        "did", "didnt", "do", "does", "doesnt", "doing", "dont", "down", "during", 
        "each", "few", "for", "from", "further", "had", "hadnt", "has", "hasnt", "have", 
        "havent", "having", "he", "hed", "hell", "hes", "her", "here", "heres", "hers", 
        "herself", "him", "himself", "his", "how", "hows", "i", "id", "ill", "im", "ive", 
        "if", "in", "into", "is", "isnt", "it", "its", "itself", "lets", "me", "more", 
        "most", "mustnt", "my", "myself", "no", "nor", "not", "of", "off", "on", "once", 
        "only", "or", "other", "ought", "our", "ours", "ourselves", "out", "over", "own", 
        "same", "shant", "she", "shed", "shell", "shes", "should", "shouldnt", "so", 
        "some", "such", "than", "that", "thats", "the", "their", "theirs", "them", 
        "themselves", "then", "there", "theres", "these", "they", "theyd", "theyll", 
        "theyre", "theyve", "this", "those", "through", "to", "too", "under", "until", 
        "up", "very", "was", "wasnt", "we", "wed", "well", "were", "weve", "werent", 
        "what", "whats", "when", "whens", "where", "wheres", "which", "while", "who", 
        "whos", "whom", "why", "whys", "with", "wont", "would", "wouldnt", "you", "youd", 
        "youll", "youre", "youve", "your", "yours", "yourself", "yourselves"
    ])

    @staticmethod
    def tokenize(text):
        # Normalize and find all alphanumeric words
        words = re.findall(r'\b\w+\b', text.lower())
        return [w for w in words if w not in TFIDFEngine.STOPWORDS]

    def __init__(self, chunks=None):
        self.doc_frequencies = {} # term -> number of documents containing term
        self.doc_tfs = []         # list of dicts containing term frequency for each document
        self.doc_magnitudes = []  # magnitude of each document vector for cosine similarity
        self.num_docs = 0
        self.chunks = []          # store raw chunk metadata

        if chunks:
            self.fit(chunks)

    def fit(self, chunks):
        """
        Fits TF-IDF weights on a list of chunks.
        Each chunk is expected to be a dict: {"text": str, "metadata": dict}
        """
        self.chunks = chunks
        self.num_docs = len(chunks)
        self.doc_frequencies = {}
        self.doc_tfs = []
        self.doc_magnitudes = []

        # Step 1: Count Term Frequencies for each document and document frequencies
        for chunk in chunks:
            tokens = self.tokenize(chunk["text"])
            tf = {}
            for token in tokens:
                tf[token] = tf.get(token, 0) + 1
            
            self.doc_tfs.append(tf)
            
            # Increment document frequencies (how many unique docs have the token)
            for token in tf.keys():
                self.doc_frequencies[token] = self.doc_frequencies.get(token, 0) + 1

        # Step 2: Compute magnitudes of TF-IDF vectors for cosine normalization
        for i in range(self.num_docs):
            tf = self.doc_tfs[i]
            sum_squares = 0.0
            for term, count in tf.items():
                # TF: raw term count
                # IDF: log(N / (df + 1)) + 1
                df = self.doc_frequencies.get(term, 0)
                idf = math.log(self.num_docs / (df + 1.0)) + 1.0
                tfidf_val = count * idf
                sum_squares += tfidf_val ** 2
            self.doc_magnitudes.append(math.sqrt(sum_squares))

    def search(self, query, top_k=3):
        """
        Returns the top_k chunks matching the query, using TF-IDF cosine similarity.
        """
        if self.num_docs == 0:
            return []

        query_tokens = self.tokenize(query)
        if not query_tokens:
            # Fallback if query has no non-stopwords: return first top_k chunks
            return [{"chunk": self.chunks[i], "score": 0.0} for i in range(min(top_k, self.num_docs))]

        # Compute query TF
        query_tf = {}
        for token in query_tokens:
            query_tf[token] = query_tf.get(token, 0) + 1

        # Compute query TF-IDF vector & magnitude
        query_vector = {}
        query_sum_squares = 0.0
        for term, count in query_tf.items():
            # If the term is completely unseen in the corpus, its df = 0, idf = log(N / 1) + 1
            df = self.doc_frequencies.get(term, 0)
            idf = math.log(self.num_docs / (df + 1.0)) + 1.0
            val = count * idf
            query_vector[term] = val
            query_sum_squares += val ** 2
        
        query_magnitude = math.sqrt(query_sum_squares)
        if query_magnitude == 0:
            return [{"chunk": self.chunks[i], "score": 0.0} for i in range(min(top_k, self.num_docs))]

        results = []
        for i in range(self.num_docs):
            doc_tf = self.doc_tfs[i]
            doc_magnitude = self.doc_magnitudes[i]
            
            if doc_magnitude == 0:
                similarity = 0.0
            else:
                # Dot product
                dot_product = 0.0
                for term, q_val in query_vector.items():
                    if term in doc_tf:
                        # doc term weight = tf * idf
                        df = self.doc_frequencies.get(term, 0)
                        idf = math.log(self.num_docs / (df + 1.0)) + 1.0
                        d_val = doc_tf[term] * idf
                        dot_product += q_val * d_val
                
                similarity = dot_product / (query_magnitude * doc_magnitude)
            
            results.append({
                "chunk": self.chunks[i],
                "score": float(similarity)
            })

        # Sort by similarity score descending
        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:top_k]

# ----------------------------------------------------
# 3. Vector Database with API Embeddings
# ----------------------------------------------------

class VectorDB:
    """
    Manages vector storage and indexing in a local JSON file.
    Calculates cosine similarity in pure Python.
    """
    def __init__(self, db_path=DB_PATH):
        self.db_path = db_path
        self.data = {"documents": {}, "chunks": []}
        self.load()

    def load(self):
        if os.path.exists(self.db_path):
            try:
                with open(self.db_path, 'r', encoding='utf-8') as f:
                    self.data = json.load(f)
            except Exception:
                self.data = {"documents": {}, "chunks": []}
        else:
            self.data = {"documents": {}, "chunks": []}

    def save(self):
        with open(self.db_path, 'w', encoding='utf-8') as f:
            json.dump(self.data, f, indent=2)

    def add_document(self, doc_id, filename, chunks):
        """
        Stores metadata of document, and all of its chunks.
        chunks: List of dicts, e.g., [{"text": "...", "embedding": [...]}]
        """
        self.data["documents"][doc_id] = {
            "filename": filename,
            "chunk_count": len(chunks)
        }
        
        # Add to flat list, tracking doc source
        for idx, chunk in enumerate(chunks):
            self.data["chunks"].append({
                "doc_id": doc_id,
                "filename": filename,
                "chunk_index": idx,
                "text": chunk["text"],
                "embedding": chunk.get("embedding", None) # can be None for offline
            })
        self.save()

    def remove_document(self, doc_id):
        if doc_id in self.data["documents"]:
            del self.data["documents"][doc_id]
            # Keep only chunks that don't belong to deleted document
            self.data["chunks"] = [c for c in self.data["chunks"] if c["doc_id"] != doc_id]
            self.save()
            return True
        return False

    def get_documents(self):
        return [
            {"id": doc_id, "filename": info["filename"], "chunks": info["chunk_count"]}
            for doc_id, info in self.data["documents"].items()
        ]

    def search_vector(self, query_vector, top_k=3):
        """
        Returns top_k chunks based on cosine similarity with query_vector.
        """
        chunks_with_embeddings = [c for c in self.data["chunks"] if c.get("embedding") is not None]
        if not chunks_with_embeddings:
            return []

        q_mag = math.sqrt(sum(v**2 for v in query_vector))
        if q_mag == 0:
            return [{"chunk": c, "score": 0.0} for c in chunks_with_embeddings[:top_k]]

        results = []
        for chunk in chunks_with_embeddings:
            c_vector = chunk["embedding"]
            c_mag = math.sqrt(sum(v**2 for v in c_vector))
            
            if c_mag == 0:
                similarity = 0.0
            else:
                dot_product = sum(q * c for q, c in zip(query_vector, c_vector))
                similarity = dot_product / (q_mag * c_mag)
            
            # Make a copy without the heavy embedding vector to return to client
            chunk_copy = {k: v for k, v in chunk.items() if k != "embedding"}
            results.append({
                "chunk": chunk_copy,
                "score": float(similarity)
            })

        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:top_k]

    def search_keyword(self, query, top_k=3):
        """
        Returns top_k chunks based on keyword matching (TF-IDF).
        """
        if not self.data["chunks"]:
            return []
        
        # Fit engine on current chunks
        engine = TFIDFEngine(self.data["chunks"])
        results = engine.search(query, top_k=top_k)
        
        # Clean embedding vectors from results for weight reduction
        clean_results = []
        for r in results:
            chunk_copy = {k: v for k, v in r["chunk"].items() if k != "embedding"}
            clean_results.append({
                "chunk": chunk_copy,
                "score": r["score"]
            })
        return clean_results

# ----------------------------------------------------
# 4. LLM API Connections (Gemini / OpenAI)
# ----------------------------------------------------

def make_api_request(url, headers, payload, timeout=15):
    """
    Helper function to make requests and parse detailed error messages from API providers.
    """
    try:
        res = requests.post(url, headers=headers, json=payload, timeout=timeout)
        if res.status_code != 200:
            try:
                error_data = res.json()
                if "error" in error_data:
                    err = error_data["error"]
                    if isinstance(err, dict):
                        # Extract OpenAI/Gemini structured message
                        msg = err.get("message", res.text)
                        status = err.get("status", "")
                        code = err.get("code", "")
                        prefix = f"{status} " if status else (f"{code} " if code else "")
                        raise ValueError(f"{prefix}Error: {msg}")
                    else:
                        raise ValueError(f"API Error: {str(err)}")
            except (ValueError, KeyError, TypeError) as parse_err:
                if isinstance(parse_err, ValueError) and "Error:" in str(parse_err):
                    raise parse_err
            
            res.raise_for_status()
        return res
    except requests.exceptions.RequestException as e:
        raise ValueError(f"Connection failed: {str(e)}")


def get_embedding(text, provider, api_key):
    """
    Fetches the numerical vector embedding for text using the selected API.
    """
    if not api_key:
        raise ValueError("API Key is required for online embedding search.")

    if provider == "gemini":
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:embedContent?key={api_key}"
        headers = {"Content-Type": "application/json"}
        payload = {
            "model": "models/gemini-embedding-001",
            "content": {"parts": [{"text": text}]}
        }
        res = make_api_request(url, headers, payload, timeout=10)
        return res.json()["embedding"]["values"]

    elif provider == "openai":
        url = "https://api.openai.com/v1/embeddings"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }
        payload = {
            "input": text,
            "model": "text-embedding-3-small"
        }
        res = make_api_request(url, headers, payload, timeout=10)
        return res.json()["data"][0]["embedding"]

    else:
        raise ValueError(f"Unknown embedding provider: {provider}")


def get_embeddings_batch(texts, provider, api_key):
    """
    Fetches numerical vector embeddings for a list of texts in a single batch API call.
    """
    if not api_key:
        raise ValueError("API Key is required for online embedding search.")

    if not texts:
        return []

    if provider == "gemini":
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:batchEmbedContents?key={api_key}"
        headers = {"Content-Type": "application/json"}
        payload = {
            "requests": [
                {
                    "model": "models/gemini-embedding-001",
                    "content": {"parts": [{"text": t}]}
                }
                for t in texts
            ]
        }
        res = make_api_request(url, headers, payload, timeout=20)
        embeddings = [item["values"] for item in res.json()["embeddings"]]
        return embeddings

    elif provider == "openai":
        url = "https://api.openai.com/v1/embeddings"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }
        payload = {
            "input": texts,
            "model": "text-embedding-3-small"
        }
        res = make_api_request(url, headers, payload, timeout=20)
        embeddings = [item["embedding"] for item in res.json()["data"]]
        return embeddings

    else:
        raise ValueError(f"Unknown embedding provider: {provider}")


def generate_answer(query, context_chunks, provider, api_key, model_name=None, temperature=0.7):
    """
    Constructs a RAG prompt and requests an answer from the selected LLM.
    If offline (no provider/api_key), returns a mock/rule-based answer.
    """
    # Build prompt context
    context_text = "\n\n".join([
        f"--- START SOURCE: {c['filename']} (Chunk #{c['chunk_index']}) ---\n{c['text']}\n--- END SOURCE ---"
        for c in context_chunks
    ])

    system_instruction = (
        "You are InterviewPrep AI, a helpful RAG mentor assistant. "
        "Answer the user's question accurately using ONLY the provided sources below. "
        "If you don't know the answer or the context doesn't support it, state that the context "
        "contains insufficient information and provide the best general answer while identifying it as such. "
        "Keep your tone educational, professional, and structured. Explain key concepts clearly."
    )

    prompt = (
        f"{system_instruction}\n\n"
        f"CONTEXT FILES:\n{context_text}\n\n"
        f"USER QUESTION: {query}\n\n"
        f"YOUR ANSWER (refer to sources by filename where applicable):"
    )

    # 1. Fallback Mock / Offline response
    if not api_key or provider == "offline":
        sources_list = ", ".join(list(set(c['filename'] for c in context_chunks)))
        mock_response = (
            f"**[OFFLINE MODE - NO API KEY DETECTED]**\n\n"
            f"I have successfully searched your database and retrieved {len(context_chunks)} relevant chunk(s) "
            f"from the files: *{sources_list}*.\n\n"
            f"**Here is the retrieved text matching your query:**\n"
        )
        for i, c in enumerate(context_chunks):
            mock_response += f"\n> **From {c['filename']} (Chunk #{c['chunk_index']}):**\n> {c['text']}\n"
            
        mock_response += (
            f"\n*Note: To receive a synthesized response generated by a Large Language Model, "
            f"please open the settings panel and enter a valid API Key for Gemini or OpenAI.*"
        )
        return mock_response

    # 2. Gemini API Call
    if provider == "gemini":
        model = model_name or "gemini-3.5-flash"
        if model in ("gemini-1.5-flash", "gemini-2.0-flash", "gemini-2.5-flash", "gemini-flash-latest", "gemini-1.5-pro", "gemini-pro-latest", "gemini-3.1-pro-preview"):
            model = "gemini-3.5-flash"
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
        headers = {"Content-Type": "application/json"}
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": temperature
            }
        }
        res = make_api_request(url, headers, payload, timeout=20)
        
        try:
            return res.json()["candidates"][0]["content"]["parts"][0]["text"]
        except (KeyError, IndexError) as e:
            raise ValueError(f"Failed to parse Gemini response: {res.text}") from e

    # 3. OpenAI API Call
    elif provider == "openai":
        model = model_name or "gpt-4o-mini"
        url = "https://api.openai.com/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": f"CONTEXT:\n{context_text}\n\nQUESTION: {query}"}
            ],
            "temperature": temperature
        }
        res = make_api_request(url, headers, payload, timeout=20)
        
        try:
            return res.json()["choices"][0]["message"]["content"]
        except (KeyError, IndexError) as e:
            raise ValueError(f"Failed to parse OpenAI response: {res.text}") from e

    else:
        raise ValueError(f"Unsupported LLM provider: {provider}")
