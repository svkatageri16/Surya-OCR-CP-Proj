import os
import gc
import torch
import chromadb
import ollama
from sentence_transformers import SentenceTransformer
from PIL import Image

# --- NEW SURYA OCR IMPORTS (v0.17+) ---
from surya.foundation import FoundationPredictor
from surya.recognition import RecognitionPredictor
from surya.detection import DetectionPredictor

# ==========================================
# PHASE 1: THE OCR EXTRACTION (GPU HEAVY)
# ==========================================
def extract_and_purge(image_path):
    print("\n[1/4] Loading Surya OCR into GPU VRAM...")
    
    # 1. Load the Foundation Brain first
    foundation_predictor = FoundationPredictor()
    
    # 2. Hand the Foundation to the Recognizer
    recognition_predictor = RecognitionPredictor(foundation_predictor)
    
    # 3. Load the Detector
    detection_predictor = DetectionPredictor()

    print(f"[2/4] Extracting Text from {image_path}...")
    image = Image.open(image_path)
    
    # The new API auto-detects languages perfectly
    predictions = recognition_predictor([image], det_predictor=detection_predictor)
    
    # Compile the text
    extracted_text = ""
    for pred in predictions:
        for text_line in pred.text_lines:
            extracted_text += text_line.text + "\n"
    
    print("[3/4] Extraction complete. PURGING OCR FROM VRAM...")
    
    # --- THE CRITICAL VRAM PURGE ---
    # Delete all three massive neural networks
    del foundation_predictor, recognition_predictor, detection_predictor
    
    # Force Python and PyTorch to empty the GPU
    gc.collect()
    torch.cuda.empty_cache()
    
    return extracted_text.strip()

# ==========================================
# PHASE 2: STORAGE & EMBEDDING (CPU/RAM)
# ==========================================
def store_data(text):
    print("[4/4] Generating Embeddings and Saving to ChromaDB...")
    # Initialize lightweight embedder
    embedder = SentenceTransformer("paraphrase-multilingual-mpnet-base-v2")
    
    # Setup Chroma
    chroma_client = chromadb.PersistentClient(path="./chroma_storage")
    try:
        chroma_client.delete_collection("offline_docs")
    except:
        pass
    collection = chroma_client.create_collection(name="offline_docs")
    
    # Chunk and store
    chunk_size = 300
    chunks = [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]
    embeddings = embedder.encode(chunks).tolist()
    ids = [f"chunk_{i}" for i in range(len(chunks))]
    
    collection.add(documents=chunks, embeddings=embeddings, ids=ids)
    
    # Purge the embedder from memory just to be safe
    del embedder
    gc.collect()
    torch.cuda.empty_cache()
    
    return collection

# ==========================================
# PHASE 3: THE LLM CHAT (OLLAMA TAKES OVER GPU)
# ==========================================
def chat_loop(collection):
    print("\n=======================================================")
    print("   LOCAL INTELLIGENCE ACTIVE - VRAM FREED FOR LLM      ")
    print("=======================================================")
    
    # We load the embedder one last time to embed the user's questions
    embedder = SentenceTransformer("paraphrase-multilingual-mpnet-base-v2")
    
    while True:
        user_query = input("\nAsk about the document (or type 'exit'): ")
        if user_query.lower() == 'exit':
            break
            
        query_embedding = embedder.encode(user_query).tolist()
        results = collection.query(query_embeddings=[query_embedding], n_results=10)
        context = "\n\n".join(results['documents'][0])
        
        system_prompt = f"""You are an offline intelligence assistant.
        Answer the query based ONLY on the following extracted document context. 
        
        DOCUMENT CONTEXT:
        {context}
        """
        
        # Because we purged PyTorch, Ollama now has the full 6GB of VRAM to run Llama 3 fast
        response = ollama.chat(model='qwen3:8b', messages=[
            {'role': 'system', 'content': system_prompt},
            {'role': 'user', 'content': user_query}
        ])
        
        print("\n--- RESPONSE ---")
        print(response['message']['content'].encode('utf-8', errors='replace').decode('utf-8'))
        print("----------------")

# ==========================================
# MASTER EXECUTION
# ==========================================
if __name__ == "__main__":
    # Point this to your Marathi document
    image_file = r"D:\Downlaods\sample9.png"
    
    if not os.path.exists(image_file):
        print(f"File not found: {image_file}")
    else:
        # Step 1: Extract and kill OCR
        text = extract_and_purge(image_file)
        print(f"\n--- EXTRACTED TEXT PREVIEW ---\n{text}...\n------------------------------\n")
        
        # Step 2: Store
        db_collection = store_data(text)
        
        # Step 3: Chat
        chat_loop(db_collection)