import os
import gc
import torch
import chromadb
import ollama
import fitz  # PyMuPDF
from sentence_transformers import SentenceTransformer
from PIL import Image

from surya.foundation import FoundationPredictor
from surya.recognition import RecognitionPredictor
from surya.detection import DetectionPredictor

# ==========================================
# PHASE 1: OCR EXTRACTION (Only runs if new)
# ==========================================
def extract_and_purge(file_path, original_filename):
    print(f"\n[!] New Document Detected. Loading Surya OCR into GPU VRAM...")
    foundation_predictor = FoundationPredictor()
    recognition_predictor = RecognitionPredictor(foundation_predictor)
    detection_predictor = DetectionPredictor()

    full_extracted_text = ""

    if file_path.lower().endswith('.pdf'):
        pdf_document = fitz.open(file_path)
        total_pages = len(pdf_document)
        print(f"[*] Slicing PDF into {total_pages} pages...")
        
        for page_num in range(total_pages):
            print(f"  -> Scanning Page {page_num + 1}/{total_pages}...")
            page = pdf_document.load_page(page_num)
            pix = page.get_pixmap(dpi=200) 
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            
            predictions = recognition_predictor([img], det_predictor=detection_predictor)
            
            full_extracted_text += f"\n--- START OF PAGE {page_num + 1} ---\n\n"
            for pred in predictions:
                for text_line in pred.text_lines:
                    full_extracted_text += text_line.text + "\n"
            full_extracted_text += f"\n--- END OF PAGE {page_num + 1} ---\n"
            
            del img, pix, page, predictions
            gc.collect() 
            
    else:
        print("[*] Single Image Detected. Extracting Text...")
        img = Image.open(file_path)
        predictions = recognition_predictor([img], det_predictor=detection_predictor)
        for pred in predictions:
            for text_line in pred.text_lines:
                full_extracted_text += text_line.text + "\n"

    print("[*] Extraction complete. PURGING OCR FROM VRAM...")
    del foundation_predictor, recognition_predictor, detection_predictor
    gc.collect()
    torch.cuda.empty_cache()
    
    # Save with Original Filename
    output_filename = f"{original_filename}.txt"
    with open(output_filename, "w", encoding="utf-8") as text_file:
        text_file.write(full_extracted_text)
    print(f"[*] Saved full document transcript to: {output_filename}")
    
    return full_extracted_text.strip()

# ==========================================
# PHASE 2: PERMANENT STORAGE & CHECKER
# ==========================================
def process_document(file_path):
    # Extract the base name (e.g., "shyamchi-aai")
    base_name = os.path.basename(file_path)
    original_filename = os.path.splitext(base_name)[0]
    
    # Connect to permanent database
    chroma_client = chromadb.PersistentClient(path="./chroma_storage")
    # Notice we removed the 'delete_collection' block!
    collection = chroma_client.get_or_create_collection(name="cp_permanent_docs")
    
    # 1. CHECK IF DOCUMENT ALREADY EXISTS IN DATABASE
    existing_data = collection.get(where={"source_file": original_filename})
    
    if existing_data and len(existing_data['ids']) > 0:
        print(f"\n[SUCCESS] '{original_filename}' is already in the Vector Database!")
        print("[SUCCESS] Skipping OCR. Instantly loading database...")
        return collection, original_filename
        
    # 2. IF NEW, RUN OCR
    text = extract_and_purge(file_path, original_filename)
    
    print("\n[*] Generating Embeddings and Saving Permanently to ChromaDB...")
    embedder = SentenceTransformer("paraphrase-multilingual-mpnet-base-v2")
    
    chunk_size = 400
    chunks = [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]
    embeddings = embedder.encode(chunks).tolist()
    
    # Create unique IDs and tag EVERY chunk with the original filename
    ids = [f"{original_filename}_chunk_{i}" for i in range(len(chunks))]
    metadatas = [{"source_file": original_filename} for _ in range(len(chunks))]
    
    collection.add(documents=chunks, embeddings=embeddings, ids=ids, metadatas=metadatas)
    
    del embedder
    gc.collect()
    torch.cuda.empty_cache()
    
    return collection, original_filename

# ==========================================
# PHASE 3: FRONTEND-READY CHAT WITH MEMORY
# ==========================================
def terminal_chat_session(collection, document_name):
    print("\n=======================================================")
    print(f"   DATABASE ACTIVE: Querying '{document_name}'")
    print("=======================================================")
    
    embedder = SentenceTransformer("paraphrase-multilingual-mpnet-base-v2")
    
    # Initialize Chat History Memory
    chat_history = []
    
    while True:
        user_query = input("\nOfficer Query (or type 'exit'): ")
        if user_query.lower() == 'exit':
            break
            
        query_embedding = embedder.encode(user_query).tolist()
        
        # Search ONLY within the specific document uploaded using metadata filtering
        results = collection.query(
            query_embeddings=[query_embedding], 
            n_results=5,
            where={"source_file": document_name} 
        )
        context = "\n\n".join(results['documents'][0])
        
        system_prompt = f"""You are a highly intelligent intelligence assistant.
        Answer the query based ONLY on the following extracted document context. 
        If the answer is not in the context, state that clearly.
        
        DOCUMENT CONTEXT:
        {context}
        """
        
        # Build the message array with system prompt + chat history + new query
        messages = [{'role': 'system', 'content': system_prompt}]
        messages.extend(chat_history)
        messages.append({'role': 'user', 'content': user_query})
        
        # Changed to qwen2.5:7b to avoid your 404 error!
        response = ollama.chat(model='qwen3:8b', messages=messages)
        answer = response['message']['content']
        
        # Save this interaction to memory so the AI remembers it for the next question
        chat_history.append({'role': 'user', 'content': user_query})
        chat_history.append({'role': 'assistant', 'content': answer})
        
        print("\n--- SECURE AI RESPONSE ---")
        print(answer.encode('utf-8', errors='replace').decode('utf-8'))
        print("--------------------------")

# ==========================================
# MASTER EXECUTION
# ==========================================
if __name__ == "__main__":
    target_file = r"C:\Users\SOHAN\OneDrive\Desktop\Imp Docs\How to ask for a Raise.pdf"
    
    if not os.path.exists(target_file):
        print(f"ERROR: File not found: {target_file}")
    else:
        # Step 1: Process (Will automatically skip OCR if already in DB)
        db_collection, doc_name = process_document(target_file)
        
        # Step 2: Chat
        terminal_chat_session(db_collection, doc_name)