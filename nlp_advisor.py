# np_adviser.py
import os
import pandas as pd
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from fastapi import FastAPI, HTTPException, Form
from pydantic import BaseModel
import subprocess
from threading import Thread
from queue import Queue, Empty
import logging
import pickle
import platform
import re

# -----------------------------
# Logging setup
# -----------------------------
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')

# -----------------------------
# FastAPI app
# -----------------------------
app = FastAPI(title="Krishi Sahyog AI")

# -----------------------------
# Data Models
# -----------------------------
class Query(BaseModel):
    question: str

# -----------------------------
# Data paths
# -----------------------------
FARMER_DATA_PATH = "data/farmer_advisor_dataset.csv"
MARKET_DATA_PATH = "data/market_researcher_dataset.csv"

# -----------------------------
# Ollama Config
# -----------------------------
def get_ollama_path():
    system = platform.system()
    if system == "Windows":
        path = r"C:\Users\prach\AppData\Local\Programs\Ollama\ollama.exe"
    elif system == "Darwin":  # macOS
        path = "/usr/local/bin/ollama"
    else:  # Linux / other
        path = "/usr/local/bin/ollama"

    if not os.path.isfile(path):
        logging.error(f"Ollama executable not found at: {path}")
        raise FileNotFoundError(f"Ollama executable not found at: {path}")
    return path

OLLAMA_PATH = get_ollama_path()
OLLAMA_MODEL = "llama3.1:latest"

# -----------------------------
# Load datasets
# -----------------------------
def load_farmer_data():
    return pd.read_csv(FARMER_DATA_PATH)

def load_market_data():
    return pd.read_csv(MARKET_DATA_PATH)

# -----------------------------
# Sentence-Transformer
# -----------------------------
logging.info("Loading sentence-transformer model...")
embedder = SentenceTransformer("models/all-MiniLM-L6-v2")
logging.info("Model loaded successfully.")

# -----------------------------
# FAISS Index Preparation
# -----------------------------
def prepare_faiss_index(df):
    combined = df.astype(str).agg(" ".join, axis=1).values
    embeddings = embedder.encode(combined, convert_to_numpy=True)
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(np.array(embeddings).astype('float32'))
    return index, combined

def load_or_build_index(df, cache_prefix):
    index_file = f"{cache_prefix}_index.pkl"
    combined_file = f"{cache_prefix}_combined.pkl"

    if os.path.exists(index_file) and os.path.exists(combined_file):
        logging.info(f"Loading cached FAISS index for {cache_prefix}...")
        with open(index_file, "rb") as f:
            index = pickle.load(f)
        with open(combined_file, "rb") as f:
            combined = pickle.load(f)
    else:
        logging.info(f"Building FAISS index for {cache_prefix}...")
        index, combined = prepare_faiss_index(df)
        with open(index_file, "wb") as f:
            pickle.dump(index, f)
        with open(combined_file, "wb") as f:
            pickle.dump(combined, f)

    return index, combined

def retrieve_similar_context(query, index, combined_texts, k=3):
    query_vec = embedder.encode([query], convert_to_numpy=True)
    distances, indices = index.search(np.array(query_vec).astype('float32'), k)
    return [combined_texts[i] for i in indices[0]]

# -----------------------------
# Run Ollama safely
# 
# -----------------------------
# Run Ollama safely
# -----------------------------
def run_ollama_sync(prompt, timeout=300):
    try:
        logging.info(f"Running Ollama model {OLLAMA_MODEL}...")
        if platform.system() == "Windows":
            cmd = f'"{OLLAMA_PATH}" run {OLLAMA_MODEL}'
            result = subprocess.run(
                cmd,
                input=prompt + "\n",
                capture_output=True,
                text=True,
                shell=True,
                encoding="utf-8",
                errors="ignore",
                timeout=timeout  # <-- enforce timeout
            )
        else:
            result = subprocess.run(
                [OLLAMA_PATH, "run", OLLAMA_MODEL],
                input=prompt + "\n",
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="ignore",
                timeout=timeout
            )

        if result.returncode != 0:
            logging.error(f"Ollama failed: {result.stderr}")
            return f"Error: Ollama failed. {result.stderr}"

        return result.stdout.strip()
    except subprocess.TimeoutExpired:
        logging.error("Ollama request timed out.")
        return "Error: Ollama request timed out."
    except Exception as e:
        logging.exception("Exception while running Ollama")
        return f"Exception: {e}"


def run_ollama_async(prompt, timeout=300):
    """Run Ollama in a separate thread and return result."""
    queue = Queue()
    def target():
        queue.put(run_ollama_sync(prompt, timeout))
    thread = Thread(target=target)
    thread.start()
    try:
        # Wait a bit longer to avoid race issues
        return queue.get(timeout=timeout + 10)
    except Empty:
        logging.error("Ollama async response timed out.")
        return "Error: Ollama response timed out."


# -----------------------------
# Advisors
# -----------------------------
def ask_ollama_crop_advisor(query):
    context = "\n".join(retrieve_similar_context(query, farmer_index, farmer_combined))
    prompt = f"""
You are an expert crop advisor trained on agricultural datasets.

Relevant Context:
{context}

Farmer asks: "{query}"

Give 1–3 suitable crop suggestions with reasons, based on soil, season, climate, and region.
"""
    return run_ollama_async(prompt, timeout=300)  # <-- increased timeout


def ask_ollama_market_advisor(query):
    context = "\n".join(retrieve_similar_context(query, market_index, market_combined))
    prompt = f"""
You are an expert agricultural market advisor.

Relevant Context:
{context}

User asks: "{query}"

Give insights about demand, pricing, supply chain, competitor analysis, and expected trends.
"""
    return run_ollama_async(prompt, timeout=300)  # <-- increased timeout

# -----------------------------
# Run FastAPI
# -----------------------------
if __name__ == "__main__":
    import uvicorn
    logging.info("Starting FastAPI server at http://127.0.0.1:8000")
    uvicorn.run("nlp_advisor:app", host="127.0.0.1", port=8000, reload=True)
