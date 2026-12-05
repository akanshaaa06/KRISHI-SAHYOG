#hello
import sys
import os
import re
import asyncio
import sqlite3
import datetime
import json
from fastapi import FastAPI, Request, Form, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import platform

# --- Add project root to Python path ---
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

# --- Import Agent Functions ---
try:
    import agents.custom_agent as agent
    if not hasattr(agent, 'find_crop_suggestion_with_guidance'):
         raise ImportError("Function 'find_crop_suggestion_with_guidance' not found in agent module.")
    if not hasattr(agent, 'retrieve_context'):
         raise ImportError("Function 'retrieve_context' not found in agent module.")
    FARMER_KB = agent.FARMER_KB
    MARKET_KB = agent.MARKET_KB
    print("Agent module and required functions loaded successfully.")
except ImportError as e:
    print(f"Error importing agent module or required functions: {e}")
    FARMER_KB = []
    MARKET_KB = []
    def retrieve_context(query, kb, top_n=3):
        print("Warning: Using dummy retrieve_context.")
        return "Error: KB retrieval agent not found."
    def find_crop_suggestion_with_guidance(farmer_input_data: list):
        print("Warning: Using dummy find_crop_suggestion_with_guidance.")
        return {"error": "Crop suggestion agent not loaded.", "input": dict(zip(['Soil_pH', 'Soil_Moisture', 'Temperature_C', 'Rainfall_mm'], farmer_input_data))}
    class DummyAgent:
        find_crop_suggestion_with_guidance = find_crop_suggestion_with_guidance
        retrieve_context = retrieve_context
        FARMER_KB = []
        MARKET_KB = []
    agent = DummyAgent()

# --- Initialize FastAPI App ---
app = FastAPI(title="Krishi Sahyog")

# --- Setup Static Files & Templates ---
static_dir = os.path.join(project_root, "static")
templates_dir = os.path.join(project_root, "templates")
if os.path.isdir(static_dir):
     app.mount("/static", StaticFiles(directory=static_dir), name="static")
     print(f"Mounted static directory: {static_dir}")
else:
     print(f"Warning: Static directory not found at expected locations.")
if os.path.isdir(templates_dir):
     templates = Jinja2Templates(directory=templates_dir)
     print(f"Templates directory set to: {templates_dir}")
else:
     print(f"Error: Template directory not found. Exiting.")
     sys.exit(1)

# --- SQLite Database Setup ---
DATABASE_FILE = os.path.join(project_root, "smart_agri.db")
def init_db():
    try:
        conn = sqlite3.connect(DATABASE_FILE)
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS interactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp DATETIME NOT NULL,
                query TEXT NOT NULL,
                context_type TEXT NOT NULL,
                retrieved_context TEXT,
                response_preview TEXT
            )
        """)
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_timestamp ON interactions (timestamp);")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_context_type ON interactions (context_type);")
        conn.commit()
        conn.close()
        print(f"Database '{DATABASE_FILE}' initialized successfully with indexes.")
    except sqlite3.Error as e:
        print(f"Database error during initialization or indexing: {e}")
    except Exception as e:
        print(f"Unexpected error during DB init/indexing: {e}")

def log_interaction(query: str, context_type: str, retrieved_context: str, response_preview: str = ""):
    try:
        conn = sqlite3.connect(DATABASE_FILE)
        cursor = conn.cursor()
        timestamp = datetime.datetime.now()
        cursor.execute("""
            INSERT INTO interactions (timestamp, query, context_type, retrieved_context, response_preview)
            VALUES (?, ?, ?, ?, ?)
        """, (timestamp, query, context_type, retrieved_context, response_preview))
        conn.commit()
        conn.close()
    except sqlite3.Error as e:
        print(f"Database error during logging: {e}")
    except Exception as e:
        print(f"Unexpected error during interaction logging: {e}")

init_db()

# --- Standard Page Routes ---
@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("home.html", {"request": request})

@app.get("/crop_selection", response_class=HTMLResponse)
async def get_crop_selection_form(request: Request):
    return templates.TemplateResponse("crop_selection.html", {"request": request})

@app.get("/farmer_help", response_class=HTMLResponse)
async def farmer_help_page(request: Request):
    return templates.TemplateResponse("farmer_help.html", {"request": request})

@app.get("/marketing_help", response_class=HTMLResponse)
async def market_help_page(request: Request):
    return templates.TemplateResponse("marketing_help.html", {"request": request})

@app.get("/about", response_class=HTMLResponse)
async def about_page(request: Request):
    return templates.TemplateResponse("about.html", {"request": request})

# --- Crop Suggestion Route ---
@app.post("/suggest_crop", response_class=HTMLResponse)
async def suggest_crop_post(
    request: Request,
    soil_ph: float = Form(...),
    soil_moisture: float = Form(...),
    temperature: float = Form(...),
    rainfall: float = Form(...)
):
    query_summary = f"Crop Suggestion Query - pH:{soil_ph}, Moist:{soil_moisture}, Temp:{temperature}, Rain:{rainfall}"
    try:
        farmer_input = [soil_ph, soil_moisture, temperature, rainfall]
        suggestion_data = agent.find_crop_suggestion_with_guidance(farmer_input)
        context_summary = json.dumps(suggestion_data, default=str)
        log_interaction(query=query_summary, context_type='crop_suggestion', retrieved_context=context_summary)
    except Exception as e:
        print(f"Error during crop suggestion processing: {e}")
        suggestion_data = {
            "input": {"Soil_pH": soil_ph, "Soil_Moisture": soil_moisture, "Temperature_C": temperature, "Rainfall_mm": rainfall},
            "found_sustainable": False,
            "found_alternative": False,
            "error": f"An application error occurred: {e}"
        }
        log_interaction(query=query_summary, context_type='crop_suggestion_error', retrieved_context=str(e))
    return templates.TemplateResponse("crop_selection.html", {"request": request, "suggestion": suggestion_data})

# --- Ollama Streaming Setup ---
if platform.system() == "Windows":
    OLLAMA_PATH = r"C:\Users\prach\AppData\Local\Programs\Ollama\ollama.exe"
else:
    OLLAMA_PATH = "/usr/local/bin/ollama"

SPINNER_CHARS = set(['⠁','⠂','⠄','⡀','⢀','⠠','⠐','⠈','⠋','⠙','⠹','⠸','⠼','⠴','⠦','⠧','⠇','⠏'])
def strip_ansi(text: str) -> str:
    return re.sub(r'\x1B\[[0-?]*[ -/]*[@-~]', '', text)

async def stream_query_ollama(prompt: str):
    process = None
    try:
        process = await asyncio.create_subprocess_exec(
            OLLAMA_PATH, "run", "llama2:7b-chat",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        if process.stdin:
            process.stdin.write(prompt.encode("utf-8"))
            await process.stdin.drain()
            process.stdin.close()
        while True:
            char_bytes = await process.stdout.read(1)
            if not char_bytes: break
            try:
                decoded_char = char_bytes.decode("utf-8")
                clean_char = strip_ansi(decoded_char)
                if clean_char and clean_char not in SPINNER_CHARS:
                    yield clean_char
            except UnicodeDecodeError:
                continue
    except FileNotFoundError:
        yield f"[Error: Ollama executable not found at {OLLAMA_PATH}]"
    except Exception as e:
        yield f"[Error: Could not run Ollama - {e}]"
    finally:
        if process:
            if process.stderr:
                try:
                    err = await process.stderr.read()
                    if err: print(f"Ollama stderr: {err.decode(errors='ignore')}")
                except Exception as e_stderr:
                    print(f"Error reading Ollama stderr: {e_stderr}")
            try:
                if process.returncode is None: process.terminate()
                await process.wait()
            except Exception as e_wait:
                print(f"Error terminating Ollama process: {e_wait}")

# --- Streaming Routes ---
@app.post("/farmer_help_stream", response_class=StreamingResponse)
async def farmer_help_stream(request: Request, user_question: str = Form(...)):
    context = agent.retrieve_context(user_question, agent.FARMER_KB, top_n=3)
    log_interaction(query=user_question, context_type='farmer', retrieved_context=str(context))
    prompt = f"""
You are an expert agricultural AI assistant trained on Indian farming data.

Context from dataset:
{context}

Farmer's Query:
"{user_question}"

Based *only* on the provided context and the farmer's query, suggest the best advice, ideal crops, and helpful conditions. If the context seems irrelevant, state that the provided details don't match the query well and offer general advice if possible.
"""
    return StreamingResponse(stream_query_ollama(prompt), media_type="text/plain; charset=utf-8")

@app.post("/marketing_help_stream", response_class=StreamingResponse)
async def marketing_help_stream(request: Request, user_question: str = Form(...)):
    context = agent.retrieve_context(user_question, agent.MARKET_KB, top_n=3)
    log_interaction(query=user_question, context_type='market', retrieved_context=str(context))
    prompt = f"""
You are an expert agriculture market analyst AI trained on market dynamics and economic factors.

Context from market dataset:
{context}

Marketing Query:
"{user_question}"

Based *only* on the provided context and the marketing query, suggest insights, pricing strategies, demand analysis, or market predictions. If the context seems irrelevant, state that the provided details don't match the query well and offer general advice if possible.
"""
    return StreamingResponse(stream_query_ollama(prompt), media_type="text/plain; charset=utf-8")

# --- Run App ---
if __name__ == "__main__":
    import uvicorn
    print(f"Starting Uvicorn server...")
    print(f"Access the application at http://127.0.0.1:8000")
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
