import os
import streamlit as st
import pinecone
from agentic_doc.parse import parse
import google.generativeai as genai
from dotenv import load_dotenv
import textwrap
import base64

# -----------------------------
# Load environment variables
# -----------------------------
load_dotenv()
LANDINGAI_KEY = os.getenv("VISION_AGENT_API_KEY")
PINECONE_KEY = os.getenv("PINECONE_API_KEY")
GEMINI_KEY = os.getenv("GEMINI_API_KEY")

os.environ["VISION_AGENT_API_KEY"] = LANDINGAI_KEY

# -----------------------------
# Initialize Pinecone
# -----------------------------
pc = pinecone.Pinecone(api_key=PINECONE_KEY)
INDEX_NAME = "medical-records"

if INDEX_NAME not in pc.list_indexes().names():
    pc.create_index(
        name=INDEX_NAME,
        dimension=768,  # Gemini embedding size
        metric="cosine"
    )

index = pc.Index(INDEX_NAME)

# -----------------------------
# Initialize Gemini
# -----------------------------
genai.configure(api_key=GEMINI_KEY)
embed_model = "models/text-embedding-004"
chat_model = "gemini-1.5-flash"

# -----------------------------
# Utility functions
# -----------------------------
def embed_text(text: str):
    resp = genai.embed_content(model=embed_model, content=text)
    return resp["embedding"]

def chunk_text(text: str, max_chars: int = 500):
    return textwrap.wrap(text, width=max_chars)

def query_pinecone(question: str, patient_name: str, top_k: int = 3):
    q_emb = embed_text(question)
    results = index.query(
        vector=q_emb,
        top_k=top_k,
        include_metadata=True,
        filter={"patient_name": patient_name}
    )
    return results

def ask_gemini(question: str, context: str):
    prompt = f"""
    You are a medical assistant. Answer the user's question using the following medical record context.
    
    Context:
    {context}
    
    Question: {question}
    
    Answer:
    """
    response = genai.GenerativeModel(chat_model).generate_content(prompt)
    return response.text

# -----------------------------
# Main Area UI
# -----------------------------
st.title("Medical Assistant")

# Keep track of patients list
if "patients" not in st.session_state:
    st.session_state.patients = []

# File upload
uploaded_file = st.file_uploader("Upload a Medical Record (Image/PDF)", type=["png", "jpg", "jpeg", "pdf"])

# -----------------------------
# Display uploaded file and extracted text
# -----------------------------
if uploaded_file:
    os.makedirs("uploads", exist_ok=True)
    file_path = os.path.join("uploads", uploaded_file.name)
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    # Derive patient name from file name (before extension)
    patient_name = os.path.splitext(uploaded_file.name)[0]

    # Add to session_state patients list if new
    if patient_name not in st.session_state.patients:
        st.session_state.patients.append(patient_name)

    # Show uploaded file
    st.subheader("Uploaded File")
    if uploaded_file.type == "application/pdf":
        st.write("PDF uploaded")
        # Provide a download/open button for PDF
        st.download_button(
            label="Open PDF",
            data=uploaded_file,
            file_name=uploaded_file.name,
            mime="application/pdf"
        )
    else:
        st.image(uploaded_file, caption="Uploaded Image", use_container_width=True)

    # Extracted text
    st.subheader("Extracted Text")
    with st.spinner("Extracting with OCR..."):
        result = parse(file_path)
        full_text = result[0].markdown
        st.markdown(full_text)

    # Chunk text and store in Pinecone
    with st.spinner("Storing in Pinecone (chunked)..."):
        chunks = chunk_text(full_text, max_chars=500)
        for i, chunk in enumerate(chunks):
            emb = embed_text(chunk)
            index.upsert([
                (
                    f"{patient_name}_chunk{i}",
                    emb,
                    {"text": chunk, "patient_name": patient_name}
                )
            ])
    #st.success(f"Stored {len(chunks)} chunks for patient: {patient_name}")

# -----------------------------
# Question Answering Section
# -----------------------------
st.subheader("Ask Questions from Medical Records")

# Patient selection dropdown
if st.session_state.patients:
    selected_patient = st.selectbox("Select Patient:", st.session_state.patients)
else:
    selected_patient = None

# Question input
question = st.text_input("Enter your medical question:")

if question and selected_patient:
    with st.spinner("Searching records and generating answer..."):
        results = query_pinecone(question, selected_patient, top_k=3)
        context = " ".join([m["metadata"]["text"] for m in results["matches"]])

        # Print retrieved chunks in terminal
        print(f"\n--- Retrieved Chunks for {selected_patient} ---")
        for i, match in enumerate(results["matches"]):
            print(f"Chunk {i+1}: {match['metadata']['text']}\n")

        # Ask LLM
        answer = ask_gemini(question, context)

        st.markdown("Answer")
        st.write(answer)

        
