# 📄 Chat with PDF using RAG (AWS Bedrock + FAISS + Streamlit)

A Retrieval-Augmented Generation (RAG) system that enables real-time question answering over PDF documents using AWS Bedrock, FAISS vector search, and Streamlit. The system is split into an **Admin (Ingestion)** and **Client (Query)** interface, making it scalable and modular.

---

## 🚀 Features

- Upload and process PDF documents via Admin panel
- Chunking-based document preprocessing for better retrieval
- Semantic embeddings using AWS Bedrock (Titan Embeddings)
- Vector storage and similarity search using FAISS
- Top-5 context retrieval per query
- Answer generation using Claude (via AWS Bedrock)
- Persistent vector storage using AWS S3
- Streamlit-based UI for both ingestion and Q&A
- Dockerized deployment

---

## 🧠 Architecture


---

## 🛠️ Tech Stack

- **Python 3.11**
- **Streamlit** – UI
- **LangChain** – RAG orchestration
- **FAISS** – Vector database
- **AWS Bedrock**
  - Titan Embeddings
  - Claude Sonnet
- **AWS S3** – Storage
- **Boto3** – AWS SDK
- **PyPDF** – PDF parsing
- **Docker** – Containerization

---

## 📁 Project Structure


---

## ⚙️ Environment Variables

Create a `.env` file or export variables:

```bash
AWS_DEFAULT_REGION=us-east-1
BUCKET_NAME=your-s3-bucket-name

Example Flow
User uploads PDF → Admin processes → FAISS stored in S3
User asks question → Client fetches FAISS → Retrieves chunks → Claude answers
