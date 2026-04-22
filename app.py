import os
import json
import boto3
import streamlit as st

from langchain_community.embeddings import BedrockEmbeddings
from langchain_community.vectorstores import FAISS

AWS_REGION = os.getenv("AWS_DEFAULT_REGION", "us-east-1")
BUCKET_NAME = os.getenv("BUCKET_NAME")
FOLDER_PATH = "/tmp/"

s3_client = boto3.client("s3", region_name=AWS_REGION)
bedrock_client = boto3.client("bedrock-runtime", region_name=AWS_REGION)

bedrock_embeddings = BedrockEmbeddings(
    model_id="amazon.titan-embed-text-v2:0",
    client=bedrock_client,
)

def load_index():
    faiss_path = f"{FOLDER_PATH}my_faiss.faiss"
    pkl_path = f"{FOLDER_PATH}my_faiss.pkl"

    if os.path.exists(faiss_path):
        os.remove(faiss_path)

    if os.path.exists(pkl_path):
        os.remove(pkl_path)

    s3_client.download_file(
        Bucket=BUCKET_NAME,
        Key="my_faiss.faiss",
        Filename=faiss_path,
    )

    s3_client.download_file(
        Bucket=BUCKET_NAME,
        Key="my_faiss.pkl",
        Filename=pkl_path,
    )

def get_response(vectorstore, question):
    docs = vectorstore.similarity_search(question, k=5)
    context = "\n\n".join([doc.page_content for doc in docs])

    prompt = f"""
You are a helpful assistant.

Use the context below to answer the question.
If you don't know the answer, just say you don't know.
Do not make up an answer.

Context:
{context}

Question:
{question}
"""

    response = bedrock_client.invoke_model(
        modelId="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        contentType="application/json",
        accept="application/json",
        body=json.dumps({
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": 512,
            "temperature": 0.5,
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        })
    )

    result = json.loads(response["body"].read())
    return result["content"][0]["text"]

def main():
    st.header("This is Client Site for Chat with PDF demo using Bedrock, RAG etc")

    try:
        if not BUCKET_NAME:
            st.error("BUCKET_NAME environment variable is not set.")
            return

        load_index()
        st.write("Downloaded FAISS files from S3")

        faiss_index = FAISS.load_local(
            folder_path=FOLDER_PATH,
            index_name="my_faiss",
            embeddings=bedrock_embeddings,
            allow_dangerous_deserialization=True,
        )

        st.success("INDEX IS READY")

        question = st.text_input("Please ask your question")

        if st.button("Ask Question") and question:
            with st.spinner("Querying..."):
                response = get_response(faiss_index, question)
                st.write(response)
                st.success("Done")

    except Exception as e:
        st.error(f"Error: {e}")
        st.exception(e)

if __name__ == "__main__":
    main()