import requests
import numpy as np
from pathlib import Path

OLLAMA = "http://localhost:11434/api"
EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "qwen3:4b-instruct"

def embed(text: str | list[str]) -> np.ndarray:
    input_value = [text] if isinstance(text, str) else text
    response = requests.post(
        f"{OLLAMA}/embed",
        json={"model": EMBED_MODEL, "input": input_value},
    )
    response.raise_for_status()
    embeddings = response.json()["embeddings"]
    return np.array(embeddings[0] if isinstance(text, str) else embeddings)

def ask_llm(prompt: str):
    response = requests.post(
        f"{OLLAMA}/chat",
        json={
            "model": CHAT_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
        },
    )
    response.raise_for_status()
    return response.json()["message"]["content"]

def retrieve(query: str, chunk_vectors: np.ndarray, chunks: list[str], top_k=3):
    query_vector = embed(query)
    similarities = chunk_vectors @ query_vector
    top_indices = np.argsort(similarities)[-top_k:][::-1]
    return [chunks[i] for i in top_indices]

def main():
    chunks = []
    for file in Path("docs").glob("*.md"):
        chunks += [p.strip() for p in file.read_text().split("\n\n") if p.strip()]    
    
    chunk_vectors = embed(chunks)
    
    while True:
        question = input("Ask :")
        context = retrieve(question, chunk_vectors, chunks)
        print(f"Context:\n{context}\n")
        prompt = f"Answer the question based on the context below:\n\nContext:\n{context}\n\nQuestion: {question}\nAnswer:"
        answer = ask_llm(prompt)
        print(f"Answer: {answer}\n")
   
if __name__ == "__main__":
    main()