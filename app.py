import os
import json
import numpy as np
from numpy.linalg import norm
from openai import OpenAI
import gradio as gr

# STEP 1: Load the API key from an environment variable (set securely on Render, not in this file)
api_key = os.environ.get("OPENAI_API_KEY")
client = OpenAI(api_key=api_key)

# STEP 2: Load your pre-built knowledge base (chunks + embeddings)
with open("dementia_chunks_with_embeddings.json", "r", encoding="utf-8") as f:
    chunks = json.load(f)

# STEP 3: Cosine similarity function (same as in your notebook)
def cosine_similarity(a, b):
    a = np.array(a)
    b = np.array(b)
    return np.dot(a, b) / (norm(a) * norm(b))

# STEP 4: Retrieval function
def retrieve(question, top_n=3):
    question_embedding = client.embeddings.create(
        model="text-embedding-3-small",
        input=question
    ).data[0].embedding

    scored_chunks = []
    for chunk in chunks:
        score = cosine_similarity(question_embedding, chunk["embedding"])
        scored_chunks.append((score, chunk))

    scored_chunks.sort(key=lambda x: x[0], reverse=True)
    return scored_chunks[:top_n]

# STEP 5: Answer generation function
def answer_question(question, top_n=3):
    results = retrieve(question, top_n=top_n)
    context = "\n\n".join([chunk["text"] for score, chunk in results])

    system_prompt = (
        "You are a helpful assistant that answers questions about dementia and "
        "Alzheimer's disease using ONLY the provided context. "
        "If the context doesn't contain enough information to answer, say so honestly. "
        "Always remind the user this is general information, not medical advice, "
        "and that they should consult a doctor for personal concerns."
    )
    user_prompt = f"Context:\n{context}\n\nQuestion: {question}"

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
    )
    return response.choices[0].message.content

# STEP 6: Gradio interface (same as your Colab version)
def chatbot_response(question):
    return answer_question(question)

demo = gr.Interface(
    fn=chatbot_response,
    inputs=gr.Textbox(
        label="Ask a question about dementia or Alzheimer's disease",
        placeholder="e.g. What are the signs of Alzheimer's disease?"
    ),
    outputs=gr.Textbox(label="Answer"),
    title="Ask About Dementia",
    description=(
        "Ask general questions about dementia and Alzheimer's disease, "
        "sourced from NIA.gov. This is not a substitute for medical advice — "
        "please consult a doctor for personal concerns."
    )
)

# STEP 7: Launch — Render provides a PORT environment variable we need to bind to
if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
