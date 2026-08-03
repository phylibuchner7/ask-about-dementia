# Ask About Dementia

Ask about dementia and Alzheimer's, sourced from NIA.gov

## About

This project is an AI-powered Q&A assistant. It answers general questions about dementia and Alzheimer's disease.

The system uses a Retrieval-Augmented Generation (RAG) pipeline. Content is sourced from National Institute on Aging (NIA.gov) articles, covering topics such as symptoms, causes, diagnosis, caregiving, and safety. This content is broken into chunks and converted into embeddings.

When a user asks a question, the system retrieves the most relevant chunks. It then uses the retrieved chunks to generate a grounded, accurate answer, rather than relying on the model's general knowledge alone.

**This assistant is intended for general education only. It is not a substitute for professional medical advice. Users are encouraged to consult a healthcare provider for personal concerns.**

## Tech Stack

- Python
- OpenAI API (embeddings + chat completions)
- Gradio (user interface)
- BeautifulSoup (data collection)
