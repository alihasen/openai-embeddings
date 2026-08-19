from openai import OpenAI
import numpy as np

client = OpenAI()

sentences = [
    "I am happy today",
    "I feel glad right now",
    "I am sad today",
    "The server returned a 500 error",
    "I am going to sleep",
    "आज मैं खुश हूँ।",
    "I am happy today"
]

r = client.embeddings.create(
    model="text-embedding-3-small",
    input=sentences
)

vecs = np.array([d.embedding for d in r.data])

query = vecs[0]
print(len(vecs[0]))
for i in range(1, len(sentences)):
    score = float(np.dot(query, vecs[i]))
    print(f"{score:.3f}   {sentences[i]}")