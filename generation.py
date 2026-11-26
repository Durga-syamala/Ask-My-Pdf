
import os
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError(
        "GROQ_API_KEY not found. Please check your .env file."
    )

client = Groq(api_key=api_key)


def generate_answer(question, retrieved_chunks):

    if not retrieved_chunks:
        return "The information is not available in the uploaded documents."

    selected_chunks = retrieved_chunks[:3]

    context = ""

    for i, chunk in enumerate(selected_chunks, start=1):
        content = chunk["text"][:1000]

        context += (
            f"\n[Source {i}]\n"
            f"Document: {chunk['source']}\n"
            f"Page: {chunk['page']}\n"
            f"Content: {content}\n"
        )

    try:
        response = client.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a document question-answering assistant. "
                        "Answer only using the provided context. "
                        "Do not invent information. "
                        "If the answer is unavailable, say: "
                        "'The information is not available in the uploaded documents.' "
                        "Cite sources using [Source 1], [Source 2], etc. "
                        "Keep answers clear and concise."
                    )
                },
                {
                    "role": "user",
                    "content": (
                        f"Context:\n{context}\n\n"
                        f"Question:\n{question}"
                    )
                }
            ],
            temperature=0,
            max_tokens=300
        )

        answer = response.choices[0].message.content

        if not answer:
            return "No answer was generated."

        return answer

    except Exception as error:
        print("Generation Error:", error)
        return "Unable to generate an answer. Please try again."
