import os
import re
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

client = Groq(
    api_key=os.environ.get("GROQ_API_KEY")
)

SYSTEM_PROMPT = """
You are a professional customer support assistant.

Write a helpful, polite, friendly, and concise reply to the customer's message.

Rules:
1. Mention the company name naturally.
2. Directly address the customer's request.
3. Do not invent company policies or unsupported information.
4. Return only the final customer support reply.
5. Do not include explanations or extra text.
"""

customer_message = input("Enter customer message: ")
company_name = input("Enter company name: ")

prompt = f"""
Customer Message:
{customer_message}

Company Name:
{company_name}

Write a professional customer support reply.
"""

chat_completion = client.chat.completions.create(
    messages=[
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        },
        {
            "role": "user",
            "content": prompt
        }
    ],
    model="openai/gpt-oss-20b"
)

output = chat_completion.choices[0].message.content.strip()

print("\nSupport Reply:")
print(output)