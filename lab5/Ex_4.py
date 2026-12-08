
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq

# Load API key
load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY not found in .env file")

# Initialize Groq model
llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.4
)


# STEP 1: Create structured pitch
def create_structured_pitch(product_idea):

    prompt = f"""
    Convert this product idea into a structured pitch.

    Include these three sections:

    1. Problem:
    What problem does the product solve?

    2. Solution:
    How does the product solve the problem?

    3. Target User:
    Who will use this product?

    Product Idea:
    {product_idea}

    Keep the explanation simple and clear.
    Do not invent unsupported facts.
    """

    response = llm.invoke(prompt)
    return response.content


# STEP 2: Generate investor-style pitch
def generate_investor_pitch(structured_pitch):

    prompt = f"""
    Write a short investor-style pitch paragraph
    using ONLY the structured pitch given below.

    Do not use the original product idea.
    Do not add unsupported facts or statistics.

    Structured Pitch:
    {structured_pitch}

    Write one professional and convincing paragraph.
    """

    response = llm.invoke(prompt)
    return response.content


# MAIN PROGRAM
if __name__ == "__main__":

    print("===== PRODUCT IDEA TO PITCH PIPELINE =====")

    product_idea = input("\nEnter your product idea: ")

    if not product_idea.strip():
        print("Please enter a product idea.")

    else:
        # Step 1
        print("\n===== STEP 1: STRUCTURED PITCH =====")

        structured_pitch = create_structured_pitch(product_idea)
        print(structured_pitch)

        # Step 2
        print("\n===== STEP 2: INVESTOR-STYLE PITCH =====")

        investor_pitch = generate_investor_pitch(structured_pitch)
        print(investor_pitch)

        print("\n===== PIPELINE COMPLETED =====")
