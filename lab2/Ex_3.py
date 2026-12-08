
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
    temperature=0
)


# Function to debug Python code
def debug_code(broken_code, error_message):

    prompt = f"""
    You are a Python Coding Assistant.

    Your task is to debug the given Python code.

    BROKEN CODE:
    {broken_code}

    ERROR MESSAGE:
    {error_message}

    Instructions:
    1. Identify the problem using both inputs.
    2. Correct the Python code.
    3. Keep the original purpose of the code.
    4. Do not add unnecessary features.
    5. Return the answer in exactly this format:

    CORRECTED CODE:
    [Write the complete corrected Python code here]

    EXPLANATION:
    [Explain the correction in one simple sentence]
    """

    response = llm.invoke(prompt)

    return response.content


# Main program
if __name__ == "__main__":

    print("================================")
    print("       PYTHON CODING ASSISTANT")
    print("================================")

    print("\nEnter your broken Python code.")
    print("Type END on a new line when finished.\n")

    code_lines = []

    while True:
        line = input()

        if line.strip() == "END":
            break

        code_lines.append(line)

    broken_code = "\n".join(code_lines)

    print("\nEnter the error message:")
    error_message = input("> ")

    if not broken_code.strip():
        print("\nPlease enter some Python code.")

    elif not error_message.strip():
        print("\nPlease enter the error message.")

    else:
        try:
            result = debug_code(broken_code, error_message)

            print("\n================================")
            print("         DEBUGGING RESULT")
            print("================================")

            print(result)

        except Exception as e:
            print("\nAn error occurred:", e)