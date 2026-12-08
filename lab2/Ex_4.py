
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


# Function 1: Generate 2-line summary
def generate_short_summary(abstract_text):

    prompt = f"""
    Summarize the following research paper abstract
    in exactly 2 lines.

    Use simple and clear English.
    Include only the main idea and important result.

    Research Abstract:
    {abstract_text}
    """

    response = llm.invoke(prompt)

    return response.content


# Function 2: Generate 5-line summary
def generate_detailed_summary(abstract_text):

    prompt = f"""
    Summarize the following research paper abstract
    in exactly 5 lines.

    Include:
    1. Research problem
    2. Main objective
    3. Method used
    4. Important findings
    5. Conclusion

    Use simple and clear English.
    Do not add information that is not in the abstract.

    Research Abstract:
    {abstract_text}
    """

    response = llm.invoke(prompt)

    return response.content


# Main program
if __name__ == "__main__":

    print("====================================")
    print("       DOCUMENT SUMMARIZER")
    print("====================================")

    print("\nEnter your research paper abstract.")
    print("Type END on a new line when finished.\n")

    abstract_lines = []

    while True:
        line = input()

        if line.strip() == "END":
            break

        abstract_lines.append(line)

    abstract_text = "\n".join(abstract_lines)

    if not abstract_text.strip():

        print("\nPlease enter a research abstract.")

    else:

        try:
            # Generate both summaries from the same input
            short_summary = generate_short_summary(abstract_text)

            detailed_summary = generate_detailed_summary(abstract_text)

            print("\n====================================")
            print("       2-LINE SUMMARY")
            print("====================================")
            print(short_summary)

            print("\n====================================")
            print("       5-LINE SUMMARY")
            print("====================================")
            print(detailed_summary)

            print("\nSummarization completed successfully!")

        except Exception as e:
            print("\nAn error occurred:", e)
