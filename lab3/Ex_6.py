
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq

# Load environment variables
load_dotenv()

# Initialize Groq LLM
llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.4,
    api_key=os.getenv("GROQ_API_KEY")
)


def refine_content(draft_text, issue_to_fix):

    current_draft = draft_text

    # Perform at least 3 refinement rounds
    for round_number in range(1, 4):

        prompt = f"""
        You are an expert content editor.

        Original Issue to Fix:
        {issue_to_fix}

        Current Draft:
        {current_draft}

        Task:
        Revise the draft to fix ONLY the specified issue.

        Instructions:
        1. Preserve the original meaning.
        2. Do not introduce unrelated changes.
        3. Improve the content according to the specified issue.
        4. Return only the revised text.

        This is refinement round {round_number} of 3.
        """

        response = llm.invoke(prompt)

        current_draft = response.content.strip()

        print(f"\n========== ROUND {round_number} ==========")
        print(current_draft)

    return current_draft


# Main program
if __name__ == "__main__":

    print("===== ITERATIVE CONTENT REFINER =====")

    draft_text = input("\nEnter your draft text: ")

    issue_to_fix = input("\nEnter the specific issue to fix: ")

    final_result = refine_content(
        draft_text,
        issue_to_fix
    )

    print("\n========== FINAL REFINED CONTENT ==========")
    print(final_result)
