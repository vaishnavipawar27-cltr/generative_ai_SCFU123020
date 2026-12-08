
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


# STEP 1: Convert messy bug report into structured format
def structure_bug_report(bug_report_text):

    prompt = f"""
    Convert the following messy bug report into a structured report.

    Include these sections:

    1. Bug Title
    2. Steps to Reproduce
    3. Expected Behavior
    4. Actual Behavior
    5. Severity (Critical, High, Medium, or Low)

    Important:
    - Use simple and clear language.
    - Do not invent missing information.
    - Write "Not provided" if information is missing.
    - Assign severity based on the available evidence.
    - If severity cannot be determined, write "Unknown".

    Bug Report:
    {bug_report_text}
    """

    response = llm.invoke(prompt)
    return response.content


# STEP 2: Check for missing information
def check_missing_information(structured_report):

    prompt = f"""
    Check the structured bug report for missing information.

    Check these fields:
    - Bug Title
    - Steps to Reproduce
    - Expected Behavior
    - Actual Behavior
    - Severity

    Identify:
    1. Missing information
    2. Unclear information
    3. Questions that need answers

    If all information is available, write:
    "No major information gaps found."

    Do not invent information.

    Structured Bug Report:
    {structured_report}
    """

    response = llm.invoke(prompt)
    return response.content


# STEP 3: Generate prioritized fix plan
def generate_fix_plan(structured_report, flagged_gaps):

    prompt = f"""
    Create a prioritized fix plan for the development team.

    Use ONLY the structured bug report and its gap-check results.

    Include:
    1. Priority (High, Medium, or Low)
    2. Recommended action
    3. Reason for priority
    4. Information needed from the reporter

    Important:
    - Address serious issues first.
    - Do not invent technical details.
    - If information is missing, mention that clarification is required.
    - Keep the plan practical and easy to understand.

    STRUCTURED BUG REPORT:
    {structured_report}

    FLAGGED INFORMATION GAPS:
    {flagged_gaps}
    """

    response = llm.invoke(prompt)
    return response.content


# MAIN PROGRAM
if __name__ == "__main__":

    print("===== BUG REPORT TO FIX PLAN PIPELINE =====")

    bug_report_text = input("\nEnter your bug report: ")

    if not bug_report_text.strip():

        print("Please enter a bug report.")

    else:

        # Step 1
        print("\n===== STEP 1: STRUCTURED BUG REPORT =====")

        structured_report = structure_bug_report(bug_report_text)
        print(structured_report)

        # Step 2
        print("\n===== STEP 2: MISSING INFORMATION CHECK =====")

        flagged_gaps = check_missing_information(structured_report)
        print(flagged_gaps)

        # Step 3
        print("\n===== STEP 3: PRIORITIZED FIX PLAN =====")

        fix_plan = generate_fix_plan(
            structured_report,
            flagged_gaps
        )

        print(fix_plan)

        print("\n===== PIPELINE COMPLETED =====")
