
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq

# Load API key from .env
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
    You are a software bug report analyzer.

    Convert the following messy bug report into a structured report.

    BUG REPORT:
    {bug_report_text}

    Include these sections:

    1. Bug Title
    2. Steps to Reproduce
    3. Expected Behavior
    4. Actual Behavior
    5. Severity

    Rules:
    - Use simple and clear language.
    - Do not invent missing information.
    - If information is missing, write "Not provided".
    - Choose severity as Critical, High, Medium, Low,
      or Unknown based on available information.
    """

    response = llm.invoke(prompt)

    return response.content


# STEP 2: Check missing information and flag gaps
def check_missing_information(structured_report):

    prompt = f"""
    You are a software quality analyst.

    Check the following structured bug report.

    STRUCTURED REPORT:
    {structured_report}

    Identify missing or unclear information.

    Check:
    1. Bug title
    2. Steps to reproduce
    3. Expected behavior
    4. Actual behavior
    5. Severity

    Rules:
    - Clearly list missing information.
    - Explain why each missing detail is important.
    - Do not invent information.
    - If all important information is available,
      write "No major information gaps found."
    """

    response = llm.invoke(prompt)

    return response.content


# STEP 3: Generate prioritized fix plan
def generate_fix_plan(structured_report, flagged_gaps):

    prompt = f"""
    You are a software development team lead.

    Generate a prioritized bug-fix plan using ONLY
    the structured report and flagged gaps below.

    STRUCTURED REPORT:
    {structured_report}

    FLAGGED GAPS:
    {flagged_gaps}

    Include:

    1. Priority level
    2. Recommended investigation
    3. Suggested fix
    4. Testing required
    5. Missing information needed from the reporter

    Rules:
    - Prioritize based on the reported severity and impact.
    - Do not assume an unknown root cause.
    - Do not invent missing details.
    - Mention when further investigation is required.
    - Keep the plan clear and practical for developers.
    """

    response = llm.invoke(prompt)

    return response.content


# MAIN PROGRAM
if __name__ == "__main__":

    print("======================================")
    print("   BUG REPORT TO FIX PLAN PIPELINE")
    print("======================================")

    print("\nEnter your bug report.")
    print("Type END on a new line when finished.\n")

    report_lines = []

    while True:

        line = input()

        if line.strip() == "END":
            break

        report_lines.append(line)

    bug_report_text = "\n".join(report_lines)

    if not bug_report_text.strip():

        print("\nPlease enter a bug report.")

    else:

        try:

            # STEP 1
            print("\n===== STEP 1: STRUCTURED BUG REPORT =====")

            structured_report = structure_bug_report(
                bug_report_text
            )

            print(structured_report)

            # STEP 2
            print("\n===== STEP 2: FLAGGED INFORMATION GAPS =====")

            flagged_gaps = check_missing_information(
                structured_report
            )

            print(flagged_gaps)

            # STEP 3
            print("\n===== STEP 3: PRIORITIZED FIX PLAN =====")

            fix_plan = generate_fix_plan(
                structured_report,
                flagged_gaps
            )

            print(fix_plan)

            print("\n======================================")
            print("PIPELINE COMPLETED SUCCESSFULLY!")
            print("======================================")

        except Exception as e:

            print("\nAn error occurred:", e)
