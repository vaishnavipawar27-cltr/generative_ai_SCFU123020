
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq

# Load API key from .env file
load_dotenv()

# Check API key
api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY not found. Check your .env file.")

# Initialize Groq model
llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
)


# STEP 1: Extract meeting discussion
def extract_discussion(transcript_text):

    prompt = f"""
    Read the meeting transcript and summarize the discussion.

    Include:
    - Main topics discussed
    - Important decisions
    - Key points

    Do not invent information.

    Meeting Transcript:
    {transcript_text}
    """

    response = llm.invoke(prompt)
    return response.content


# STEP 2: Identify action items
def identify_action_items(discussion):

    prompt = f"""
    Identify all action items from this meeting discussion.

    For every action item, identify:
    - Task
    - Owner
    - Deadline

    Important:
    - If the owner is missing, write "Missing".
    - If the deadline is missing, write "Missing".
    - Do not invent owners or deadlines.
    - Include only actual tasks.

    Meeting Discussion:
    {discussion}
    """

    response = llm.invoke(prompt)
    return response.content


# STEP 3: Create structured task table
def create_task_table(action_items):

    prompt = f"""
    Convert these action items into a clean Markdown table.

    Use these columns:
    | No. | Task | Owner | Deadline | Status |

    Rules:
    - Keep missing owners as "Missing".
    - Keep missing deadlines as "Missing".
    - Set Status as "Pending".
    - Do not add new tasks or information.

    Action Items:
    {action_items}
    """

    response = llm.invoke(prompt)
    return response.content


# MAIN PROGRAM
if __name__ == "__main__":

    print("===== MEETING TRANSCRIPT TO ACTION ITEMS PIPELINE =====")

    transcript_text = input("\nEnter meeting transcript: ")

    if not transcript_text.strip():
        print("Please enter a meeting transcript.")

    else:
        # Step 1
        print("\n===== STEP 1: DISCUSSION SUMMARY =====")
        discussion = extract_discussion(transcript_text)
        print(discussion)

        # Step 2
        print("\n===== STEP 2: ACTION ITEMS =====")
        action_items = identify_action_items(discussion)
        print(action_items)

        # Step 3
        print("\n===== STEP 3: FINAL TASK TABLE =====")
        task_table = create_task_table(action_items)
        print(task_table)

        print("\n===== PIPELINE COMPLETED =====")
