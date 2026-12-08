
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


# Function 1: Give initial explanation
def explain_topic(topic):

    prompt = f"""
    You are a friendly AI tutor teaching a first-year college student.

    Explain the following topic in very simple English.

    Topic: {topic}

    Instructions:
    1. Start with a simple definition.
    2. Explain the main idea step by step.
    3. Give one easy real-life example.
    4. Avoid difficult technical words.
    5. Keep the explanation beginner-friendly.
    """

    response = llm.invoke(prompt)

    return response.content


# Function 2: Re-explain the topic differently
def re_explain_topic(topic, previous_explanation, student_message):

    prompt = f"""
    You are an AI tutor helping a first-year college student.

    Topic: {topic}

    Previous Explanation:
    {previous_explanation}

    Student says:
    {student_message}

    The student did not understand the previous explanation.

    Explain the same topic again using a DIFFERENT approach.

    Instructions:
    1. Use simpler words.
    2. Give a different real-life example.
    3. Explain step by step.
    4. Do not simply repeat the previous explanation.
    5. Be patient and encouraging.
    """

    response = llm.invoke(prompt)

    return response.content


# Main program
if __name__ == "__main__":

    print("================================")
    print("           AI TUTOR")
    print("================================")

    topic = input("\nEnter a topic to learn: ").strip()

    if not topic:
        print("Please enter a topic.")
        raise SystemExit

    # Track re-explanation count
    re_explanation_count = 0

    try:
        # Initial explanation
        print("\n===== INITIAL EXPLANATION =====")

        explanation = explain_topic(topic)

        print(explanation)

        # Learning loop
        while True:

            print("\n--------------------------------")
            print("Type your response:")
            print("1. I understand")
            print("2. I don't get it")
            print("3. Exit")
            print("--------------------------------")

            student_message = input("You: ").strip()

            message = student_message.lower()

            # Check whether student wants to exit
            if message in ["exit", "quit", "3"]:
                print("\nYou have exited the AI Tutor.")
                break

            # Check whether student understands
            elif message in [
                "i understand",
                "understood",
                "yes",
                "got it",
                "i get it",
                "1"
            ]:

                print("\nGreat! You understood the topic.")
                print("Total re-explanations:", re_explanation_count)
                break

            # Check whether student needs another explanation
            elif (
                "don't get it" in message
                or "do not understand" in message
                or "don't understand" in message
                or "explain again" in message
                or "not clear" in message
                or message == "2"
            ):

                re_explanation_count += 1

                print("\n===== RE-EXPLANATION", re_explanation_count, "=====")

                explanation = re_explain_topic(
                    topic,
                    explanation,
                    student_message
                )

                print(explanation)

                print(
                    "\nRe-explanation count:",
                    re_explanation_count
                )

            else:
                print(
                    "\nPlease type 'I understand', "
                    "'I don't get it', or 'exit'."
                )

    except Exception as e:
        print("\nAn error occurred:", e)

    print("\n===== AI TUTOR SESSION ENDED =====")
