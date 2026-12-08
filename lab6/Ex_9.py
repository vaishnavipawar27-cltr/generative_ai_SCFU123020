
# Ex_9_Smart_Meeting_Scheduler.py

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage


# ==========================================
# STEP 1: Load environment and initialize LLM
# ==========================================

load_dotenv()

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
)


# ==========================================
# STEP 2: Simulated calendar database
# ==========================================

booked_meetings = []


# ==========================================
# TOOL 1: Check calendar availability
# ==========================================

@tool
def check_calendar_availability(person: str, date: str) -> str:
    """Check whether a person is available on a given date."""

    for booking in booked_meetings:

        if (
            booking["person"].lower() == person.lower()
            and booking["date"] == date
        ):
            return f"{person} is NOT available on {date}."

    return f"{person} is AVAILABLE on {date}."


# ==========================================
# TOOL 2: Get timezone offset
# ==========================================

@tool
def get_timezone_offset(city: str) -> str:
    """Get the UTC timezone offset for a city."""

    timezone_data = {
        "delhi": "UTC+05:30",
        "mumbai": "UTC+05:30",
        "london": "UTC+00:00",
        "new york": "UTC-05:00",
        "tokyo": "UTC+09:00",
        "dubai": "UTC+04:00",
        "singapore": "UTC+08:00"
    }

    offset = timezone_data.get(city.lower().strip())

    if offset is None:
        return (
            f"Timezone for {city} is not available "
            "in the sample database."
        )

    return f"Timezone offset for {city}: {offset}"


# ==========================================
# TOOL 3: Book a meeting
# ==========================================

@tool
def book_meeting(person: str, date: str, time: str) -> str:
    """Book a meeting with a person on a specified date and time."""

    for booking in booked_meetings:

        if (
            booking["person"].lower() == person.lower()
            and booking["date"] == date
        ):
            return (
                f"Booking failed: {person} already has "
                f"a booking on {date}."
            )

    new_booking = {
        "person": person,
        "date": date,
        "time": time
    }

    booked_meetings.append(new_booking)

    return (
        "Meeting successfully booked!\n"
        f"Person: {person}\n"
        f"Date: {date}\n"
        f"Time: {time}"
    )


# ==========================================
# STEP 3: Bind all three tools
# ==========================================

tools = [
    check_calendar_availability,
    get_timezone_offset,
    book_meeting
]

tool_map = {
    "check_calendar_availability": check_calendar_availability,
    "get_timezone_offset": get_timezone_offset,
    "book_meeting": book_meeting
}

llm_with_tools = llm.bind_tools(tools)


# ==========================================
# STEP 4: Execute a tool manually
# ==========================================

def execute_tool_phase(user_query, instruction, expected_tool):

    prompt = f"""
You are a smart meeting scheduling assistant.

User request:
{user_query}

Instruction:
{instruction}

Call ONLY this tool:
{expected_tool}

Extract the arguments from the original user request.
Do not invent missing information.
"""

    # Ask model to select the tool
    response = llm_with_tools.invoke(prompt)

    print("\nSuggested Tool Calls:")
    print(response.tool_calls)

    # Find expected tool call
    selected_call = next(
        (
            call for call in response.tool_calls
            if call["name"] == expected_tool
        ),
        None
    )

    if selected_call is None:

        print(f"\nModel did not call {expected_tool}.")
        return None, None, None

    # Get arguments
    tool_args = selected_call["args"]

    print("\nExecuting Tool:", expected_tool)
    print("Arguments:", tool_args)

    # Manually execute the tool
    result = tool_map[expected_tool].invoke(tool_args)

    print("\nTool Execution Result:")
    print(result)

    # Create ToolMessage
    tool_message = ToolMessage(
        content=result,
        tool_call_id=selected_call["id"]
    )

    # Return result, tool message and original AI response
    return result, tool_message, response


# ==========================================
# STEP 5: Availability-only query
# ==========================================

def availability_query(user_query):

    print("\n" + "=" * 55)
    print("       QUERY 1: AVAILABILITY CHECK")
    print("=" * 55)

    result, tool_message, ai_response = execute_tool_phase(
        user_query,
        "Check calendar availability only. Do not book a meeting.",
        "check_calendar_availability"
    )

    if result is None:
        return

    # IMPORTANT:
    # Keep the AI tool-call response before ToolMessage
    messages = [
        HumanMessage(content=user_query),
        ai_response,
        tool_message
    ]

    # Generate final answer
    final_response = llm.invoke(messages)

    print("\n========== FINAL ANSWER ==========")
    print(final_response.content)


# ==========================================
# STEP 6: Full booking query
# ==========================================

def booking_query(user_query):

    print("\n" + "=" * 55)
    print("       QUERY 2: FULL MEETING BOOKING")
    print("=" * 55)

    all_results = []
    all_tool_messages = []
    all_ai_responses = []

    # --------------------------------------
    # PHASE 1: Check availability
    # --------------------------------------

    print("\n---------- PHASE 1: AVAILABILITY ----------")

    availability_result, availability_message, availability_response = (
        execute_tool_phase(
            user_query,
            "First check whether the person is available on the requested date.",
            "check_calendar_availability"
        )
    )

    if availability_result is None:
        return

    all_results.append(availability_result)
    all_tool_messages.append(availability_message)
    all_ai_responses.append(availability_response)

    # Stop if person is unavailable
    if "NOT available" in availability_result:

        print("\nMeeting cannot be booked because the person is unavailable.")
        return

    # --------------------------------------
    # PHASE 2: Get timezone
    # --------------------------------------

    print("\n---------- PHASE 2: TIMEZONE ----------")

    timezone_result, timezone_message, timezone_response = (
        execute_tool_phase(
            user_query,
            "Now get the timezone offset for the city mentioned in the request.",
            "get_timezone_offset"
        )
    )

    if timezone_result is None:
        return

    if "not available" in timezone_result.lower():

        print("\nCannot continue because the timezone is unavailable.")
        return

    all_results.append(timezone_result)
    all_tool_messages.append(timezone_message)
    all_ai_responses.append(timezone_response)

    # --------------------------------------
    # PHASE 3: Book meeting
    # --------------------------------------

    print("\n---------- PHASE 3: BOOK MEETING ----------")

    booking_result, booking_message, booking_response = (
        execute_tool_phase(
            user_query,
            (
                "Availability has been confirmed and timezone retrieved. "
                "Now book the meeting using the exact person, date and "
                "time from the original request. Do not change the time."
            ),
            "book_meeting"
        )
    )

    if booking_result is None:
        return

    all_results.append(booking_result)
    all_tool_messages.append(booking_message)
    all_ai_responses.append(booking_response)

    # --------------------------------------
    # Display all tool results
    # --------------------------------------

    print("\n========== ALL THREE TOOL RESULTS ==========")

    for result in all_results:
        print("\n", result)

    # --------------------------------------
    # Generate final model answer
    # --------------------------------------

    print("\n========== FINAL MODEL ANSWER ==========")

    final_messages = [
        HumanMessage(content=user_query)
    ]

    # Preserve correct AI and ToolMessage sequence
    for ai_response, tool_message in zip(
        all_ai_responses,
        all_tool_messages
    ):

        final_messages.append(ai_response)
        final_messages.append(tool_message)

    final_messages.append(
        HumanMessage(
            content=(
                "Summarize the availability, timezone and booking results. "
                "Clearly state whether the meeting was successfully booked."
            )
        )
    )

    final_response = llm.invoke(final_messages)

    print(final_response.content)


# ==========================================
# STEP 7: Main program
# ==========================================

def main():

    print("=" * 55)
    print("          SMART MEETING SCHEDULER")
    print("=" * 55)

    # Query 1
    query1 = input(
        "\nEnter availability-only query: "
    ).strip()

    if not query1:
        print("Please enter an availability query.")
        return

    availability_query(query1)

    # Query 2
    query2 = input(
        "\nEnter full meeting booking query: "
    ).strip()

    if not query2:
        print("Please enter a booking query.")
        return

    booking_query(query2)


# ==========================================
# RUN PROGRAM
# ==========================================

if __name__ == "__main__":

    try:
        main()

    except Exception as error:
        print("\nAn error occurred:", error)
