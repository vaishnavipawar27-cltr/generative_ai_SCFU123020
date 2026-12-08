
import re
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage


load_dotenv()


# --------------------------------------------------
# 1. SAMPLE RESTAURANT DATA
# --------------------------------------------------

# Fictional data for this exercise.
restaurant_data = {
    "Bella Tavola": {
        "cuisine": "Italian",
        "city": "Pune",
        "rating": 4.5,
        "open_days": [
            "Monday", "Tuesday", "Wednesday",
            "Thursday", "Friday", "Saturday", "Sunday"
        ],
        "cost_for_two": 1800
    },

    "Pasta Piazza": {
        "cuisine": "Italian",
        "city": "Pune",
        "rating": 4.2,
        "open_days": [
            "Tuesday", "Wednesday", "Thursday",
            "Friday", "Saturday", "Sunday"
        ],
        "cost_for_two": 1400
    },

    "Olive and Thyme": {
        "cuisine": "Italian",
        "city": "Pune",
        "rating": 4.7,
        "open_days": [
            "Monday", "Tuesday", "Wednesday",
            "Thursday", "Friday", "Saturday"
        ],
        "cost_for_two": 2200
    },

    "Spice Garden": {
        "cuisine": "Indian",
        "city": "Pune",
        "rating": 4.3,
        "open_days": [
            "Monday", "Tuesday", "Wednesday",
            "Thursday", "Friday", "Saturday", "Sunday"
        ],
        "cost_for_two": 1200
    }
}


# --------------------------------------------------
# 2. DEFINE FOUR TOOLS USING @tool
# --------------------------------------------------

@tool
def find_restaurants(cuisine: str, city: str) -> str:
    """Find restaurants matching a cuisine and city."""

    matches = []

    for name, details in restaurant_data.items():

        if (
            details["cuisine"].lower() == cuisine.lower()
            and details["city"].lower() == city.lower()
        ):
            matches.append(name)

    if not matches:
        return f"No {cuisine} restaurants found in {city}."

    return str(matches)


@tool
def get_restaurant_rating(restaurant_name: str) -> str:
    """Get the rating out of 5 for a restaurant."""

    restaurant = restaurant_data.get(restaurant_name)

    if not restaurant:
        return f"{restaurant_name} was not found."

    return (
        f"{restaurant_name} rating: "
        f"{restaurant['rating']}/5"
    )


@tool
def check_restaurant_open(
    restaurant_name: str,
    day: str
) -> str:
    """Check whether a restaurant is open on a given day."""

    restaurant = restaurant_data.get(restaurant_name)

    if not restaurant:
        return f"{restaurant_name} was not found."

    if day.capitalize() in restaurant["open_days"]:
        return f"{restaurant_name} is OPEN on {day}."

    return f"{restaurant_name} is CLOSED on {day}."


@tool
def estimate_cost_for_two(restaurant_name: str) -> str:
    """Estimate the cost for two people at a restaurant."""

    restaurant = restaurant_data.get(restaurant_name)

    if not restaurant:
        return f"{restaurant_name} was not found."

    cost = restaurant["cost_for_two"]

    return (
        f"Estimated cost for two at "
        f"{restaurant_name}: Rs. {cost}"
    )


# --------------------------------------------------
# 3. BIND ALL FOUR TOOLS IN ONE CALL
# --------------------------------------------------

tools = [
    find_restaurants,
    get_restaurant_rating,
    check_restaurant_open,
    estimate_cost_for_two
]

tool_map = {
    selected_tool.name: selected_tool
    for selected_tool in tools
}

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
)

# All four tools are bound together in ONE call.
llm_with_tools = llm.bind_tools(tools)


# --------------------------------------------------
# 4. EXECUTE A TOOL MANUALLY
# --------------------------------------------------

def execute_tool(tool_name, tool_args):

    selected_tool = tool_map.get(tool_name)

    if selected_tool is None:
        return f"Unknown tool: {tool_name}"

    try:
        return str(selected_tool.invoke(tool_args))

    except Exception as error:
        return f"Tool execution error: {error}"


# --------------------------------------------------
# 5. GET USER INPUT
# --------------------------------------------------

def get_day_from_query(user_query):

    days = [
        "Monday", "Tuesday", "Wednesday",
        "Thursday", "Friday", "Saturday", "Sunday"
    ]

    for day in days:
        if re.search(
            r"\b" + day + r"\b",
            user_query,
            re.IGNORECASE
        ):
            return day

    return "Saturday"


# --------------------------------------------------
# 6. RESTAURANT RECOMMENDATION ASSISTANT
# --------------------------------------------------

def run_restaurant_assistant(user_query):

    print("\nUSER QUERY:")
    print(user_query)

    day = get_day_from_query(user_query)

    messages = [
        HumanMessage(
            content=(
                user_query
                + "\n\nIdentify the cuisine and city from the "
                "user query. Use the find_restaurants tool to "
                "search for matching restaurants. Start by "
                "calling that tool."
            )
        )
    ]

    # --------------------------------------------------
    # 7. MODEL SUGGESTS TOOL CALLS
    # --------------------------------------------------

    print("\n========== MODEL TOOL SELECTION ==========")

    response = llm_with_tools.invoke(messages)

    if not response.tool_calls:

        print("The model did not suggest any tool calls.")
        print("Model response:", response.content)
        return

    print("\nMODEL SUGGESTED TOOL CALLS:")

    for call in response.tool_calls:
        print("Tool:", call["name"])
        print("Arguments:", call["args"])

    # Preserve the original assistant tool-call message.
    messages.append(response)

    restaurant_names = []

    # --------------------------------------------------
    # 8. MANUALLY EXECUTE MODEL-SUGGESTED TOOL CALLS
    # --------------------------------------------------

    for call in response.tool_calls:

        tool_name = call["name"]
        tool_args = call["args"]

        result = execute_tool(tool_name, tool_args)

        print("\nEXECUTED TOOL:", tool_name)
        print("RESULT:", result)

        # Send a matching ToolMessage for each tool call.
        messages.append(
            ToolMessage(
                content=str(result),
                tool_call_id=call["id"]
            )
        )

        # Extract restaurant names from search results.
        if tool_name == "find_restaurants":

            restaurant_names = [
                name
                for name in restaurant_data
                if name in result
            ]

    if not restaurant_names:

        print("\nNo matching restaurants were found.")
        return

    # --------------------------------------------------
    # 9. EXECUTE REMAINING TOOLS FOR EACH RESTAURANT
    # --------------------------------------------------

    print("\n========== EXECUTING RESTAURANT DETAILS TOOLS ==========")

    restaurant_results = {}

    for restaurant_name in restaurant_names:

        print(f"\nRestaurant: {restaurant_name}")

        # Tool 1: Rating
        rating_result = execute_tool(
            "get_restaurant_rating",
            {"restaurant_name": restaurant_name}
        )

        print("EXECUTED TOOL: get_restaurant_rating")
        print("RESULT:", rating_result)

        # Tool 2: Opening status
        open_result = execute_tool(
            "check_restaurant_open",
            {
                "restaurant_name": restaurant_name,
                "day": day
            }
        )

        print("EXECUTED TOOL: check_restaurant_open")
        print("RESULT:", open_result)

        # Tool 3: Cost
        cost_result = execute_tool(
            "estimate_cost_for_two",
            {"restaurant_name": restaurant_name}
        )

        print("EXECUTED TOOL: estimate_cost_for_two")
        print("RESULT:", cost_result)

        restaurant_results[restaurant_name] = {
            "rating": rating_result,
            "opening": open_result,
            "cost": cost_result
        }

    # --------------------------------------------------
    # 10. FEED ALL RESULTS BACK TO THE MODEL
    # --------------------------------------------------

    print("\n========== FINAL MODEL ANSWER ==========")

    summary = ""

    for restaurant_name, details in restaurant_results.items():

        summary += f"\nRestaurant: {restaurant_name}\n"
        summary += details["rating"] + "\n"
        summary += details["opening"] + "\n"
        summary += details["cost"] + "\n"

    final_messages = messages + [
        HumanMessage(
            content=(
                "Here are the complete results from the restaurant "
                "tools:\n"
                + summary
                + "\nPrepare a complete natural-language answer. "
                "Compare all restaurants. Include ratings out of 5, "
                f"whether each is open on {day}, and approximate "
                "cost for two. Recommend the best suitable option "
                "and explain your choice. Do not call any more tools."
            )
        )
    ]

    # Use the normal model here, without binding tools again.
    final_response = llm.invoke(final_messages)

    if final_response.content:
        print(final_response.content)
    else:
        print("The model returned an empty answer.")
        print("\nCollected restaurant results:")
        print(summary)


# --------------------------------------------------
# 11. MAIN PROGRAM
# --------------------------------------------------

if __name__ == "__main__":

    print("========================================")
    print(" RESTAURANT RECOMMENDATION ASSISTANT")
    print("========================================")

    user_query = input(
        "\nEnter your restaurant query: "
    ).strip()

    if user_query:
        run_restaurant_assistant(user_query)
    else:
        print("Please enter a valid query.")
