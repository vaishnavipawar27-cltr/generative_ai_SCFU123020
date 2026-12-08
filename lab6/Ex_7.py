
# Ex_7_Trip_Cost_Estimator.py

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage

# Load environment variables
load_dotenv()

# Initialize Groq model
llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
)


# TOOL 1: Estimate flight cost
@tool
def get_flight_cost(origin: str, destination: str) -> str:
    """Estimate the round-trip flight cost between two cities in INR."""

    # Sample estimated round-trip flight prices
    flight_prices = {
        ("delhi", "goa"): 8000,
        ("mumbai", "goa"): 5000,
        ("pune", "goa"): 4500,
        ("delhi", "mumbai"): 7000,
        ("mumbai", "delhi"): 7000
    }

    route = (origin.lower().strip(), destination.lower().strip())

    cost = flight_prices.get(route)

    if cost is None:
        cost = 6000  # Default illustrative estimate

    return (
        f"Estimated round-trip flight cost from "
        f"{origin} to {destination}: ₹{cost}"
    )


# TOOL 2: Estimate hotel cost
@tool
def get_hotel_cost(city: str, nights: int) -> str:
    """Estimate the total hotel cost for a city and number of nights."""

    # Sample estimated hotel prices per night
    hotel_prices = {
        "goa": 2500,
        "mumbai": 3500,
        "delhi": 3000,
        "pune": 2200,
        "jaipur": 2000
    }

    price_per_night = hotel_prices.get(city.lower().strip(), 2500)

    total_cost = price_per_night * nights

    return (
        f"Estimated hotel cost in {city} for {nights} nights: "
        f"₹{total_cost} "
        f"(₹{price_per_night} per night)"
    )


# TOOL 3: Estimate food budget
@tool
def get_food_budget(city: str, days: int) -> str:
    """Estimate the food budget for one person for a given number of days."""

    # Sample estimated food budget per person per day
    food_prices = {
        "goa": 800,
        "mumbai": 1000,
        "delhi": 700,
        "pune": 650,
        "jaipur": 600
    }

    price_per_day = food_prices.get(city.lower().strip(), 700)

    total_budget = price_per_day * days

    return (
        f"Estimated food budget in {city} for {days} days: "
        f"₹{total_budget} "
        f"(₹{price_per_day} per day, per person)"
    )


# Bind all three tools in ONE call
tools = [
    get_flight_cost,
    get_hotel_cost,
    get_food_budget
]

llm_with_tools = llm.bind_tools(tools)


# Main function

def main():

    print("=" * 55)
    print("             TRIP COST ESTIMATOR")
    print("=" * 55)

    user_query = input(
        "\nEnter your trip query: "
    ).strip()

    if not user_query:
        print("Please enter a valid trip query.")
        return

    expected_tools = {
        "get_flight_cost",
        "get_hotel_cost",
        "get_food_budget"
    }

    tool_map = {
        "get_flight_cost": get_flight_cost,
        "get_hotel_cost": get_hotel_cost,
        "get_food_budget": get_food_budget
    }

    prompt = f"""
You are a trip cost estimation assistant.

User request:
{user_query}

You must use all three tools:
1. get_flight_cost
2. get_hotel_cost
3. get_food_budget

Extract the correct arguments from the user's request.

For a 3-night trip, use 4 days for the food budget.
Use the same destination city for hotel and food.

Call the tools. Do not calculate the costs yourself.
"""

    # Keep track of executed tools and results
    executed_tools = set()
    messages = [HumanMessage(content=prompt)]
    all_tool_calls = []
    all_tool_results = []

    # STEP 1: Ask the model to call the tools
    # Retry if the model misses any tools
    for attempt in range(3):

        print(f"\n========== MODEL ROUND {attempt + 1} ==========")

        response = llm_with_tools.invoke(messages)

        messages.append(response)

        print("\nSuggested Tool Calls:")
        print(response.tool_calls)

        # Execute each new tool call
        for call in response.tool_calls:

            tool_name = call["name"]

            if tool_name not in expected_tools:
                continue

            if tool_name in executed_tools:
                continue

            tool_args = call["args"]

            print(f"\nExecuting: {tool_name}")
            print("Arguments:", tool_args)

            # Manually execute the selected tool
            result = tool_map[tool_name].invoke(tool_args)

            print("Result:")
            print(result)

            executed_tools.add(tool_name)
            all_tool_calls.append(call)
            all_tool_results.append(result)

            # Send the result back to the model
            messages.append(
                ToolMessage(
                    content=result,
                    tool_call_id=call["id"]
                )
            )

        # Check which tools are still missing
        missing_tools = expected_tools - executed_tools

        if not missing_tools:
            break

        print("\nMissing tools:", missing_tools)
        print("Asking the model to call the remaining tools...")

        messages.append(
            HumanMessage(
                content=(
                    "You have not called these required tools yet: "
                    + ", ".join(sorted(missing_tools))
                    + ". Call each missing tool now using the "
                    "arguments from the original user request. "
                    "Do not call tools that were already executed."
                )
            )
        )

    # STEP 2: Display all collected tool calls
    print("\n========== ALL MODEL TOOL CALLS ==========")

    for call in all_tool_calls:
        print(call)

    # STEP 3: Check whether all tools were executed
    if executed_tools != expected_tools:

        print("\nCould not execute all three tools.")
        print("Successfully executed:", executed_tools)
        print("Still missing:", expected_tools - executed_tools)
        return

    # STEP 4: Display all three results
    print("\n========== ALL TOOL RESULTS ==========")

    for result in all_tool_results:
        print("\n", result)

    # STEP 5: Get the final combined answer
    print("\n========== FINAL TRIP COST SUMMARY ==========")

    final_response = llm.invoke(
        messages + [
            HumanMessage(
                content=(
                    "Now combine all three tool results. "
                    "Show flight, hotel, food and total estimated cost. "
                    "Clearly mention that these are approximate estimates."
                )
            )
        ]
    )

    print("\nFinal Model Answer:")
    print(final_response.content)


if __name__ == "__main__":

    try:
        main()

    except Exception as error:
        print("\nAn error occurred:", error)
