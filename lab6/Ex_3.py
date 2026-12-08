
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.tools import tool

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


# TOOL 1: Temperature Converter
@tool
def temperature_converter(value: float, conversion: str) -> str:
    """
    Convert temperature between Celsius and Fahrenheit.

    conversion must be either:
    'C_to_F' for Celsius to Fahrenheit
    'F_to_C' for Fahrenheit to Celsius
    """

    if conversion == "C_to_F":

        result = (value * 9 / 5) + 32

        return f"{value} Celsius = {result:.2f} Fahrenheit"

    elif conversion == "F_to_C":

        result = (value - 32) * 5 / 9

        return f"{value} Fahrenheit = {result:.2f} Celsius"

    else:

        return "Invalid temperature conversion."


# TOOL 2: Distance Converter
@tool
def distance_converter(value: float, conversion: str) -> str:
    """
    Convert distance between kilometres and miles.

    conversion must be either:
    'km_to_miles' for kilometres to miles
    'miles_to_km' for miles to kilometres
    """

    if conversion == "km_to_miles":

        result = value * 0.621371

        return f"{value} km = {result:.2f} miles"

    elif conversion == "miles_to_km":

        result = value / 0.621371

        return f"{value} miles = {result:.2f} km"

    else:

        return "Invalid distance conversion."


# Bind both tools to the model
tools = [
    temperature_converter,
    distance_converter
]

llm_with_tools = llm.bind_tools(tools)


# MAIN PROGRAM
if __name__ == "__main__":

    print("======================================")
    print("       UNIT CONVERTER TOOLKIT")
    print("======================================")

    user_query = input("\nEnter your conversion question: ").strip()

    if not user_query:

        print("Please enter a question.")

    else:

        try:

            # STEP 1: Ask model to select a tool
            print("\n===== MODEL TOOL SELECTION =====")

            response = llm_with_tools.invoke(user_query)

            if not response.tool_calls:

                print("The model did not select a conversion tool.")
                print("Model response:", response.content)

            else:

                # Display suggested tool calls
                print("\nSuggested tool_calls:")

                for tool_call in response.tool_calls:

                    print("Tool name:", tool_call["name"])
                    print("Arguments:", tool_call["args"])

                # STEP 2: Execute selected tool manually
                print("\n===== MANUAL TOOL EXECUTION =====")

                tool_results = []

                for tool_call in response.tool_calls:

                    tool_name = tool_call["name"]
                    arguments = tool_call["args"]

                    if tool_name == "temperature_converter":

                        result = temperature_converter.invoke(
                            arguments
                        )

                    elif tool_name == "distance_converter":

                        result = distance_converter.invoke(
                            arguments
                        )

                    else:

                        result = "Unknown tool selected."

                    tool_results.append({
                        "tool": tool_name,
                        "result": result
                    })

                    print(result)

                # STEP 3: Get final answer from model
                print("\n===== FINAL ANSWER =====")

                final_prompt = f"""
                User question:
                {user_query}

                Executed tool results:
                {tool_results}

                Give a clear and simple final answer using
                the executed tool results.
                Do not invent any other calculations.
                """

                final_response = llm.invoke(final_prompt)

                print(final_response.content)

                print("\n======================================")
                print("CONVERSION COMPLETED!")
                print("======================================")

        except Exception as e:

            print("\nAn error occurred:", e)
