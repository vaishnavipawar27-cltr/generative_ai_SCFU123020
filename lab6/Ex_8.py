
# Ex_8_Health_Metrics_Toolkit.py

from dotenv import load_dotenv
from pydantic import BaseModel, Field
from typing import Literal

from langchain_groq import ChatGroq
from langchain_core.tools import StructuredTool
from langchain_core.messages import HumanMessage, ToolMessage


# Load environment variables
load_dotenv()


# Initialize Groq model
llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
)


# ==========================================
# STEP 1: Define Pydantic input schemas
# ==========================================

class BMIInput(BaseModel):

    weight_kg: float = Field(
        gt=0,
        description="Weight in kilograms"
    )

    height_cm: float = Field(
        gt=0,
        description="Height in centimeters"
    )


class CaloriesInput(BaseModel):

    weight_kg: float = Field(
        gt=0,
        description="Weight in kilograms"
    )

    height_cm: float = Field(
        gt=0,
        description="Height in centimeters"
    )

    age: int = Field(
        ge=18,
        description="Age in years; adult calculations only"
    )

    activity_level: Literal[
        "sedentary",
        "light",
        "moderate",
        "very_active"
    ] = Field(
        description="Daily activity level"
    )


# ==========================================
# STEP 2: Define BMI calculation function
# ==========================================

def calculate_bmi(weight_kg: float, height_cm: float) -> str:

    height_m = height_cm / 100

    bmi = weight_kg / (height_m ** 2)

    return (
        f"Calculated BMI: {bmi:.2f}\n"
        "BMI is a screening measurement, not a diagnosis. "
        "Interpretation depends on age and other factors."
    )


# ==========================================
# STEP 3: Define calorie estimation function
# ==========================================

def calculate_daily_calories(
    weight_kg: float,
    height_cm: float,
    age: int,
    activity_level: str
) -> str:

    if age < 18:
        raise ValueError(
            "This educational calorie estimator is for adults aged 18+."
        )

    # Activity multipliers
    activity_multipliers = {
        "sedentary": 1.2,
        "light": 1.375,
        "moderate": 1.55,
        "very_active": 1.725
    }

    if activity_level not in activity_multipliers:
        raise ValueError("Invalid activity level.")

    # Approximate average of the male and female
    # Mifflin-St Jeor BMR equations.
    bmr = (
        10 * weight_kg
        + 6.25 * height_cm
        - 5 * age
        - 78
    )

    multiplier = activity_multipliers[activity_level]

    estimated_calories = bmr * multiplier

    return (
        f"Estimated adult daily energy needs: "
        f"{estimated_calories:.0f} kcal/day\n"
        "This is a rough educational estimate, not a "
        "personal nutrition prescription."
    )


# ==========================================
# STEP 4: Create StructuredTool objects
# ==========================================

bmi_tool = StructuredTool.from_function(
    func=calculate_bmi,
    name="calculate_bmi",
    description=(
        "Calculate the BMI value using weight in kilograms "
        "and height in centimeters. Return the numerical "
        "BMI without classifying it."
    ),
    args_schema=BMIInput
)


calories_tool = StructuredTool.from_function(
    func=calculate_daily_calories,
    name="calculate_daily_calories",
    description=(
        "Estimate daily adult energy needs using weight, "
        "height, age and activity level. Only for adults "
        "aged 18 or above. Activity level must be sedentary, "
        "light, moderate or very_active."
    ),
    args_schema=CaloriesInput
)


# ==========================================
# STEP 5: Group tools into HealthToolkit
# ==========================================

class HealthToolkit:

    def get_tools(self):

        return [
            bmi_tool,
            calories_tool
        ]


# Create toolkit object
health_toolkit = HealthToolkit()

# Get tools as a list
tools = health_toolkit.get_tools()

print("\n========== HEALTH TOOLKIT ==========")

for selected_tool in tools:
    print("Tool:", selected_tool.name)


# ==========================================
# STEP 6: Bind toolkit tools to the model
# ==========================================

llm_with_tools = llm.bind_tools(tools)


# ==========================================
# STEP 7: Main model workflow
# ==========================================

def main():

    print("\n========================================")
    print("       HEALTH METRICS TOOLKIT")
    print("========================================")

    user_query = input(
        "\nEnter your health metrics query: "
    ).strip()

    if not user_query:
        print("Please enter a valid query.")
        return

    expected_tools = {
        "calculate_bmi",
        "calculate_daily_calories"
    }

    tool_map = {
        "calculate_bmi": bmi_tool,
        "calculate_daily_calories": calories_tool
    }

    prompt = f"""
You are a health metrics calculation assistant.

User query:
{user_query}

You MUST call BOTH tools:
1. calculate_bmi
2. calculate_daily_calories

Extract the correct values from the user's query.

Use weight in kilograms and height in centimeters.

For activity_level, use one of:
- sedentary
- light
- moderate
- very_active

The calorie tool is for adults aged 18 and above.
Do not invent missing values.

Call both tools to get the required results.
"""

    messages = [HumanMessage(content=prompt)]

    executed_tools = set()
    all_results = []

    # ======================================
    # STEP 8: Get both tool calls
    # ======================================

    for attempt in range(3):

        print(
            f"\n========== MODEL ROUND {attempt + 1} =========="
        )

        response = llm_with_tools.invoke(messages)

        messages.append(response)

        print("\nModel Suggested Tool Calls:")
        print(response.tool_calls)

        # Execute each suggested tool
        for call in response.tool_calls:

            tool_name = call["name"]

            if tool_name not in expected_tools:
                continue

            if tool_name in executed_tools:
                continue

            tool_args = call["args"]

            # Execute the tool manually
            selected_tool = tool_map[tool_name]

            try:
                result = selected_tool.invoke(tool_args)

            except Exception as error:
                print("\nTool validation error:", error)
                return

            print(f"\nExecuting: {tool_name}")
            print("Arguments:", tool_args)
            print("Result:", result)

            executed_tools.add(tool_name)
            all_results.append(result)

            # Feed tool result back to model
            messages.append(
                ToolMessage(
                    content=result,
                    tool_call_id=call["id"]
                )
            )

        missing_tools = expected_tools - executed_tools

        if not missing_tools:
            break

        print("\nMissing tools:", missing_tools)

        messages.append(
            HumanMessage(
                content=(
                    "Please call the remaining tools: "
                    + ", ".join(sorted(missing_tools))
                    + ". Use the values from the original request. "
                    "Do not call tools that have already been executed."
                )
            )
        )

    # ======================================
    # STEP 9: Check tool execution
    # ======================================

    if executed_tools != expected_tools:

        print("\nBoth tools were not executed.")
        print("Missing:", expected_tools - executed_tools)
        return

    print("\n========== ALL TOOL RESULTS ==========")

    for result in all_results:
        print("\n", result)

    # ======================================
    # STEP 10: Get final model answer
    # ======================================

    print("\n========== FINAL MODEL ANSWER ==========")

    final_response = llm.invoke(
        messages + [
            HumanMessage(
                content=(
                    "Combine both tool results into a clear answer. "
                    "Show the BMI calculation and estimated adult "
                    "daily energy needs separately. Explain that "
                    "these are estimates, not medical advice."
                )
            )
        ]
    )

    print(final_response.content)


# ==========================================
# RUN PROGRAM
# ==========================================

if __name__ == "__main__":

    try:
        main()

    except Exception as error:
        print("\nAn error occurred:", error)
