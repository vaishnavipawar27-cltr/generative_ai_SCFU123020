
# Ex_6_Expense_Splitter.py

import os
from dotenv import load_dotenv

from pydantic import BaseModel, Field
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


# Step 1: Define Pydantic input schema
class ExpenseSplitInput(BaseModel):

    total_amount: float = Field(
        gt=0,
        description="Total bill amount in rupees"
    )

    num_people: int = Field(
        gt=0,
        description="Number of people sharing the bill"
    )


# Step 2: Create the expense splitting function
def split_expense(total_amount: float, num_people: int) -> str:

    amount_per_person = total_amount / num_people

    return (
        f"Total Bill: ₹{total_amount:.2f}\n"
        f"Number of People: {num_people}\n"
        f"Each Person Owes: ₹{amount_per_person:.2f}"
    )


# Step 3: Create StructuredTool
expense_tool = StructuredTool.from_function(
    func=split_expense,
    name="split_expense",
    description=(
        "Splits a total bill equally among a given number "
        "of people and calculates how much each person owes."
    ),
    args_schema=ExpenseSplitInput
)


# Step 4: Manual tool call
def manual_tool_call():

    print("\n========== MANUAL TOOL CALL ==========")

    total_amount = float(input("Enter total bill amount: ₹"))
    num_people = int(input("Enter number of people: "))

    # Validate inputs using the Pydantic schema
    manual_inputs = ExpenseSplitInput(
        total_amount=total_amount,
        num_people=num_people
    )

    # Execute tool directly without the model
    manual_result = expense_tool.invoke(
        manual_inputs.model_dump()
    )

    print("\nManual Tool Result:")
    print(manual_result)

    return manual_inputs, manual_result


# Step 5: Bind tool to the model
llm_with_tools = llm.bind_tools([expense_tool])


# Step 6: Model-based tool calling flow
def model_tool_call(user_query, manual_inputs, manual_result):

    print("\n========== MODEL TOOL CALL FLOW ==========")

    # Ask the model to use the expense splitting tool
    prompt = (
        "You are an expense splitting assistant. "
        "Use the split_expense tool to calculate the bill. "
        "Extract the total amount and number of people "
        "from the user's request.\n\n"
        f"User request: {user_query}\n\n"
        "Call the tool with the values from the request."
    )

    # First model call
    response = llm_with_tools.invoke(prompt)

    # Display suggested tool calls
    print("\nModel Suggested Tool Calls:")
    print(response.tool_calls)

    # Find the split_expense tool call
    tool_call = next(
        (
            call for call in response.tool_calls
            if call["name"] == "split_expense"
        ),
        None
    )

    if tool_call is None:
        print("\nThe model did not call the expense tool.")
        print("Model response:", response.content)
        return

    # Get arguments suggested by the model
    tool_args = tool_call["args"]

    print("\nModel Extracted Arguments:")
    print(tool_args)

    # Step 7: Execute the tool manually using model arguments
    bound_flow_result = expense_tool.invoke(tool_args)

    print("\nBound Flow Tool Execution Result:")
    print(bound_flow_result)

    # Step 8: Compare manual and model-based tool results
    print("\n========== RESULT COMPARISON ==========")

    same_inputs = (
        float(tool_args["total_amount"]) == manual_inputs.total_amount
        and int(tool_args["num_people"]) == manual_inputs.num_people
    )

    same_results = manual_result == bound_flow_result

    print("Manual Result:")
    print(manual_result)

    print("\nModel-Based Result:")
    print(bound_flow_result)

    print("\nSame Inputs:", "YES" if same_inputs else "NO")
    print("Same Results:", "YES" if same_results else "NO")

    if same_inputs and same_results:
        print("\nSUCCESS: Both approaches produced identical results!")
    else:
        print("\nThe results differ. Check the manual inputs and model arguments.")

    # Step 9: Send tool result back to the model
    messages = [
        HumanMessage(content=prompt),
        response,
        ToolMessage(
            content=bound_flow_result,
            tool_call_id=tool_call["id"]
        )
    ]

    # Generate final natural-language answer
    final_response = llm.invoke(messages)

    print("\n========== FINAL MODEL ANSWER ==========")
    print(final_response.content)


# Main program
def main():

    try:
        print("======================================")
        print("       EXPENSE SPLITTER TOOL")
        print("======================================")

        # Manual tool execution
        manual_inputs, manual_result = manual_tool_call()

        # Natural-language input
        print("\n========== NATURAL LANGUAGE QUERY ==========")

        user_query = input(
            "Enter your expense query: "
        ).strip()

        if not user_query:
            print("Please enter a valid query.")
            return

        # Model-based tool execution
        model_tool_call(
            user_query,
            manual_inputs,
            manual_result
        )

    except ValueError as error:
        print("\nInvalid input:", error)

    except Exception as error:
        print("\nAn error occurred:", error)


if __name__ == "__main__":
    main()
