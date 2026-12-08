
import asyncio
import json
import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.tools import BaseTool
from langchain_core.messages import HumanMessage, ToolMessage


# Load Groq API key from .env
load_dotenv()

# Sample product inventory
INVENTORY = {
    "P1001": {"name": "Laptop", "quantity": 10},
    "P1002": {"name": "Wireless Mouse", "quantity": 0},
    "P1023": {"name": "Keyboard", "quantity": 5},
    "P1004": {"name": "Headphones", "quantity": 0},
    "P1005": {"name": "Monitor", "quantity": 8}
}


# Common stock-checking function
def check_inventory(product_id: str) -> str:

    product = INVENTORY.get(product_id.upper())

    if product is None:
        return f"Product {product_id} was not found in the inventory."

    if product["quantity"] > 0:
        return (
            f"Product: {product['name']} | "
            f"Product ID: {product_id.upper()} | "
            f"Status: IN STOCK | "
            f"Available quantity: {product['quantity']}"
        )

    return (
        f"Product: {product['name']} | "
        f"Product ID: {product_id.upper()} | "
        f"Status: OUT OF STOCK | "
        f"Available quantity: 0"
    )


# Custom BaseTool with sync and async implementations
class ProductStockChecker(BaseTool):

    name: str = "product_stock_checker"

    description: str = (
        "Checks whether a product is in stock using its product ID. "
        "Input must be a product_id such as P1023."
    )

    def _run(self, product_id: str) -> str:
        """Synchronous stock checker."""
        return check_inventory(product_id)

    async def _arun(self, product_id: str) -> str:
        """Asynchronous stock checker."""
        await asyncio.sleep(0)
        return check_inventory(product_id)


# Create tool object
stock_tool = ProductStockChecker()


# Initialize Groq model
llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
)


# -----------------------------------
# 1. Manual synchronous call
# -----------------------------------
def synchronous_check(product_id):

    print("\n========== SYNCHRONOUS CALL ==========")

    result = stock_tool.invoke({
        "product_id": product_id
    })

    print("Input Product ID:", product_id)
    print("Sync Result:", result)

    return result


# -----------------------------------
# 2. Manual asynchronous call
# -----------------------------------
async def asynchronous_check(product_id):

    print("\n========== ASYNCHRONOUS CALL ==========")

    result = await stock_tool.ainvoke({
        "product_id": product_id
    })

    print("Input Product ID:", product_id)
    print("Async Result:", result)

    return result


# -----------------------------------
# 3. LLM bind_tools() flow
# -----------------------------------
def natural_language_check(user_query):

    print("\n========== BIND_TOOLS FLOW ==========")

    # Bind the stock checker tool to the model
    llm_with_tools = llm.bind_tools([stock_tool])

    # First model call
    print("\nUser Query:", user_query)

    first_response = llm_with_tools.invoke([
        HumanMessage(
            content=(
                "Use the product_stock_checker tool to check the "
                "product mentioned in this request. Do not guess "
                "the stock status.\n\n"
                + user_query
            )
        )
    ])

    print("\nModel Tool Calls:")
    print(first_response.tool_calls)

    # Check whether the model selected the tool
    if not first_response.tool_calls:
        print("The model did not call the stock checker tool.")
        print("Model Response:", first_response.content)
        return

    # Execute the requested tool calls
    tool_messages = []

    for tool_call in first_response.tool_calls:

        if tool_call["name"] == "product_stock_checker":

            arguments = tool_call["args"]

            print("\nTool Arguments:", arguments)

            tool_result = stock_tool.invoke(arguments)

            print("Tool Execution Result:", tool_result)

            tool_messages.append(
                ToolMessage(
                    content=str(tool_result),
                    tool_call_id=tool_call["id"]
                )
            )

    if not tool_messages:
        print("No valid stock-checker tool call was made.")
        return

    # Send tool result back to the model
    final_messages = [
        HumanMessage(content=user_query),
        first_response,
        *tool_messages
    ]

    final_response = llm.invoke(final_messages)

    print("\n========== FINAL MODEL RESPONSE ==========")
    print(final_response.content)


# -----------------------------------
# Main program
# -----------------------------------
def main():

    print("======================================")
    print("     ASYNC PRODUCT STOCK CHECKER")
    print("======================================")

    product_id = input(
        "\nEnter Product ID for manual checking (example P1023): "
    ).strip()

    user_query = input(
        "\nEnter your natural-language query "
        "(example: Is product P1023 in stock?): "
    ).strip()

    if not product_id or not user_query:
        print("Error: Both inputs are required.")
        return

    try:
        # 1. Synchronous execution
        synchronous_check(product_id)

        # 2. Asynchronous execution
        asyncio.run(asynchronous_check(product_id))

        # 3. Natural-language LLM tool flow
        natural_language_check(user_query)

    except Exception as error:
        print("\nAn error occurred:", error)


if __name__ == "__main__":
    main()
