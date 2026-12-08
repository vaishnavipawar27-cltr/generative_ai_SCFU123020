
import os
from dotenv import load_dotenv

from pydantic import BaseModel, Field
from langchain_groq import ChatGroq
from langchain_core.tools import StructuredTool
from langchain_core.messages import HumanMessage, ToolMessage


load_dotenv()


# --------------------------------------------------
# 1. DEFINE PYDANTIC INPUT SCHEMA
# --------------------------------------------------

class LoanEMIInput(BaseModel):

    principal: float = Field(
        gt=0,
        description="Loan principal amount. Must be greater than zero."
    )

    annual_rate: float = Field(
        ge=0,
        le=30,
        description="Annual interest rate between 0 and 30 percent."
    )

    tenure_months: int = Field(
        gt=0,
        description="Loan tenure in months. Must be greater than zero."
    )


# --------------------------------------------------
# 2. DEFINE EMI CALCULATION FUNCTION
# --------------------------------------------------

def calculate_emi(
    principal: float,
    annual_rate: float,
    tenure_months: int
) -> str:

    monthly_rate = annual_rate / (12 * 100)

    if monthly_rate == 0:
        emi = principal / tenure_months

    else:
        emi = (
            principal
            * monthly_rate
            * (1 + monthly_rate) ** tenure_months
        ) / (
            (1 + monthly_rate) ** tenure_months - 1
        )

    total_payment = emi * tenure_months
    total_interest = total_payment - principal

    return (
        f"Loan Principal: Rs. {principal:,.2f}\n"
        f"Annual Interest Rate: {annual_rate}%\n"
        f"Tenure: {tenure_months} months\n"
        f"Monthly EMI: Rs. {emi:,.2f}\n"
        f"Total Interest: Rs. {total_interest:,.2f}\n"
        f"Total Payment: Rs. {total_payment:,.2f}"
    )


# --------------------------------------------------
# 3. CREATE STRUCTUREDTOOL
# --------------------------------------------------

emi_tool = StructuredTool.from_function(
    func=calculate_emi,
    name="calculate_loan_emi",
    description=(
        "Calculate monthly EMI, total interest, and total payment "
        "using principal, annual_rate, and tenure_months."
    ),
    args_schema=LoanEMIInput
)


# --------------------------------------------------
# 4. INITIALIZE GROQ MODEL AND BIND TOOL
# --------------------------------------------------

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
)

tools = [emi_tool]

llm_with_tools = llm.bind_tools(tools)


# --------------------------------------------------
# 5. GET USER INPUT
# --------------------------------------------------

print("\n===================================")
print("       LOAN EMI CALCULATOR")
print("===================================")

user_query = input(
    "\nEnter your loan query: "
).strip()

if not user_query:
    print("Please enter a valid loan query.")

else:

    print("\nUSER QUERY:")
    print(user_query)

    messages = [
        HumanMessage(content=user_query)
    ]

    # --------------------------------------------------
    # 6. GET MODEL'S SUGGESTED TOOL CALL
    # --------------------------------------------------

    response = llm_with_tools.invoke(messages)

    print("\nMODEL SUGGESTED TOOL CALLS:")

    if not response.tool_calls:

        print("The model did not suggest a tool call.")
        print("Model response:", response.content)

    else:

        for call in response.tool_calls:

            print("Tool Name:", call["name"])
            print("Arguments:", call["args"])

        # Keep original AI response.
        messages.append(response)

        # --------------------------------------------------
        # 7. MANUALLY EXECUTE TOOL CALL
        # --------------------------------------------------

        for call in response.tool_calls:

            if call["name"] == "calculate_loan_emi":

                try:
                    result = emi_tool.invoke(call["args"])

                except Exception as error:
                    result = (
                        f"Input validation or calculation error: {error}"
                    )

                print("\nMANUALLY EXECUTED TOOL RESULT:")
                print(result)

                # Send tool result back to the model.
                messages.append(
                    ToolMessage(
                        content=str(result),
                        tool_call_id=call["id"]
                    )
                )

        # --------------------------------------------------
        # 8. GET FINAL MODEL ANSWER
        # --------------------------------------------------

        print("\nFINAL MODEL ANSWER:")

        final_response = llm.invoke(messages)

        print(final_response.content)
