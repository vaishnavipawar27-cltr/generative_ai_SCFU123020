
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
    temperature=0
)


# STEP 1: Extract ingredients from recipe
def extract_ingredients(recipe_text):

    prompt = f"""
    You are a recipe ingredient extraction assistant.

    Read the following recipe and extract all ingredients
    with their quantities.

    RECIPE:
    {recipe_text}

    Instructions:
    1. Extract only ingredients mentioned in the recipe.
    2. Include ingredient name and quantity.
    3. Include the measurement unit.
    4. Identify the original number of servings.
    5. Do not add extra ingredients.
    6. Do not guess missing quantities.
    7. If servings are missing, write "Not provided".

    Return the ingredients as a clear numbered list.
    """

    response = llm.invoke(prompt)

    return response.content


# STEP 2: Generate scaled grocery list
def generate_grocery_list(extracted_ingredients, target_servings):

    prompt = f"""
    You are a grocery list assistant.

    Create a consolidated grocery list for
    {target_servings} servings.

    Use ONLY the extracted ingredients provided below.

    EXTRACTED INGREDIENTS:
    {extracted_ingredients}

    Instructions:
    1. Scale quantities according to target servings.
    2. Combine duplicate ingredients.
    3. Keep measurement units clear.
    4. Do not add new ingredients.
    5. Do not invent missing quantities.
    6. If original servings are not provided,
       explain that accurate scaling is not possible.
    7. Show the scaling calculation when possible.

    Return the result as a numbered grocery list.
    """

    response = llm.invoke(prompt)

    return response.content


# MAIN PROGRAM
if __name__ == "__main__":

    print("======================================")
    print("    RECIPE TO GROCERY LIST PIPELINE")
    print("======================================")

    # Get recipe input
    print("\nEnter your recipe.")
    print("Type END on a new line when finished.\n")

    recipe_lines = []

    while True:

        line = input()

        if line.strip() == "END":
            break

        recipe_lines.append(line)

    recipe_text = "\n".join(recipe_lines)

    if not recipe_text.strip():

        print("\nPlease enter a recipe.")

    else:

        try:

            # Get target servings
            target_servings = int(
                input("\nEnter target servings: ")
            )

            if target_servings <= 0:

                print("Servings must be greater than zero.")

            else:

                # STEP 1
                print("\n===== STEP 1: EXTRACTED INGREDIENTS =====")

                extracted_ingredients = extract_ingredients(
                    recipe_text
                )

                print(extracted_ingredients)

                # STEP 2
                print("\n===== STEP 2: SCALED GROCERY LIST =====")

                grocery_list = generate_grocery_list(
                    extracted_ingredients,
                    target_servings
                )

                print(grocery_list)

                print("\n======================================")
                print("PIPELINE COMPLETED SUCCESSFULLY!")
                print("======================================")

        except ValueError:

            print("\nPlease enter a valid whole number for servings.")

        except Exception as e:

            print("\nAn error occurred:", e)
