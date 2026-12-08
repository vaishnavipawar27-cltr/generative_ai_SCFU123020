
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
    Read the recipe and extract all ingredients with quantities.

    Include:
    1. Ingredient name
    2. Quantity
    3. Unit
    4. Original number of servings

    Rules:
    - Extract only ingredients mentioned in the recipe.
    - Do not add extra ingredients.
    - Do not guess missing quantities.
    - If original servings are not mentioned, write "Not provided".

    Recipe:
    {recipe_text}

    Present the result in a clear structured list.
    """

    response = llm.invoke(prompt)
    return response.content


# STEP 2: Generate scaled grocery list
def generate_grocery_list(extracted_ingredients, target_servings):

    prompt = f"""
    Create a consolidated grocery list for {target_servings} servings.

    Use ONLY the extracted ingredients given below.
    Do not use the original recipe.

    Instructions:
    1. Scale quantities according to the target servings.
    2. Combine duplicate ingredients.
    3. Keep units clear.
    4. Do not add new ingredients.
    5. Do not invent missing quantities.
    6. If original servings are not provided, explain that
       accurate scaling is not possible.

    Extracted Ingredients:
    {extracted_ingredients}

    Display the final result as a numbered grocery list.
    """

    response = llm.invoke(prompt)
    return response.content


# MAIN PROGRAM
if __name__ == "__main__":

    print("===== RECIPE TO GROCERY LIST PIPELINE =====")

    recipe_text = input("\nEnter your recipe: ")

    if not recipe_text.strip():

        print("Please enter a recipe.")

    else:

        try:
            target_servings = int(input("\nEnter target servings: "))

            if target_servings <= 0:
                print("Servings must be greater than zero.")

            else:

                # Step 1
                print("\n===== STEP 1: EXTRACTED INGREDIENTS =====")

                extracted_ingredients = extract_ingredients(recipe_text)
                print(extracted_ingredients)

                # Step 2
                print("\n===== STEP 2: SCALED GROCERY LIST =====")

                grocery_list = generate_grocery_list(
                    extracted_ingredients,
                    target_servings
                )

                print(grocery_list)

                print("\n===== PIPELINE COMPLETED =====")

        except ValueError:
            print("Please enter a valid whole number for servings.")
