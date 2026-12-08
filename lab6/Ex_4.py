
import os
import json
import requests

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage


# ==========================================
# INITIAL SETUP
# ==========================================

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY not found in .env file")

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
)


# ==========================================
# TOOL 1: GET CURRENT WEATHER
# ==========================================

@tool
def get_weather(city: str) -> str:
    """
    Get the current temperature in Celsius and
    weather conditions for a given city.
    """

    # Find city coordinates
    geo_url = "https://geocoding-api.open-meteo.com/v1/search"

    geo_response = requests.get(
        geo_url,
        params={
            "name": city,
            "count": 1,
            "language": "en",
            "format": "json"
        },
        timeout=15
    )

    geo_response.raise_for_status()

    geo_data = geo_response.json()

    if not geo_data.get("results"):
        return json.dumps({
            "error": f"City not found: {city}"
        })

    location = geo_data["results"][0]

    latitude = location["latitude"]
    longitude = location["longitude"]
    city_name = location["name"]

    # Get current weather
    weather_url = "https://api.open-meteo.com/v1/forecast"

    weather_response = requests.get(
        weather_url,
        params={
            "latitude": latitude,
            "longitude": longitude,
            "current": "temperature_2m,weather_code",
            "timezone": "auto"
        },
        timeout=15
    )

    weather_response.raise_for_status()

    weather_data = weather_response.json()

    current = weather_data["current"]

    temperature = current["temperature_2m"]
    weather_code = current["weather_code"]

    # Convert weather code into readable condition
    weather_conditions = {
        0: "Clear sky",
        1: "Mainly clear",
        2: "Partly cloudy",
        3: "Overcast",
        45: "Fog",
        48: "Depositing rime fog",
        51: "Light drizzle",
        53: "Moderate drizzle",
        55: "Dense drizzle",
        61: "Slight rain",
        63: "Moderate rain",
        65: "Heavy rain",
        71: "Slight snow",
        73: "Moderate snow",
        75: "Heavy snow",
        80: "Rain showers",
        81: "Moderate rain showers",
        82: "Heavy rain showers",
        95: "Thunderstorm"
    }

    conditions = weather_conditions.get(
        weather_code,
        "Other weather condition"
    )

    result = {
        "city": city_name,
        "temperature": temperature,
        "conditions": conditions,
        "unit": "Celsius"
    }

    return json.dumps(result)


# ==========================================
# TOOL 2: RECOMMEND OUTFIT
# ==========================================

@tool
def recommend_outfit(temperature: float, conditions: str) -> str:
    """
    Recommend a suitable everyday outfit based on
    the given temperature and weather conditions.
    """

    if "rain" in conditions.lower() or "drizzle" in conditions.lower():
        outfit = (
            "Wear comfortable clothes, a light waterproof jacket "
            "and suitable rain footwear. Carry an umbrella."
        )

    elif "thunderstorm" in conditions.lower():
        outfit = (
            "Wear comfortable clothes and stay somewhere sheltered "
            "during the storm. Avoid outdoor activities."
        )

    elif temperature >= 30:
        outfit = (
            "Wear light, breathable clothes such as a cotton shirt "
            "and comfortable trousers."
        )

    elif temperature >= 20:
        outfit = (
            "Wear a comfortable T-shirt or shirt with trousers. "
            "Carry a light layer if needed."
        )

    elif temperature >= 10:
        outfit = (
            "Wear a full-sleeved shirt or sweater with long trousers."
        )

    else:
        outfit = (
            "Wear warm layers, a sweater or jacket, and long trousers."
        )

    return outfit


# ==========================================
# BIND BOTH TOOLS TO THE MODEL
# ==========================================

tools = [
    get_weather,
    recommend_outfit
]

llm_with_tools = llm.bind_tools(tools)


# ==========================================
# MAIN PROGRAM
# ==========================================

if __name__ == "__main__":

    print("========================================")
    print("     WEATHER-BASED OUTFIT ASSISTANT")
    print("========================================")

    user_query = input(
        "\nWhat should I wear today? Enter your city: "
    ).strip()

    if not user_query:
        print("Please enter a city or question.")

    else:

        try:

            # ----------------------------------
            # ROUND 1: MODEL SELECTS WEATHER TOOL
            # ----------------------------------

            print("\n===== ROUND 1: WEATHER TOOL SELECTION =====")

            first_response = llm_with_tools.invoke(user_query)

            print("\nModel's first tool_calls:")
            print(first_response.tool_calls)

            weather_call = next(
                (
                    call for call in first_response.tool_calls
                    if call["name"] == "get_weather"
                ),
                None
            )

            if not weather_call:
                print("\nModel did not select get_weather.")
                print("Model response:", first_response.content)
                raise SystemExit

            # Execute weather tool manually
            weather_args = weather_call["args"]

            print("\nExecuting get_weather with:")
            print(weather_args)

            weather_result = get_weather.invoke(weather_args)

            print("\n===== FETCHED WEATHER DATA =====")
            print(weather_result)

            weather_data = json.loads(weather_result)

            if "error" in weather_data:
                print("\nWeather error:", weather_data["error"])
                raise SystemExit

            # ----------------------------------
            # ROUND 2: MODEL SELECTS OUTFIT TOOL
            # ----------------------------------

            print("\n===== ROUND 2: OUTFIT TOOL SELECTION =====")

            # Give the actual weather result back to the model
            messages = [
                HumanMessage(content=user_query),
                first_response,
                ToolMessage(
                    content=weather_result,
                    tool_call_id=weather_call["id"]
                )
            ]

            second_response = llm_with_tools.invoke(messages)

            print("\nModel's second tool_calls:")
            print(second_response.tool_calls)

            outfit_call = next(
                (
                    call for call in second_response.tool_calls
                    if call["name"] == "recommend_outfit"
                ),
                None
            )

            if not outfit_call:
                print("\nModel did not select recommend_outfit.")
                print("Model response:", second_response.content)
                raise SystemExit

            # ----------------------------------
            # CHECK MODEL ARGUMENTS
            # ----------------------------------

            outfit_args = outfit_call["args"]

            print("\n===== MODEL'S OUTFIT ARGUMENTS =====")
            print(outfit_args)

            fetched_temperature = weather_data["temperature"]
            fetched_conditions = weather_data["conditions"]

            model_temperature = outfit_args.get("temperature")
            model_conditions = outfit_args.get("conditions", "")

            temperature_matches = (
                model_temperature is not None
                and abs(float(model_temperature) - float(fetched_temperature)) < 0.01
            )

            conditions_match = (
                str(model_conditions).strip().lower()
                == str(fetched_conditions).strip().lower()
            )

            print("\n===== WEATHER DATA VERIFICATION =====")

            print(
                "Temperature reused correctly:",
                "YES" if temperature_matches else "NO"
            )

            print(
                "Conditions reused correctly:",
                "YES" if conditions_match else "NO"
            )

            # ----------------------------------
            # EXECUTE OUTFIT TOOL MANUALLY
            # ----------------------------------

            print("\n===== OUTFIT TOOL RESULT =====")

            outfit_result = recommend_outfit.invoke(outfit_args)

            print(outfit_result)

            # ----------------------------------
            # FINAL MODEL ANSWER
            # ----------------------------------

            print("\n===== FINAL RECOMMENDATION =====")

            final_messages = messages + [
                second_response,
                ToolMessage(
                    content=outfit_result,
                    tool_call_id=outfit_call["id"]
                )
            ]

            final_response = llm_with_tools.invoke(final_messages)

            print(final_response.content)

            print("\n========================================")
            print("WEATHER OUTFIT PIPELINE COMPLETED!")
            print("========================================")

        except SystemExit:
            pass

        except Exception as e:
            print("\nAn error occurred:", e)
