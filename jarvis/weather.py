"""Free weather from Open-Meteo, which needs no account or key."""
import json
import urllib.parse
import urllib.request

from .errors import ToolError

GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search?count=1&name="
FORECAST_URL = (
    "https://api.open-meteo.com/v1/forecast?current=temperature_2m,weather_code"
    "&daily=temperature_2m_max,temperature_2m_min,precipitation_probability_max&forecast_days=1"
    "&timezone=auto&latitude={latitude}&longitude={longitude}"
)
CONDITIONS = {
    0: "clear", 1: "mostly clear", 2: "partly cloudy", 3: "overcast", 45: "foggy", 48: "foggy",
    51: "light drizzle", 53: "drizzle", 55: "heavy drizzle", 61: "light rain", 63: "rain",
    65: "heavy rain", 66: "freezing rain", 67: "freezing rain", 71: "light snow", 73: "snow",
    75: "heavy snow", 77: "snow", 80: "light showers", 81: "showers", 82: "heavy showers",
    85: "snow showers", 86: "snow showers", 95: "thunderstorms", 96: "thunderstorms with hail",
    99: "thunderstorms with hail",
}


def _get(url, timeout):
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return json.load(response)


def summary(city, timeout=6):
    """One spoken sentence about the weather in a city, now and for the rest of today."""
    try:
        places = _get(GEOCODE_URL + urllib.parse.quote(city), timeout).get("results")
        if not places:
            raise ToolError(f"I could not find a place called {city}.")
        place = places[0]
        data = _get(FORECAST_URL.format(latitude=place["latitude"], longitude=place["longitude"]), timeout)
    except OSError:
        raise ToolError("I could not reach the weather service. The internet may be down.") from None
    now, day = data["current"], data["daily"]
    sky = CONDITIONS.get(now["weather_code"], "unsettled")
    text = (
        f"In {place['name']} it's {now['temperature_2m']:.0f} degrees and {sky}, "
        f"with a high of {day['temperature_2m_max'][0]:.0f} and a low of {day['temperature_2m_min'][0]:.0f}."
    )
    rain = day["precipitation_probability_max"][0]
    if rain is not None and rain >= 40:
        text += f" There's a {rain:.0f} percent chance of rain."
    return text
