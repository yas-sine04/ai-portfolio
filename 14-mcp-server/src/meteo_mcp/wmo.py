"""Codes météo WMO (champ weather_code d'Open-Meteo), en français."""

WMO_CODES = {
    0: "ciel clair", 1: "plutôt dégagé", 2: "partiellement nuageux", 3: "couvert",
    45: "brouillard", 48: "brouillard givrant",
    51: "bruine légère", 53: "bruine modérée", 55: "bruine dense",
    56: "bruine verglaçante légère", 57: "bruine verglaçante dense",
    61: "pluie faible", 63: "pluie modérée", 65: "pluie forte",
    66: "pluie verglaçante faible", 67: "pluie verglaçante forte",
    71: "neige faible", 73: "neige modérée", 75: "neige forte", 77: "grains de neige",
    80: "averses faibles", 81: "averses modérées", 82: "averses violentes",
    85: "averses de neige faibles", 86: "averses de neige fortes",
    95: "orage", 96: "orage avec grêle faible", 99: "orage avec grêle forte",
}


def describe(code) -> str:
    if code is None:
        return "inconnu"
    return WMO_CODES.get(int(code), f"code {int(code)}")
