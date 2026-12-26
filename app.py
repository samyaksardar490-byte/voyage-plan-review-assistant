"""Voyage Plan Review Assistant: route calculations first, review second."""
from __future__ import annotations

import json
from pathlib import Path

import folium
import pandas as pd
import plotly.express as px
import streamlit as st
from streamlit_folium import st_folium



import math
import os
from typing import Any

import requests
import searoute as sr
from pydantic import BaseModel, ConfigDict

OFFLINE_PORTS = [
    {"name": "Singapore", "country": "Singapore", "latitude": 1.2644, "longitude": 103.8220},
    {"name": "Rotterdam", "country": "Netherlands", "latitude": 51.9225, "longitude": 4.4792},
    {"name": "Mumbai / JNPT", "country": "India", "latitude": 18.9490, "longitude": 72.9520},
    {"name": "Fujairah", "country": "United Arab Emirates", "latitude": 25.1288, "longitude": 56.3265},
    {"name": "Houston", "country": "United States", "latitude": 29.7604, "longitude": -95.3698},
    {"name": "Santos", "country": "Brazil", "latitude": -23.9608, "longitude": -46.3336},
    {"name": "Shanghai", "country": "China", "latitude": 31.2304, "longitude": 121.4737},
    {"name": "Durban", "country": "South Africa", "latitude": -29.8587, "longitude": 31.0218},
    {"name": "Suez", "country": "Egypt", "latitude": 29.9668, "longitude": 32.5498},
    {"name": "Gibraltar", "country": "Gibraltar", "latitude": 36.1408, "longitude": -5.3536},
    {"name": "New York", "country": "United States", "latitude": 40.6892, "longitude": -74.0445},
    {"name": "Los Angeles", "country": "United States", "latitude": 33.7405, "longitude": -118.2720},
    {"name": "Antwerp", "country": "Belgium", "latitude": 51.2194, "longitude": 4.4025},
    {"name": "Busan", "country": "South Korea", "latitude": 35.1796, "longitude": 129.0756},
    {"name": "Tokyo", "country": "Japan", "latitude": 35.4437, "longitude": 139.6380},
    {"name": "Hong Kong", "country": "China", "latitude": 22.3193, "longitude": 114.1694},
    {"name": "Jebel Ali", "country": "United Arab Emirates", "latitude": 24.9857, "longitude": 55.0273},
    {"name": "Port Said", "country": "Egypt", "latitude": 31.2653, "longitude": 32.3019},
    {"name": "Cape Town", "country": "South Africa", "latitude": -33.9249, "longitude": 18.4241},
    {"name": "Sydney", "country": "Australia", "latitude": -33.8688, "longitude": 151.2093},
]

PASSAGE_RESTRICTIONS = ["suez", "panama", "babalmandab", "ormuz", "gibraltar", "bosporus",
                        "malacca", "sunda", "chili", "south_africa", "northwest"]

CO2_FACTORS = {"VLSFO": 3.151, "MGO": 3.206, "HFO": 3.114}
NM_PER_KM = 1 / 1.852


def route(start: tuple[float, float], end: tuple[float, float], restrictions: list[str] | None = None,
          *, return_passages: bool = False) -> dict[str, Any]:
    """Route coordinates are (longitude, latitude); searoute returns GeoJSON."""
    result = sr.searoute(list(start), list(end), units="naut", restrictions=restrictions or [],
                         return_passages=return_passages)
    distance_nm = float(result["properties"]["length"])
    coordinates = result.get("geometry", {}).get("coordinates", [])
    if not math.isfinite(distance_nm) or distance_nm <= 0 or len(coordinates) < 2:
        raise ValueError(f"No navigable graph route found from {start} to {end} with restrictions {restrictions or []}.")
    return {"geometry": result["geometry"], "distance_nm": distance_nm, "properties": result["properties"]}


def route_through(waypoints: list[tuple[float, float]], restrictions: list[str] | None = None) -> dict[str, Any]:
    """Join computed sea-lane segments through [longitude, latitude] waypoints."""
    if len(waypoints) < 2:
        raise ValueError("At least two route waypoints are required")
    features = [route(a, b, restrictions, return_passages=True) for a, b in zip(waypoints, waypoints[1:])]
    coordinates: list[list[float]] = []
    for feature in features:
        segment = feature["geometry"]["coordinates"]
        coordinates.extend(segment if not coordinates else segment[1:])
    passages = sorted({passage for item in features
                       for passage in item["properties"].get("traversed_passages", [])})
    return {"geometry": {"type": "LineString", "coordinates": coordinates},
            "distance_nm": sum(item["distance_nm"] for item in features),
            "properties": {"segments": len(features), "traversed_passages": passages}}


def geocode_places(name: str, *, timeout: float = 8.0) -> dict[str, Any]:
    """Look up a port/city using Open-Meteo; return offline matches when unavailable."""
    query = name.strip()
    if not query:
        return {"results": [], "source": "none", "error": "Enter a port or city name."}
    try:
        response = requests.get("https://geocoding-api.open-meteo.com/v1/search",
                                params={"name": query, "count": 5, "format": "json"}, timeout=timeout)
        response.raise_for_status()
        body = response.json()
        results = [{"name": item.get("name", query), "country": item.get("country", ""),
                    "latitude": float(item["latitude"]), "longitude": float(item["longitude"]),
                    "admin1": item.get("admin1", ""), "id": item.get("id")} for item in body.get("results", [])]
        if results:
            return {"results": results, "source": "Open-Meteo", "error": None}
        error = f"No online match found for ‘{query}’. Showing offline port matches when available."
    except (requests.RequestException, ValueError, KeyError) as exc:
        results = []
        error = f"Online geocoding unavailable ({exc}); showing offline port matches when available."
    q = query.casefold()
    fallback = [dict(item) for item in OFFLINE_PORTS
                if q in item["name"].casefold() or q in item["country"].casefold()]
    return {"results": fallback[:5], "source": "offline" if fallback else "none", "error": error}


def live_conditions(latitude: float, longitude: float, *, manual: bool = False,
                    manual_weather: dict[str, float | None] | None = None,
                    timeout: float = 12.0) -> dict[str, Any]:
    """Fetch sea state and forecast; API coordinates use latitude,longitude."""
    if manual:
        return {"source": "manual", **(manual_weather or {})}
    result: dict[str, Any] = {"source": "Open-Meteo", "wave_height_m": None, "wave_period_s": None,
                              "wind_speed_kn": None, "wind_direction_deg": None, "errors": []}
    params = {"latitude": latitude, "longitude": longitude, "cell_selection": "sea", "forecast_days": 1,
              "hourly": "wave_height,wave_period"}
    try:
        marine = requests.get("https://marine-api.open-meteo.com/v1/marine", params=params, timeout=timeout)
        marine.raise_for_status()
        data = marine.json().get("hourly", {})
        for key, source in (("wave_height_m", "wave_height"), ("wave_period_s", "wave_period")):
            vals = data.get(source) or []
            result[key] = next((v for v in vals if v is not None), None)
    except (requests.RequestException, ValueError) as exc:
        result["errors"].append(f"Marine: {exc}")
    weather_params = {"latitude": latitude, "longitude": longitude, "cell_selection": "sea",
                      "forecast_days": 1, "wind_speed_unit": "kn", "hourly": "wind_speed_10m,wind_direction_10m"}
    try:
        weather = requests.get("https://api.open-meteo.com/v1/forecast", params=weather_params, timeout=timeout)
        weather.raise_for_status()
        data = weather.json().get("hourly", {})
        for key, source in (("wind_speed_kn", "wind_speed_10m"), ("wind_direction_deg", "wind_direction_10m")):
            vals = data.get(source) or []
            result[key] = next((v for v in vals if v is not None), None)
    except (requests.RequestException, ValueError) as exc:
        result["errors"].append(f"Weather: {exc}")
    return result


def fuel_burn(distance_nm: float, speed_kn: float, daily_burn_mt: float, *,
              reference_speed_kn: float = 13.5, admiralty: bool = True) -> float:
    """Admiralty/cubic law: daily consumption scales with speed cubed."""
    if speed_kn <= 0 or reference_speed_kn <= 0 or daily_burn_mt < 0 or distance_nm < 0:
        raise ValueError("Distance and burn must be nonnegative; speed must be positive")
    scaled_daily = daily_burn_mt * ((speed_kn / reference_speed_kn) ** 3 if admiralty else 1.0)
    return scaled_daily * distance_nm / (speed_kn * 24)


def voyage_metrics(distance_nm: float, speed_kn: float, daily_burn_mt: float,
                   bunker_rob_mt: float, safety_reserve_mt: float, *, fuel_type: str = "VLSFO",
                   fuel_price_usd_mt: float = 0.0,
                   reference_speed_kn: float = 13.5,
                   eua_price_eur_t: float = 86.0, ets_scope_pct: float = 100.0,
                   ets_surrender_factor: float = 1.0) -> dict[str, float | str | bool]:
    if fuel_type not in CO2_FACTORS:
        raise ValueError(f"Unsupported fuel type: {fuel_type}")
    hours = distance_nm / speed_kn
    burn = fuel_burn(distance_nm, speed_kn, daily_burn_mt, reference_speed_kn=reference_speed_kn)
    co2 = burn * CO2_FACTORS[fuel_type]
    ets = co2 * (ets_scope_pct / 100) * ets_surrender_factor * eua_price_eur_t
    remaining = bunker_rob_mt - burn
    return {"distance_nm": distance_nm, "speed_kn": speed_kn, "eta_hours": hours,
            "eta_days": hours / 24, "fuel_burn_mt": burn, "bunker_rob_mt": bunker_rob_mt,
            "remaining_rob_mt": remaining, "safety_reserve_mt": safety_reserve_mt,
            "reserve_margin_mt": remaining - safety_reserve_mt, "reserve_alert": remaining < safety_reserve_mt,
            "co2_mt": co2, "co2_factor": CO2_FACTORS[fuel_type], "ets_scope_pct": ets_scope_pct,
            "eua_price_eur_t": eua_price_eur_t, "ets_cost_eur": ets,
            "fuel_price_usd_mt": fuel_price_usd_mt, "bunker_cost_usd": burn * fuel_price_usd_mt}


def build_comparison(plan: dict[str, Any], *, weather: dict[str, Any] | None = None,
                     restricted_distance_nm: float | None = None) -> dict[str, Any]:
    """Compare baseline with slow-steam, weather and optional diversion cases."""
    base_distance = float(plan["distance_nm"])
    base_speed = float(plan["speed_kn"])
    common = {"daily_burn_mt": float(plan["daily_burn_mt"]), "bunker_rob_mt": float(plan["bunker_rob_mt"]),
              "safety_reserve_mt": float(plan["safety_reserve_mt"]), "fuel_type": plan.get("fuel_type", "VLSFO"),
              "fuel_price_usd_mt": float(plan.get("fuel_price_usd_mt", 0)),
              "reference_speed_kn": float(plan.get("reference_speed_kn", 13.5)),
              "eua_price_eur_t": float(plan.get("eua_price_eur_t", 86)),
              "ets_scope_pct": float(plan.get("ets_scope_pct", 100)),
              "ets_surrender_factor": float(plan.get("ets_surrender_factor", 1))}
    baseline = {"name": "Original plan", "metrics": voyage_metrics(base_distance, base_speed, **common)}
    options = []
    eta_window_hours = float(plan.get("eta_window_hours", 0))
    if eta_window_hours > 0 and base_distance > 0:
        target_speed = base_distance / eta_window_hours
        options.append({"name": "ETA-window speed", "metrics": voyage_metrics(base_distance, target_speed, **common)})
    else:
        slow_speed = float(plan.get("slow_speed_kn", base_speed * .9))
        options.append({"name": "Slow-steam", "metrics": voyage_metrics(base_distance, slow_speed, **common)})
    weather_speed = float(plan.get("weather_speed_kn", max(1.0, base_speed * .94)))
    weather_distance = base_distance + float(plan.get("weather_extra_nm", 0))
    options.append({"name": "Weather-adjusted route", "metrics": voyage_metrics(weather_distance, weather_speed, **common),
                    "weather": weather or {}})
    if restricted_distance_nm is not None:
        options.append({"name": "Restricted-passage diversion", "metrics": voyage_metrics(restricted_distance_nm, base_speed, **common)})
    return {"original": baseline, "alternatives": options[:3]}


def _route_passages(feature: dict[str, Any]) -> list[str]:
    return list(feature.get("properties", {}).get("traversed_passages", []))


def _arctic_guard(feature: dict[str, Any], start: tuple[float, float],
                  end: tuple[float, float]) -> tuple[bool, str | None]:
    coordinates = feature.get("geometry", {}).get("coordinates", [])
    polar_endpoint = abs(start[1]) > 66.5 or abs(end[1]) > 66.5
    if not polar_endpoint and any(abs(float(point[1])) > 66.5 for point in coordinates):
        return False, "Excluded: route geometry crosses latitude 66.5 degrees."
    return True, None


def optimize_routes(start: tuple[float, float], end: tuple[float, float], plan: dict[str, Any], *,
                    min_speed_kn: float = 9.5, max_speed_kn: float = 15.5,
                    daily_hire_usd: float = 15000.0, eur_usd: float = 1.0672,
                    suez_toll_usd: float = 0.0, panama_toll_usd: float = 0.0,
                    risk_surcharge_usd: float = 0.0, optimization_goal: str = "Lowest Total Cost ($)",
                    route_restrictions: list[str] | None = None,
                    weather_route: dict[str, Any] | None = None,
                    planned_route: dict[str, Any] | None = None) -> dict[str, Any]:
    """Build and deterministically rank route candidates. No LLM calls are made."""
    if min_speed_kn <= 0 or max_speed_kn < min_speed_kn:
        raise ValueError("Speed range must be positive and max speed must be at least min speed.")
    base_speed = float(plan["speed_kn"])
    reference_speed = float(plan.get("reference_speed_kn", 13.5))
    daily_burn = float(plan["daily_burn_mt"])
    fuel_type = str(plan.get("fuel_type", "VLSFO"))
    fuel_price = float(plan.get("fuel_price_usd_mt", 0))
    eua_price = float(plan.get("eua_price_eur_t", 86))
    ets_scope = float(plan.get("ets_scope_pct", 100))
    surrender = float(plan.get("ets_surrender_factor", 1))
    eta_window_hours = float(plan.get("eta_window_hours", 0))
    selected_restrictions = sorted(set(route_restrictions or []))
    shortest_feature = route(start, end, ["northwest"], return_passages=True)
    allowed, reason = _arctic_guard(shortest_feature, start, end)
    if not allowed:
        raise ValueError(reason or "Base route failed Arctic guardrail.")

    candidates: list[dict[str, Any]] = []
    exclusions: list[str] = []

    def add_candidate(route_id: str, name: str, feature: dict[str, Any], speed_kn: float,
                      *, distance_override: float | None = None) -> None:
        valid, why = _arctic_guard(feature, start, end)
        if not valid:
            exclusions.append(f"{name}: {why}")
            return
        distance_nm = float(distance_override if distance_override is not None else feature["distance_nm"])
        metrics = voyage_metrics(distance_nm, speed_kn, daily_burn,
                                 float(plan.get("bunker_rob_mt", 0)),
                                 float(plan.get("safety_reserve_mt", 0)),
                                 fuel_type=fuel_type, fuel_price_usd_mt=fuel_price,
                                 reference_speed_kn=reference_speed, eua_price_eur_t=eua_price,
                                 ets_scope_pct=ets_scope, ets_surrender_factor=surrender)
        eta_ok = eta_window_hours <= 0 or float(metrics["eta_hours"]) <= eta_window_hours + 1e-9
        properties = feature.get("properties", {})
        passages = _route_passages(feature)
        toll = (suez_toll_usd if "suez" in passages else 0.0) + (panama_toll_usd if "panama" in passages else 0.0)
        risk = risk_surcharge_usd if {"suez", "babalmandab"}.intersection(passages) else 0.0
        sea_days = float(metrics["eta_days"])
        hire = sea_days * daily_hire_usd
        ets_usd = float(metrics["ets_cost_eur"]) * eur_usd
        bunker = float(metrics["bunker_cost_usd"])
        total = bunker + ets_usd + hire + toll + risk
        candidates.append({"route_id": route_id, "name": name, "geometry": feature["geometry"],
                           "passages": passages, "distance_nm": distance_nm, "sea_days": sea_days,
                           "speed_kn": speed_kn, "eta_status": "FEASIBLE" if eta_ok else "ETA_BREACH",
                           "fuel_mt": float(metrics["fuel_burn_mt"]), "bunker_cost_usd": bunker,
                           "co2_mt": float(metrics["co2_mt"]), "eu_ets_eur": float(metrics["ets_cost_eur"]),
                           "eu_ets_usd": ets_usd, "canal_toll_usd": toll,
                           "risk_surcharge_usd": risk, "hire_cost_usd": hire,
                           "total_voyage_cost_usd": total,
                           "cost_per_nm": total / distance_nm if distance_nm else 0.0,
                           "eta_feasible": eta_ok})

    planned_distance = float(plan.get("distance_nm", shortest_feature["distance_nm"]))
    original_feature = planned_route or shortest_feature
    add_candidate("original_planned", "Original / Planned", original_feature, base_speed,
                  distance_override=planned_distance)
    add_candidate("shortest_planned", "Shortest Sea Route (Planned Speed)", shortest_feature, base_speed)
    if selected_restrictions:
        try:
            restricted_feature = route(start, end, sorted(set(selected_restrictions + ["northwest"])),
                                       return_passages=True)
            add_candidate("user_restricted", "User Passage Restrictions", restricted_feature, base_speed)
        except Exception as exc:
            exclusions.append(f"User Passage Restrictions: routing failed or Arctic guardrail blocked it ({exc})")

    step = 0.25
    speed_count = int(math.floor((max_speed_kn - min_speed_kn) / step + 1e-9))
    speeds = [round(min_speed_kn + i * step, 2) for i in range(speed_count + 1)]
    if not speeds or speeds[-1] < max_speed_kn - 1e-9:
        speeds.append(round(max_speed_kn, 2))
    speed_options = []
    base_passages = set(_route_passages(shortest_feature))
    fixed_toll = (suez_toll_usd if "suez" in base_passages else 0.0) + (panama_toll_usd if "panama" in base_passages else 0.0)
    fixed_risk = risk_surcharge_usd if {"suez", "babalmandab"}.intersection(base_passages) else 0.0
    for speed in speeds:
        eta_hours = float(shortest_feature["distance_nm"]) / speed
        if eta_window_hours <= 0 or eta_hours <= eta_window_hours + 1e-9:
            burn = fuel_burn(float(shortest_feature["distance_nm"]), speed, daily_burn,
                             reference_speed_kn=reference_speed)
            co2 = burn * CO2_FACTORS[fuel_type]
            ets_usd = co2 * (ets_scope / 100) * surrender * eua_price * eur_usd
            total = (burn * fuel_price + ets_usd + eta_hours / 24 * daily_hire_usd + fixed_toll + fixed_risk)
            speed_options.append((total, speed))
    selected_speed = min(speed_options)[1] if speed_options else max(speeds)
    add_candidate("shortest_optimal", "Shortest Sea Route (Optimal Speed)", shortest_feature, selected_speed)

    passages = set(_route_passages(shortest_feature))
    bypasses: list[tuple[str, str, list[tuple[float, float]]]] = []
    if {"suez", "babalmandab"}.intersection(passages):
        bypasses.append(("cape_bypass", "Cape of Good Hope Bypass", [start, (18.0, -35.0), end]))
    if "panama" in passages:
        bypasses.append(("cape_horn_bypass", "Cape Horn / Southern Bypass", [start, (-67.0, -56.0), end]))
    for route_id, name, waypoints in bypasses:
        try:
            feature = route_through(waypoints, ["northwest"])
            add_candidate(route_id, name, feature, base_speed)
        except Exception as exc:
            exclusions.append(f"{name}: routing failed ({exc})")
    if "malacca" in passages:
        try:
            feature = route(start, end, ["malacca", "northwest"], return_passages=True)
            add_candidate("malacca_bypass", "Malacca Restricted Alternative", feature, base_speed)
        except Exception as exc:
            exclusions.append(f"Malacca Restricted Alternative: routing failed ({exc})")
    if weather_route:
        add_candidate("weather_diversion", "Weather Diversion", weather_route, base_speed)

    if not candidates:
        raise ValueError("No valid candidate route was generated.")
    feasible = [candidate for candidate in candidates if candidate["eta_feasible"]]
    route_candidates = [item for item in candidates if item["route_id"] != "original_planned"] or candidates
    shortest = min(route_candidates, key=lambda item: item["distance_nm"])
    economic_pool = feasible or candidates
    most_economic = min(economic_pool, key=lambda item: item["total_voyage_cost_usd"])

    if optimization_goal == "Shortest Distance (NM)":
        recommended = shortest
    elif optimization_goal == "Lowest CO2 / Fuel":
        recommended = min(feasible or candidates, key=lambda item: (item["co2_mt"], item["fuel_mt"]))
    else:
        recommended = most_economic

    ranked = sorted(candidates, key=lambda item: (not item["eta_feasible"], item["total_voyage_cost_usd"]))
    economic_ranking = [{"rank": index + 1, **{key: item[key] for key in
                         ("route_id", "name", "distance_nm", "sea_days", "speed_kn", "eta_status",
                          "fuel_mt", "bunker_cost_usd", "co2_mt", "eu_ets_eur", "eu_ets_usd",
                          "canal_toll_usd", "risk_surcharge_usd", "hire_cost_usd",
                          "total_voyage_cost_usd", "cost_per_nm")}}
                        for index, item in enumerate(ranked)]

    break_even = None
    canal = next((item for item in candidates if item["route_id"] == "shortest_planned" and
                  {"suez", "panama"}.intersection(item["passages"])), None)
    bypass = next((item for item in candidates if item["route_id"] in {"cape_bypass", "cape_horn_bypass"}), None)
    if canal and bypass:
        break_even = (bypass["total_voyage_cost_usd"] - bypass["canal_toll_usd"] -
                      (canal["total_voyage_cost_usd"] - canal["canal_toll_usd"]))
    return {"candidates": candidates, "economic_ranking": economic_ranking,
            "shortest_route_id": shortest["route_id"],
            "most_economic_route_id": most_economic["route_id"],
            "recommended_route_id": recommended["route_id"],
            "optimization_goal": optimization_goal,
            "break_even_canal_toll_usd": break_even,
            "eta_breach_fallback": not bool(feasible), "exclusions": exclusions}


def geojson_line(coordinates: list[list[float]]) -> dict[str, Any]:
    """Helper for rendering an input track in map views."""
    return {"type": "Feature", "geometry": {"type": "LineString", "coordinates": coordinates}, "properties": {}}


class VoyageReview(BaseModel):
    model_config = ConfigDict(extra="forbid")
    original_voyage_plan: str
    identified_problems: list[str]
    alternative_recommendations: list[str]
    expected_fuel_difference: str
    eta_difference: str
    operational_limitations: list[str]
    items_requiring_human_verification: list[str]


SYSTEM_PROMPT = """You are a marine voyage plan review assistant. Interpret the supplied deterministic engine JSON only.
Never calculate, recalculate, round, or infer a numeric value. Every number you state must be copied exactly from an engine JSON value and identified with its alternative. Return JSON with exactly these seven keys: original_voyage_plan, identified_problems, alternative_recommendations, expected_fuel_difference, eta_difference, operational_limitations, items_requiring_human_verification.
Use economic_ranking, shortest_route_id, most_economic_route_id, and break_even_canal_toll_usd directly when present. Do not recalculate their values. Include these deck and commercial verification items: ECDIS appraisal; UKC, squat and tides; NAVAREA warnings; ECA fuel changeover; charter-party weather clauses; piracy/HRA; Master's authority. State that engine comparisons are advisory and live weather is time and location dependent."""

HUMAN_CHECKS = ["ECDIS appraisal and route validation", "UKC, squat and tides at each critical transit",
                "Current NAVAREA warnings and navigational notices", "ECA fuel changeover timing and fuel compatibility",
                "Charter-party weather clauses and notice requirements", "Piracy / HRA guidance and current security posture",
                "Master's authority to alter route or speed"]


def _demo(engine_output: dict[str, Any]) -> dict[str, Any]:
    baseline = engine_output["original"]["metrics"]
    alts = engine_output["alternatives"]
    def diff(item: dict[str, Any]) -> tuple[float, float]:
        m = item["metrics"]
        return float(m["fuel_burn_mt"]) - float(baseline["fuel_burn_mt"]), float(m["eta_days"]) - float(baseline["eta_days"])
    ranked = [(item, *diff(item)) for item in alts]
    best = min(ranked, key=lambda row: row[1]) if ranked else None
    recs = [f"{item['name']}: engine fuel burn {item['metrics']['fuel_burn_mt']:.2f} MT; ETA {item['metrics']['eta_days']:.2f} days." for item in alts]
    ranking = engine_output.get("economic_ranking", [])
    shortest_id = engine_output.get("shortest_route_id")
    economic_id = engine_output.get("most_economic_route_id")
    if ranking and shortest_id:
        shortest = next((item for item in ranking if item.get("route_id") == shortest_id), None)
        if shortest:
            recs.append(f"Shortest route: {shortest['name']} ({shortest['distance_nm']:.1f} NM; ${shortest['total_voyage_cost_usd']:,.2f}).")
    if ranking and economic_id:
        economic = next((item for item in ranking if item.get("route_id") == economic_id), None)
        if economic:
            recs.append(f"Most economical route: {economic['name']} ({economic['distance_nm']:.1f} NM; ${economic['total_voyage_cost_usd']:,.2f}; {economic['eta_status']}).")
    fuel_text = "No computed alternatives." if best is None else f"{best[0]['name']} changes fuel by {best[1]:+.2f} MT versus original."
    eta_text = "No computed alternatives." if best is None else f"{best[0]['name']} changes ETA by {best[2]:+.2f} days versus original."
    alert = "Reserve below safety threshold." if baseline["reserve_alert"] else "Original plan remains above the stated safety reserve."
    limitations = ["Live marine and wind data can be missing, stale, or unavailable.",
                   "Route geometry and emissions scope are planning estimates; verify applicable voyage rules.",
                   "Distance/routing graph is non-navigational; canal dues, war-risk quotes, and hire rates are user-entered estimates requiring chartering/broker confirmation."]
    break_even = engine_output.get("break_even_canal_toll_usd")
    if break_even is not None:
        limitations.append(f"Engine break-even canal toll/risk threshold: ${break_even:,.2f}.")
    return VoyageReview(original_voyage_plan=f"Original plan: {baseline['distance_nm']} NM at {baseline['speed_kn']} kn; engine burn {baseline['fuel_burn_mt']:.2f} MT and ETA {baseline['eta_days']:.2f} days.",
                        identified_problems=[alert] if baseline["reserve_alert"] else [],
                        alternative_recommendations=recs,
                        expected_fuel_difference=fuel_text, eta_difference=eta_text,
                        operational_limitations=limitations,
                        items_requiring_human_verification=HUMAN_CHECKS).model_dump()


def review_voyage(engine_output: dict[str, Any], *, api_key: str | None = None,
                  model: str = "gpt-4o-mini") -> dict[str, Any]:
    """Use Demo Mode without a key; validate all model output against the schema."""
    key = api_key or os.getenv("OPENAI_API_KEY")
    if not key:
        return _demo(engine_output)
    from openai import OpenAI
    client = OpenAI(api_key=key)
    response = client.chat.completions.create(
        model=model, temperature=0,
        response_format={"type": "json_object"},
        messages=[{"role": "system", "content": SYSTEM_PROMPT},
                  {"role": "user", "content": json.dumps(engine_output, allow_nan=False)}],
    )
    content = response.choices[0].message.content or "{}"
    parsed = json.loads(content)
    return VoyageReview.model_validate(parsed).model_dump()


st.set_page_config(page_title="Voyage Plan Review Assistant", page_icon="anchor", layout="wide")
st.title("Voyage Plan Review Assistant")
st.caption("Deterministic voyage calculations first. Structured review second.")


@st.cache_data(ttl=3600, show_spinner=False)
def cached_geocode(query: str) -> dict:
    return geocode_places(query)


def port_picker(label: str, key: str, default: str) -> tuple[tuple[float, float], dict]:
    query = st.sidebar.text_input(label, value=default, key=f"{key}_query").strip()
    if not query:
        st.sidebar.error(f"Enter a {label.lower()} name.")
        st.stop()
    lookup = cached_geocode(query)
    if lookup.get("error"):
        st.sidebar.warning(lookup["error"])
    results = lookup["results"]
    if not results:
        st.sidebar.error(f"No match found for '{query}'. Check spelling or connection and try again.")
        st.sidebar.info("Offline lookup includes Singapore, Rotterdam, Mumbai/JNPT, Fujairah, Houston, Santos, Shanghai, Durban, Suez, Gibraltar, and 10 other major ports.")
        st.stop()
    labels = [f"{p['name']}, {p.get('country', '')} | {p['latitude']:.4f}, {p['longitude']:.4f}" for p in results]
    index = st.sidebar.selectbox(f"{label} match", range(len(results)), format_func=lambda i: labels[i], key=f"{key}_match")
    place = results[index]
    identity = f"{key}_{place['name']}_{place['latitude']}_{place['longitude']}"
    lat = st.sidebar.number_input(f"{label} latitude", -90.0, 90.0, float(place["latitude"]), .0001, format="%.4f", key=f"{identity}_lat")
    lon = st.sidebar.number_input(f"{label} longitude", -180.0, 180.0, float(place["longitude"]), .0001, format="%.4f", key=f"{identity}_lon")
    resolved = {**place, "latitude": float(lat), "longitude": float(lon)}
    return (float(lon), float(lat)), resolved


cases_path = Path(__file__).with_name("sample_cases.json")
cases_data = json.loads(cases_path.read_text(encoding="utf-8"))
cases = cases_data["cases"]
mode = st.sidebar.radio("Mode", ["Sample voyage", "Custom route"], horizontal=True)
selected: dict
plan: dict
route_start: tuple[float, float]
route_end: tuple[float, float]
custom_via: tuple[float, float] | None = None
charter_clause = ""
map_original_route = map_alternative_route = None
restricted_distance = None

if mode == "Sample voyage":
    selected = st.sidebar.selectbox("Sample voyage", cases, format_func=lambda case: case["name"])
    plan = dict(selected["plan"])
    charter_clause = str(plan.get("charter_party_weather_clause", ""))
    track = selected["track"]
    route_start, route_end = tuple(track[0]), tuple(track[-1])
    request = selected.get("route_request")
    if request:
        route_start, route_end = tuple(request["start"]), tuple(request["end"])
        map_original_route = route(route_start, route_end)
        via = request.get("via_waypoint")
        waypoints = [route_start] + ([tuple(via)] if via else []) + [route_end]
        map_alternative_route = route_through(waypoints, sorted(set(request.get("restrictions", []) + ["northwest"])))
        restricted_distance = map_alternative_route["distance_nm"]
    else:
        map_original_route = route_through([tuple(point) for point in track])
        alt_track = selected.get("alternative_track", track)
        map_alternative_route = route_through([tuple(point) for point in alt_track])
else:
    st.sidebar.subheader("Departure and destination")
    route_start, departure = port_picker("Departure port", "departure", "Singapore")
    route_end, destination = port_picker("Destination port", "destination", "Rotterdam")
    via_text = st.sidebar.text_input("Via waypoint (lat, lon)", placeholder="Example: -35.0, 18.0")
    if via_text.strip():
        try:
            via_lat, via_lon = [float(value.strip()) for value in via_text.split(",", 1)]
            if not (-90 <= via_lat <= 90 and -180 <= via_lon <= 180):
                raise ValueError("Latitude must be -90 to 90 and longitude -180 to 180.")
            custom_via = (via_lon, via_lat)
        except ValueError as exc:
            st.sidebar.error(f"Waypoint must be entered as latitude, longitude: {exc}")
    restrictions = st.sidebar.multiselect("Passage restrictions", PASSAGE_RESTRICTIONS, default=[])
    effective_restrictions = sorted(set(restrictions + ["northwest"]))
    points = [route_start] + ([custom_via] if custom_via else []) + [route_end]
    try:
        map_original_route = route_through([route_start, route_end], ["northwest"])
        map_alternative_route = route_through(points, effective_restrictions)
    except Exception as exc:
        bypass_points = []
        if {"suez", "babalmandab"}.intersection(restrictions):
            bypass_points.append((18.0, -35.0))
        if "panama" in restrictions:
            bypass_points.append((-67.0, -56.0))
        if not custom_via and bypass_points:
            points = [route_start] + bypass_points + [route_end]
            custom_via = bypass_points[0]
            try:
                map_alternative_route = route_through(points, effective_restrictions)
                st.sidebar.info("A safe bypass waypoint was added because the direct restricted route crossed the Arctic or had no graph path.")
            except Exception as bypass_exc:
                st.sidebar.error(f"Unable to calculate this route or its safe bypass: {bypass_exc}")
                st.stop()
        else:
            st.sidebar.error(f"Unable to calculate this route: {exc}")
            st.stop()
    calculated_nm = map_alternative_route["distance_nm"]
    st.sidebar.caption(f"Calculated route: {calculated_nm:,.1f} NM")
    route_signature = json.dumps([route_start, route_end, custom_via, sorted(restrictions)], separators=(",", ":"))
    route_specific_distance_key = "custom_distance_" + str(abs(hash(route_signature)))
    planned_nm = st.sidebar.number_input("Planned distance override (NM)", min_value=0.0,
                                         value=float(calculated_nm), step=10.0,
                                         key=route_specific_distance_key)
    speed = st.sidebar.number_input("Vessel speed (kn)", 1.0, 40.0, 13.5, .1, key="custom_speed")
    reference_speed = st.sidebar.number_input("Reference speed (kn)", 1.0, 40.0, 13.5, .1, key="custom_reference_speed")
    daily_burn = st.sidebar.number_input("Reference daily fuel burn (MT/day)", 0.0, 500.0, 24.3, .1, key="custom_daily_burn")
    fuel_grade = st.sidebar.selectbox("Fuel grade", ["VLSFO", "MGO", "HFO"], key="custom_fuel_grade")
    bunker_price = st.sidebar.number_input("Bunker price ($/MT)", 0.0, 5000.0, 600.0, 10.0, key="custom_bunker_price")
    bunker_rob = st.sidebar.number_input("Bunker ROB (MT)", 0.0, 10000.0, 1000.0, 10.0, key="custom_bunker_rob")
    safety_reserve = st.sidebar.number_input("Safety reserve (MT)", 0.0, 2000.0, 100.0, 10.0, key="custom_safety_reserve")
    eua_price = st.sidebar.number_input("EUA price (EUR/t CO2)", 0.0, 500.0, 86.0, 1.0, key="custom_eua_price")
    ets_scope = st.sidebar.selectbox("EU ETS geographic scope", [0, 50, 100], index=2, key="custom_ets_scope")
    eta_amount = st.sidebar.number_input("ETA window", 0.0, 2000.0, 0.0, 1.0, key="custom_eta_window")
    eta_units = st.sidebar.selectbox("ETA window units", ["hours", "days"], key="custom_eta_units")
    charter_clause = st.sidebar.text_area("Charter-party weather clause", placeholder="Paste relevant clause text")
    plan = {"distance_nm": planned_nm, "speed_kn": speed, "reference_speed_kn": reference_speed,
            "daily_burn_mt": daily_burn, "fuel_type": fuel_grade, "fuel_price_usd_mt": bunker_price,
            "bunker_rob_mt": bunker_rob, "safety_reserve_mt": safety_reserve, "ets_scope_pct": ets_scope,
            "eua_price_eur_t": eua_price,
            "eta_window_hours": eta_amount * (24 if eta_units == "days" else 1),
            "charter_party_weather_clause": charter_clause}
    selected = {"id": "custom", "name": f"{departure['name']} to {destination['name']}",
                "track": [list(route_start), list(route_end)], "weather": {}}
    if st.sidebar.button("Save to sample_cases.json", type="primary"):
        saved = {"id": f"custom_{len(cases) + 1}", "name": selected["name"],
                 "description": "Saved custom voyage route", "plan": plan,
                 "route_request": {"start": list(route_start), "end": list(route_end),
                                   "restrictions": restrictions,
                                   **({"via_waypoint": list(custom_via)} if custom_via else {})},
                 "track": [list(route_start), list(route_end)],
                 "alternative_track": [list(point) for point in points]}
        cases_data["cases"].append(saved)
        cases_path.write_text(json.dumps(cases_data, ensure_ascii=False, indent=2), encoding="utf-8")
        st.sidebar.success("Saved. Switch to Sample voyage to select this route.")

st.sidebar.subheader("Voyage controls")
if mode == "Sample voyage":
    plan["speed_kn"] = st.sidebar.number_input("Service speed (kn)", 5.0, 25.0, float(plan["speed_kn"]), .1)
    plan["reference_speed_kn"] = st.sidebar.number_input("Reference speed (kn)", 1.0, 40.0, float(plan.get("reference_speed_kn", 13.5)), .1)
    plan["daily_burn_mt"] = st.sidebar.number_input("Reference daily fuel burn (MT/day)", 0.0, 500.0, float(plan["daily_burn_mt"]), .1)
    plan["fuel_type"] = st.sidebar.selectbox("Fuel grade", ["VLSFO", "MGO", "HFO"], index=["VLSFO", "MGO", "HFO"].index(plan.get("fuel_type", "VLSFO")))
    plan["fuel_price_usd_mt"] = st.sidebar.number_input("Bunker price ($/MT)", 0.0, 5000.0, float(plan.get("fuel_price_usd_mt", 600)), 10.0)
    plan["bunker_rob_mt"] = st.sidebar.number_input("Bunker ROB (MT)", 0.0, 3000.0, float(plan["bunker_rob_mt"]), 5.0)
    plan["safety_reserve_mt"] = st.sidebar.number_input("Safety reserve (MT)", 0.0, 500.0, float(plan["safety_reserve_mt"]), 5.0)
    plan["eua_price_eur_t"] = st.sidebar.number_input("EUA price (EUR/t CO2)", 0.0, 500.0, float(plan.get("eua_price_eur_t", 86)))
    plan["ets_scope_pct"] = st.sidebar.selectbox("EU ETS geographic scope", [0, 50, 100], index=[0, 50, 100].index(int(plan.get("ets_scope_pct", 100))))

with st.sidebar.expander("Economics & Routing", expanded=False):
    daily_hire_usd = st.number_input("Daily Vessel Hire / Opex ($/day)", min_value=0.0, value=15000.0, step=500.0)
    eur_usd = st.number_input("EUR/USD exchange rate", min_value=0.01, value=1.0672, step=0.0001, format="%.4f")
    st.caption("Enter agent/vessel-specific toll quote; varies by tonnage & current circulars")
    suez_toll_usd = st.number_input("Suez Canal toll estimate ($)", min_value=0.0, value=0.0, step=1000.0)
    panama_toll_usd = st.number_input("Panama Canal toll estimate ($)", min_value=0.0, value=0.0, step=1000.0)
    risk_surcharge_usd = st.number_input("War Risk / Security Insurance Surcharge ($)", min_value=0.0, value=0.0, step=1000.0)
    min_speed_kn = st.number_input("Minimum feasible speed (kn)", min_value=1.0, max_value=40.0, value=9.5, step=.25)
    max_speed_kn = st.number_input("Maximum feasible speed (kn)", min_value=1.0, max_value=40.0, value=15.5, step=.25)
    optimization_goal = st.selectbox("Optimization goal", ["Lowest Total Cost ($)", "Shortest Distance (NM)", "Lowest CO2 / Fuel"])
if max_speed_kn < min_speed_kn:
    st.sidebar.error("Maximum feasible speed must be at least the minimum; using the minimum for both bounds.")
    max_speed_kn = min_speed_kn

manual = st.sidebar.toggle("Manual weather scenario", value=True)
if manual:
    weather = dict(selected.get("weather", {}))
    weather["wind_speed_kn"] = st.sidebar.number_input("Wind (kn)", 0.0, 150.0, float(weather.get("wind_speed_kn", 0)))
    weather["wave_height_m"] = st.sidebar.number_input("Significant wave height (m)", 0.0, 25.0, float(weather.get("wave_height_m", 0)))
    weather["source"] = "manual"
else:
    mid_lon, mid_lat = route_start
    weather = live_conditions(mid_lat, mid_lon)

comparison = build_comparison(plan, weather=weather, restricted_distance_nm=restricted_distance)
baseline = comparison["original"]["metrics"]
alternatives = comparison["alternatives"]
active_restrictions = restrictions if mode == "Custom route" else []
weather_candidate = map_alternative_route if float(plan.get("weather_extra_nm", 0)) > 0 else None
try:
    optimizer = optimize_routes(route_start, route_end, plan,
                                min_speed_kn=min_speed_kn, max_speed_kn=max_speed_kn,
                                daily_hire_usd=daily_hire_usd, eur_usd=eur_usd,
                                suez_toll_usd=suez_toll_usd, panama_toll_usd=panama_toll_usd,
                                risk_surcharge_usd=risk_surcharge_usd,
                                optimization_goal=optimization_goal,
                                route_restrictions=active_restrictions,
                                weather_route=weather_candidate,
                                planned_route=map_alternative_route if mode == "Custom route" else None)
except Exception as exc:
    st.error(f"Route optimization could not complete: {exc}")
    st.stop()
review_input = {"original": comparison["original"], "alternatives": alternatives,
                "economic_ranking": optimizer["economic_ranking"],
                "shortest_route_id": optimizer["shortest_route_id"],
                "most_economic_route_id": optimizer["most_economic_route_id"],
                "break_even_canal_toll_usd": optimizer["break_even_canal_toll_usd"],
                "charter_party_weather_clause": charter_clause}
review = review_voyage(review_input)

columns = st.columns(4)
kpis = [("Baseline ETA", f"{baseline['eta_days']:.1f} days"),
        ("Original fuel", f"{baseline['fuel_burn_mt']:.1f} MT"),
        ("Reserve margin", f"{baseline['reserve_margin_mt']:.1f} MT"),
        ("EU ETS estimate", f"EUR {baseline['ets_cost_eur']:,.0f}")]
for column, (label, value) in zip(columns, kpis):
    column.metric(label, value, delta="CRITICAL" if label == "Reserve margin" and baseline["reserve_alert"] else None,
                  delta_color="inverse")
if baseline["reserve_alert"]:
    st.error("CRITICAL: projected bunker ROB falls below the safety reserve.")

candidate_by_id = {candidate["route_id"]: candidate for candidate in optimizer["candidates"]}
shortest_pick = candidate_by_id[optimizer["shortest_route_id"]]
economic_pick = candidate_by_id[optimizer["most_economic_route_id"]]
recommended_pick = candidate_by_id[optimizer["recommended_route_id"]]
original_pick = candidate_by_id["original_planned"]
st.subheader("Route Recommendation")
banner_cols = st.columns(2)
banner_cols[0].success(f"**Shortest route:** {shortest_pick['name']} · {shortest_pick['distance_nm']:,.1f} NM · ${shortest_pick['total_voyage_cost_usd']:,.0f} total")
saved_original = original_pick["total_voyage_cost_usd"] - economic_pick["total_voyage_cost_usd"]
saved_shortest = shortest_pick["total_voyage_cost_usd"] - economic_pick["total_voyage_cost_usd"]
banner_cols[1].info(f"**Recommended economic route:** {economic_pick['name']} · {economic_pick['distance_nm']:,.1f} NM · ${economic_pick['total_voyage_cost_usd']:,.0f} total · ${saved_original:,.0f} saved vs Original / Planned · ${saved_shortest:,.0f} vs Shortest")
if optimizer["break_even_canal_toll_usd"] is not None:
    st.warning(f"Canal / bypass break-even: the canal toll threshold is ${optimizer['break_even_canal_toll_usd']:,.2f} (bypass non-toll cost minus canal non-toll cost). Above this toll, the bypass costs less, all entered estimates held constant.")
if optimizer["eta_breach_fallback"]:
    st.warning("No generated candidate meets the ETA window. The lowest total-cost route is shown with ETA_BREACH.")
if recommended_pick["route_id"] != economic_pick["route_id"]:
    st.caption(f"Selected goal ({optimization_goal}) favors **{recommended_pick['name']}**; shortest and lowest-cost winners remain listed separately.")
if optimizer["exclusions"]:
    with st.expander("Routes excluded by routing guardrails"):
        for exclusion in optimizer["exclusions"]:
            st.write(exclusion)

left, right = st.columns([1.25, 1])
with left:
    st.subheader("Route and weather")
    geometry = original_pick["geometry"]["coordinates"]
    center = [sum(point[1] for point in geometry) / len(geometry), sum(point[0] for point in geometry) / len(geometry)]
    fmap = folium.Map(location=center, zoom_start=3, tiles="OpenStreetMap")
    for candidate in optimizer["candidates"]:
        route_id = candidate["route_id"]
        if route_id == "original_planned":
            color, dash, weight = "#e4572e", "9,7", 5
        elif route_id == optimizer["most_economic_route_id"]:
            color, dash, weight = "#079b82", None, 6
        elif route_id == optimizer["recommended_route_id"]:
            color, dash, weight = "#7950a1", "8,5", 5
        elif route_id in {"cape_bypass", "cape_horn_bypass", "malacca_bypass"}:
            color, dash, weight = "#888888", "2,7", 4
        elif route_id == "weather_diversion":
            color, dash, weight = "#466fa8", "4,5", 4
        elif route_id in {"shortest_planned", "shortest_optimal"}:
            continue
        else:
            color, dash, weight = "#888888", "2,7", 4
        points = candidate["geometry"]["coordinates"]
        popup = (f"{candidate['name']}<br>{candidate['distance_nm']:,.1f} NM · ${candidate['total_voyage_cost_usd']:,.0f}<br>"
                 f"{candidate['sea_days']:.2f} sea days · {candidate['eta_status']}")
        folium.PolyLine([(p[1], p[0]) for p in points], color=color, weight=weight,
                        dash_array=dash, tooltip=candidate["name"], popup=folium.Popup(popup, max_width=350)).add_to(fmap)
    if optimizer["most_economic_route_id"] == "original_planned":
        folium.PolyLine([(p[1], p[0]) for p in geometry], color="#079b82", weight=2,
                        tooltip="Economic winner follows Original / Planned route").add_to(fmap)
    if geometry:
        point = geometry[len(geometry) // 2]
        wave = weather.get("wave_height_m")
        folium.CircleMarker([point[1], point[0]], radius=9, color="#d97706", fill=True,
                            tooltip=f"Weather: {wave if wave is not None else 'unavailable'} m waves").add_to(fmap)
    folium.Marker([route_start[1], route_start[0]], tooltip="Departure",
                  icon=folium.Icon(color="green", icon="play")).add_to(fmap)
    folium.Marker([route_end[1], route_end[0]], tooltip="Arrival",
                  icon=folium.Icon(color="red", icon="flag")).add_to(fmap)
    st_folium(fmap, height=520, use_container_width=True)
    st.caption(f"Weather source: {weather.get('source', 'unknown')} · wind {weather.get('wind_speed_kn', '—')} kn · waves {weather.get('wave_height_m', '—')} m")
    if weather.get("errors"):
        st.warning("Live weather lookup had a problem: " + "; ".join(weather["errors"]))

with right:
    st.subheader("Speed versus fuel")
    speeds = [round(6 + i * .25, 2) for i in range(57)]
    ref_speed = float(plan.get("reference_speed_kn", 13.5))
    curve = pd.DataFrame({"Speed (kn)": speeds,
                          "Fuel (MT)": [plan["daily_burn_mt"] * (s / ref_speed) ** 3 * plan["distance_nm"] / (s * 24) for s in speeds]})
    fig = px.line(curve, x="Speed (kn)", y="Fuel (MT)", template="plotly_white")
    fig.add_vline(x=plan["speed_kn"], line_dash="dash", line_color="#d97706")
    st.plotly_chart(fig, use_container_width=True)
    rows = [{"Option": "Original", "Fuel MT": baseline["fuel_burn_mt"], "ETA days": baseline["eta_days"],
             "ETS EUR": baseline["ets_cost_eur"], "Bunker USD": baseline["bunker_cost_usd"]}]
    rows.extend({"Option": item["name"], "Fuel MT": item["metrics"]["fuel_burn_mt"],
                 "ETA days": item["metrics"]["eta_days"], "ETS EUR": item["metrics"]["ets_cost_eur"],
                 "Bunker USD": item["metrics"]["bunker_cost_usd"]} for item in alternatives)
    st.dataframe(pd.DataFrame(rows).set_index("Option").style.format("{:.1f}"), use_container_width=True)

st.subheader("Ranked route economics")
ranking_frame = pd.DataFrame(optimizer["economic_ranking"])
ranking_frame["Shortest"] = ranking_frame["route_id"].eq(optimizer["shortest_route_id"])
ranking_frame["Most Economic"] = ranking_frame["route_id"].eq(optimizer["most_economic_route_id"])
ranking_frame["Recommended"] = ranking_frame["route_id"].eq(optimizer["recommended_route_id"])
display_cols = ["rank", "name", "distance_nm", "sea_days", "speed_kn", "eta_status", "fuel_mt",
                "eu_ets_usd", "hire_cost_usd", "canal_toll_usd", "risk_surcharge_usd",
                "bunker_cost_usd", "total_voyage_cost_usd", "cost_per_nm", "Shortest", "Most Economic", "Recommended"]
display_names = {"rank": "Rank", "name": "Route", "distance_nm": "Distance NM", "sea_days": "Sea Days",
                 "speed_kn": "Speed kn", "eta_status": "ETA Status", "fuel_mt": "Fuel MT",
                 "eu_ets_usd": "EU ETS $", "hire_cost_usd": "Hire $", "canal_toll_usd": "Tolls $",
                 "risk_surcharge_usd": "Risk $", "bunker_cost_usd": "Bunkers $",
                 "total_voyage_cost_usd": "Total Cost $", "cost_per_nm": "Cost / NM $"}
rank_view = ranking_frame[display_cols].rename(columns=display_names)
def mark_route_winners(row: pd.Series) -> list[str]:
    if row.get("Recommended", False):
        return ["background-color: #d8f2e8; color: #17212b; font-weight: 600"] * len(row)
    if row.get("Most Economic", False):
        return ["background-color: #e7eefb; color: #17212b"] * len(row)
    if row.get("Shortest", False):
        return ["background-color: #fff1dc; color: #17212b"] * len(row)
    return [""] * len(row)

st.dataframe(rank_view.style.apply(mark_route_winners, axis=1)
                         .set_properties(subset=["Total Cost $", "Cost / NM $", "Fuel MT", "EU ETS $",
                                                 "Hire $", "Tolls $", "Distance NM", "Sea Days"],
                                         **{"background-color": "#f2f7f5", "color": "#17212b"})
                         .format({"Distance NM": "{:,.1f}", "Sea Days": "{:,.2f}",
                                     "Speed kn": "{:.2f}", "Fuel MT": "{:,.2f}",
                                     "EU ETS $": "${:,.0f}", "Hire $": "${:,.0f}",
                                     "Tolls $": "${:,.0f}", "Risk $": "${:,.0f}",
                                     "Bunkers $": "${:,.0f}", "Total Cost $": "${:,.0f}",
                                     "Cost / NM $": "${:,.2f}"}), use_container_width=True, hide_index=True)

st.subheader("Total voyage cost by component")
cost_parts = pd.DataFrame([{"Route": item["name"], "Bunkers": item["bunker_cost_usd"],
                            "EU ETS": item["eu_ets_usd"], "Hire / Opex": item["hire_cost_usd"],
                            "Canal Tolls": item["canal_toll_usd"], "Risk Surcharge": item["risk_surcharge_usd"]}
                           for item in optimizer["candidates"]])
cost_long = cost_parts.melt(id_vars="Route", var_name="Cost component", value_name="USD")
cost_fig = px.bar(cost_long, x="Route", y="USD", color="Cost component", barmode="group", template="plotly_white")
st.plotly_chart(cost_fig, use_container_width=True)

st.subheader("Structured review")
labels = ["Original voyage plan", "Identified problems", "Alternative recommendations",
          "Expected fuel difference", "ETA difference", "Operational limitations",
          "Items requiring human verification"]
for label, key in zip(labels, review):
    value = review[key]
    with st.container(border=True):
        st.markdown(f"**{label}**")
        if isinstance(value, list):
            if value:
                for item in value:
                    st.markdown(f"- {item}")
            else:
                st.success("No material issue identified by the supplied engine results.")
        else:
            st.write(value)

memo = (f"# Voyage Plan Review Memo\n\n**Scenario:** {selected['name']}\n"
        f"**Weather source:** {weather.get('source', 'unknown')}\n\n## Executive figures\n"
        f"- Original: {baseline['distance_nm']:.1f} NM, {baseline['eta_days']:.2f} days, {baseline['fuel_burn_mt']:.2f} MT fuel.\n"
        f"- Reserve margin: {baseline['reserve_margin_mt']:.2f} MT.\n"
        f"- EU ETS estimate: EUR {baseline['ets_cost_eur']:.2f}.\n\n## Review\n")
memo += "\n".join(f"### {label}\n" + ("\n".join(f"- {v}" for v in review[key])
                         if isinstance(review[key], list) else str(review[key]))
                  for label, key in zip(labels, review))
memo += "\n\n## Limitations\nEngine results are planning estimates. Verify charts, notices, conditions, and voyage requirements before execution.\n"
st.download_button("Download review memo (Markdown)", memo, file_name="voyage_plan_review.md", mime="text/markdown")
st.divider()
st.caption("Operational limitations: Route geometry does not replace official charts, ECDIS appraisal, or the Master's judgment. Verify UKC, squat, tides, NAVAREA warnings, ECA changeover, charter-party requirements, and piracy/HRA guidance before execution.")

