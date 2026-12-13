"""Versioned standards for the 2024 historical replay.

GB 3095-2012 and HJ 633-2012 were superseded on 2026-03-01.
Current operational use requires a separately versioned standards profile.
"""
HISTORICAL_AIR_QUALITY_STANDARD = "GB 3095-2012"
HISTORICAL_AQI_STANDARD = "HJ 633-2012"
HISTORICAL_PM25_DAILY_LIMIT = 75
HISTORICAL_PM25_IAQI_CONCENTRATIONS = (0, 35, 75, 115, 150, 250, 350, 500)
HISTORICAL_PM25_IAQI_VALUES = (0, 50, 100, 150, 200, 300, 400, 500)
