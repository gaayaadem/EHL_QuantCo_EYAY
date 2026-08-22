"""Fixed category enum for line items. USER-OWNED - review and extend.

Every extracted line item is mapped to exactly one of these. Unknown items get
Category.UNKNOWN, which carries a deliberately wide prior so the decision logic
charges conservatively rather than guessing.

The German/English example descriptions below are the strings actually seen on
invoices; they are also fed to the extraction model as few-shot disambiguation.
"""
from __future__ import annotations

from enum import StrEnum


class Category(StrEnum):
    # --- water damage: strip-out and drying -------------------------------
    FLOORING_REMOVAL = "flooring_removal"       # Estrich/Bodenbelag entfernen, screed removal | m2
    DRYING_DEVICE_DAY = "drying_device_day"     # Trocknungsgeraet/Bautrockner, dehumidifier    | day
    DRYING_SETUP = "drying_setup"               # Aufbau/Abbau Trocknung, setup+teardown        | job
    MOISTURE_MEASUREMENT = "moisture_measurement"  # Feuchtigkeitsmessung, leak detection       | job
    DEBRIS_DISPOSAL = "debris_disposal"         # Entsorgung/Bauschutt, waste disposal          | m3

    # --- water damage: rebuild --------------------------------------------
    LAMINATE_INSTALL = "laminate_install"       # Laminat verlegen, laminate laying             | m2
    PARQUET_INSTALL = "parquet_install"         # Parkett verlegen, parquet                     | m2
    VINYL_CARPET_INSTALL = "vinyl_carpet_install"  # Vinyl/Teppichboden verlegen                | m2
    SCREED_INSTALL = "screed_install"           # Estrich einbringen, new screed                | m2
    SKIRTING_BOARD = "skirting_board"           # Sockelleisten/Fussleisten, skirting           | lfm
    TILING = "tiling"                           # Fliesenarbeiten, tiling                       | m2
    DRYWALL = "drywall"                         # Trockenbau/Rigips, plasterboard               | m2
    PLASTERING = "plastering"                   # Putzarbeiten, plastering                      | m2
    PAINTING = "painting"                       # Malerarbeiten/Streichen, painting             | m2
    WALLPAPERING = "wallpapering"               # Tapezierarbeiten, wallpapering                | m2

    # --- trades by the hour -----------------------------------------------
    PLUMBER_HOUR = "plumber_hour"               # Klempner/Sanitaer Stunde                      | h
    ELECTRICIAN_HOUR = "electrician_hour"       # Elektriker Stunde                             | h
    CARPENTER_HOUR = "carpenter_hour"           # Schreiner/Tischler Stunde                     | h
    ROOFER_HOUR = "roofer_hour"                 # Dachdecker Stunde                             | h
    HELPER_HOUR = "helper_hour"                 # Helfer/Hilfskraft Stunde                      | h
    EMERGENCY_CALLOUT = "emergency_callout"     # Notdiensteinsatz/Anfahrt, callout             | job

    # --- storm / roof -------------------------------------------------------
    ROOF_TILE_REPAIR = "roof_tile_repair"       # Dachziegel ersetzen, roof tiles               | m2
    ROOF_MEMBRANE = "roof_membrane"             # Dachabdichtung/Unterspannbahn                 | m2
    GUTTER_REPAIR = "gutter_repair"             # Dachrinne, guttering                          | lfm
    SCAFFOLDING = "scaffolding"                 # Geruest, scaffolding                          | m2
    FACADE_REPAIR = "facade_repair"             # Fassade, facade                               | m2

    # --- openings / security -------------------------------------------------
    LOCK_REPLACEMENT = "lock_replacement"       # Schlosswechsel/Zylinder, lock change          | piece
    DOOR_REPLACEMENT = "door_replacement"       # Tuer ersetzen, door                           | piece
    WINDOW_REPAIR = "window_repair"             # Fenster reparieren, window                    | piece
    GLAZING = "glazing"                         # Verglasung/Glasscheibe, glazing               | m2

    # --- vehicle -------------------------------------------------------------
    WINDSHIELD = "windshield"                   # Windschutzscheibe, windshield                 | piece
    BODYWORK_HOUR = "bodywork_hour"             # Karosserie Stunde, bodyshop                   | h
    PAINT_VEHICLE = "paint_vehicle"             # Lackierung, vehicle respray                   | panel

    # --- materials / pass-through -------------------------------------------
    MATERIAL_GENERIC = "material_generic"       # Material/Kleinteile, sundries                 | job
    TRAVEL_KM = "travel_km"                     # Fahrtkosten, mileage                          | km
    EQUIPMENT_RENTAL = "equipment_rental"       # Geraetemiete, plant hire                      | day

    # --- catch-all -----------------------------------------------------------
    UNKNOWN = "unknown"


#: Canonical unit per category, used to sanity-check extraction output.
CANONICAL_UNIT: dict[Category, str] = {
    Category.FLOORING_REMOVAL: "m2",
    Category.DRYING_DEVICE_DAY: "day",
    Category.DRYING_SETUP: "job",
    Category.MOISTURE_MEASUREMENT: "job",
    Category.DEBRIS_DISPOSAL: "m3",
    Category.LAMINATE_INSTALL: "m2",
    Category.PARQUET_INSTALL: "m2",
    Category.VINYL_CARPET_INSTALL: "m2",
    Category.SCREED_INSTALL: "m2",
    Category.SKIRTING_BOARD: "lfm",
    Category.TILING: "m2",
    Category.DRYWALL: "m2",
    Category.PLASTERING: "m2",
    Category.PAINTING: "m2",
    Category.WALLPAPERING: "m2",
    Category.PLUMBER_HOUR: "h",
    Category.ELECTRICIAN_HOUR: "h",
    Category.CARPENTER_HOUR: "h",
    Category.ROOFER_HOUR: "h",
    Category.HELPER_HOUR: "h",
    Category.EMERGENCY_CALLOUT: "job",
    Category.ROOF_TILE_REPAIR: "m2",
    Category.ROOF_MEMBRANE: "m2",
    Category.GUTTER_REPAIR: "lfm",
    Category.SCAFFOLDING: "m2",
    Category.FACADE_REPAIR: "m2",
    Category.LOCK_REPLACEMENT: "piece",
    Category.DOOR_REPLACEMENT: "piece",
    Category.WINDOW_REPAIR: "piece",
    Category.GLAZING: "m2",
    Category.WINDSHIELD: "piece",
    Category.BODYWORK_HOUR: "h",
    Category.PAINT_VEHICLE: "panel",
    Category.MATERIAL_GENERIC: "job",
    Category.TRAVEL_KM: "km",
    Category.EQUIPMENT_RENTAL: "day",
    Category.UNKNOWN: "job",
}

ALL_CATEGORIES: list[str] = [c.value for c in Category]
