"""Product text normalization and attribute extraction.

Suppliers describe the same item differently ("0.5 L" vs "500ml", "Blk" vs "Black",
"WH-1000XM4" vs "WH1000XM4"). These helpers put both sides into one canonical form.
"""
import re

# unit -> (canonical unit, multiplier)
UNITS = {
    "ml": ("ml", 1), "millilitre": ("ml", 1), "milliliter": ("ml", 1),
    "l": ("ml", 1000), "ltr": ("ml", 1000), "litre": ("ml", 1000), "liter": ("ml", 1000), "lt": ("ml", 1000),
    "g": ("g", 1), "gm": ("g", 1), "gms": ("g", 1), "gram": ("g", 1), "grams": ("g", 1),
    "kg": ("g", 1000), "kgs": ("g", 1000), "kilogram": ("g", 1000), "mg": ("mg", 1),
    "oz": ("oz", 1), "lb": ("lb", 1), "lbs": ("lb", 1),
    "mm": ("mm", 1), "cm": ("mm", 10), "m": ("mm", 1000), "inch": ("in", 1), "in": ("in", 1),
    "gb": ("gb", 1), "tb": ("gb", 1024), "mb": ("mb", 1),
    "mah": ("mah", 1), "w": ("w", 1), "watt": ("w", 1), "watts": ("w", 1), "v": ("v", 1), "hz": ("hz", 1),
    "pcs": ("pcs", 1), "pc": ("pcs", 1), "pieces": ("pcs", 1), "pack": ("pcs", 1), "pk": ("pcs", 1),
    "count": ("pcs", 1), "ct": ("pcs", 1),
}
QUANTITY = re.compile(
    r"(?<![a-z0-9])(\d+(?:[.,]\d+)?)\s*(" + "|".join(sorted(UNITS, key=len, reverse=True)) + r")(?![a-z])",
    re.IGNORECASE,
)
ABBREVIATIONS = {
    "blk": "black", "wht": "white", "slv": "silver", "gry": "grey", "gray": "grey", "rd": "red", "blu": "blue",
    "wrls": "wireless", "wl": "wireless", "bt": "bluetooth", "hdphn": "headphones", "headphone": "headphones",
    "chrgr": "charger", "usbc": "usb-c", "type-c": "usb-c", "typec": "usb-c",
    "org": "orange", "choc": "chocolate", "straw": "strawberry", "pkt": "packet", "btl": "bottle",
    "&": "and", "w/": "with",
}
TOKEN = re.compile(r"[a-z0-9]+(?:[-/][a-z0-9]+)*")
MODEL_CODE = re.compile(r"\b(?=[a-z0-9-]*[a-z])(?=[a-z0-9-]*\d)[a-z0-9]+(?:-[a-z0-9]+)*\b")
STOPWORDS = frozenset("a an and the of for with in on by new pack x".split())


def _format_number(value: float) -> str:
    return str(int(value)) if value == int(value) else f"{value:g}"


def quantities(text: str) -> dict[str, set[str]]:
    """{"ml": {"500"}, "pcs": {"6"}} - values converted to the canonical unit."""
    found: dict[str, set[str]] = {}
    for number, unit in QUANTITY.findall(text.lower()):
        canonical, factor = UNITS[unit.lower()]
        value = float(number.replace(",", ".")) * factor
        found.setdefault(canonical, set()).add(_format_number(value))
    return found


def normalize(text: str) -> str:
    """Lowercase, canonical units ("0.5 L" -> "500ml"), expanded abbreviations, single spaces."""
    text = text.lower().replace("&", " and ")

    def unit(match: re.Match) -> str:
        canonical, factor = UNITS[match.group(2).lower()]
        return f" {_format_number(float(match.group(1).replace(',', '.')) * factor)}{canonical} "

    text = QUANTITY.sub(unit, text)
    tokens = [ABBREVIATIONS.get(t, t) for t in re.findall(r"[a-z0-9]+(?:[-/.][a-z0-9]+)*|&", text)]
    return " ".join(tokens)


def tokens(text: str) -> list[str]:
    return [t for t in TOKEN.findall(normalize(text)) if t not in STOPWORDS]


def model_codes(text: str) -> set[str]:
    """Alphanumeric codes like WH-1000XM4, compared without hyphens. Quantities are excluded."""
    quantity_tokens = {f"{v}{u}" for u, vs in quantities(text).items() for v in vs}
    codes = set()
    for code in MODEL_CODE.findall(normalize(text)):
        flat = code.replace("-", "")
        if len(flat) >= 4 and code not in quantity_tokens and flat not in quantity_tokens:
            codes.add(flat)
    return codes


def numbers(text: str) -> set[str]:
    return set(re.findall(r"\d+(?:\.\d+)?", normalize(text)))


def char_ngrams(text: str, n: int = 3) -> set[str]:
    flat = f" {normalize(text)} "
    return {flat[i:i + n] for i in range(len(flat) - n + 1)}
