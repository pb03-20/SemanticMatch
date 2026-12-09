"""Generate a synthetic two-supplier product dataset with labelled pairs.

    python scripts/make_synthetic_data.py --products 800 --out data/synthetic

Writes:
  catalog_a.jsonl         supplier A products
  offers_b.jsonl          supplier B listings of the same items, worded differently
                          (each has "match_id" = the supplier A product id)
  pairs_{train,val,test}.jsonl   {"left", "right", "label"}: positives and hard negatives
                          (same brand and type, different size / model / flavour)

Splits are by product, so no item appears in more than one split. Brands are fictional.
"""
import argparse
import json
import random
from pathlib import Path

BRANDS = ["Acmeline", "Zentro", "Kivora", "Lumora", "Brightway", "Nordek", "Veltra", "Orbix", "Calyra", "Tessio"]

TYPES = {
    "beverages": {
        "kinds": ["Orange Juice", "Apple Juice", "Cola", "Lemon Iced Tea", "Energy Drink", "Mango Nectar"],
        "sizes": [(250, "ml"), (330, "ml"), (500, "ml"), (1000, "ml"), (1500, "ml"), (2000, "ml")],
    },
    "snacks": {
        "kinds": ["Salted Potato Chips", "Cheese Crackers", "Chocolate Cookies", "Masala Peanuts", "Oat Granola Bar"],
        "sizes": [(40, "g"), (90, "g"), (150, "g"), (200, "g"), (500, "g"), (1000, "g")],
    },
    "household": {
        "kinds": ["Laundry Detergent Powder", "Dishwash Liquid", "Floor Cleaner", "Glass Cleaner Spray"],
        "sizes": [(500, "ml"), (1000, "ml"), (2000, "ml"), (1000, "g"), (2000, "g"), (4000, "g")],
    },
    "electronics": {
        "kinds": ["Wireless Headphones", "USB-C Charger", "Bluetooth Speaker", "microSD Card", "Power Bank"],
        "specs": {"Wireless Headphones": ["Black", "White", "Blue"], "USB-C Charger": ["20W", "30W", "65W"],
                  "Bluetooth Speaker": ["10W", "20W"], "microSD Card": ["64GB", "128GB", "256GB"],
                  "Power Bank": ["10000mAh", "20000mAh"]},
    },
}
COLOR_ABBR = {"Black": "Blk", "White": "Wht", "Blue": "Blu"}
WORD_SWAPS = {"Wireless": "Wrls", "Headphones": "Headset", "Bluetooth": "BT", "Charger": "Chrgr",
              "Chocolate": "Choc", "Potato Chips": "Crisps", "Juice": "Juice Drink", "Detergent Powder": "Detergent",
              "Liquid": "Gel", "Speaker": "Portable Speaker", "Power Bank": "Portable Battery"}


def fmt_size_variant(value: int, unit: str, rng: random.Random) -> str:
    """Same quantity, different wording: 1000ml -> '1 L', '1000 ML', '1ltr'."""
    if unit == "ml" and value >= 1000 and rng.random() < 0.7:
        return rng.choice([f"{value / 1000:g} L", f"{value / 1000:g}ltr", f"{value / 1000:g} Litre"])
    if unit == "g" and value >= 1000 and rng.random() < 0.7:
        return rng.choice([f"{value / 1000:g} kg", f"{value / 1000:g}KG"])
    return rng.choice([f"{value}{unit}", f"{value} {unit.upper()}", f"{value} {unit}"])


def model_code(rng: random.Random) -> str:
    letters = "".join(rng.choice("ABCDEFGHJKLMNPRSTUVWXZ") for _ in range(2))
    return f"{letters}-{rng.randint(100, 9999)}{rng.choice(['', 'X', 'S', 'M2'])}"


def make_products(n: int, rng: random.Random) -> list[dict]:
    seen, products = set(), []
    group_price: dict[tuple, float] = {}  # siblings (same brand + type) cost about the same, so price is no giveaway
    while len(products) < n:
        category = rng.choice(list(TYPES))
        spec = TYPES[category]
        brand = rng.choice(BRANDS)
        kind = rng.choice(spec["kinds"])
        if category == "electronics":
            variant = rng.choice(spec["specs"][kind])
            code = model_code(rng)
            key = (brand, kind, variant, code)
            title = f"{brand} {kind} {variant} {code}"
            attrs = {"model": code, "variant": variant}
        else:
            value, unit = rng.choice(spec["sizes"])
            key = (brand, kind, value, unit)
            title = f"{brand} {kind} {value}{unit}"
            attrs = {"size": f"{value}{unit}"}
        if key in seen:
            continue
        seen.add(key)
        base = group_price.setdefault((brand, kind), rng.uniform(2, 120))
        products.append({
            "id": f"A{len(products):05d}", "supplier": "supplier-a", "brand": brand, "category": category,
            "title": title, "description": f"{kind} by {brand}.", "price": round(base * rng.uniform(0.85, 1.2), 2),
            "attributes": attrs, "_kind": kind, "_key": list(key),
        })
    return products


def reword(p: dict, rng: random.Random) -> dict:
    """Supplier B's listing of the same product."""
    brand, kind = p["brand"], p["_kind"]
    words = kind
    for src, dst in WORD_SWAPS.items():
        if src in words and rng.random() < 0.5:
            words = words.replace(src, dst)
    if p["category"] == "electronics":
        variant, code = p["attributes"]["variant"], p["attributes"]["model"]
        variant = COLOR_ABBR.get(variant, variant) if rng.random() < 0.5 else variant
        code = code.replace("-", "") if rng.random() < 0.5 else code
        parts = [brand.upper() if rng.random() < 0.3 else brand, words, variant, f"Model {code}"]
    else:
        value, unit = p["_key"][2], p["_key"][3]
        parts = [brand, words, fmt_size_variant(value, unit, rng)]
        if rng.random() < 0.3:
            parts.append(rng.choice(["Pack of 1", "Single Pack", "Value Pack"]))
    if rng.random() < 0.3:
        parts = parts[1:] + parts[:1]  # brand moved to the end
    if rng.random() < 0.2:
        parts.insert(0, "NEW")
    title = " ".join(parts)
    return {
        "id": "B" + p["id"][1:], "supplier": "supplier-b", "brand": brand if rng.random() < 0.7 else None,
        "category": p["category"], "title": title,
        "description": rng.choice([f"Genuine {brand} product.", f"{words} - {brand}", ""]),
        "price": round(p["price"] * rng.uniform(0.8, 1.25), 2), "attributes": {}, "match_id": p["id"],
    }


def public(p: dict) -> dict:
    return {k: v for k, v in p.items() if not k.startswith("_")}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--products", type=int, default=800)
    parser.add_argument("--out", type=Path, default=Path("data/synthetic"))
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    rng = random.Random(args.seed)

    catalog = make_products(args.products, rng)
    offers = [reword(p, rng) for p in catalog]
    by_group: dict[tuple, list[dict]] = {}
    for p in catalog:
        by_group.setdefault((p["brand"], p["_kind"]), []).append(p)

    order = list(range(len(catalog)))
    rng.shuffle(order)
    n_train, n_val = int(0.7 * len(order)), int(0.15 * len(order))
    split_of = {}
    for rank, i in enumerate(order):
        split_of[catalog[i]["id"]] = "train" if rank < n_train else "val" if rank < n_train + n_val else "test"

    pairs = {"train": [], "val": [], "test": []}
    for p, offer in zip(catalog, offers):
        split = split_of[p["id"]]
        pairs[split].append({"left": public(offer), "right": public(p), "label": 1})
        # Hard negatives: same brand and product type, different size/model/flavour - in the same split.
        siblings = [q for q in by_group[(p["brand"], p["_kind"])] if q is not p and split_of[q["id"]] == split]
        for q in rng.sample(siblings, min(2, len(siblings))):
            pairs[split].append({"left": public(offer), "right": public(q), "label": 0})
        # One easy negative from elsewhere in the split.
        others = [q for q in catalog if split_of[q["id"]] == split and q["brand"] != p["brand"]]
        pairs[split].append({"left": public(offer), "right": public(rng.choice(others)), "label": 0})

    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in [("catalog_a", [public(p) for p in catalog]), ("offers_b", offers)]:
        with (args.out / f"{name}.jsonl").open("w") as fh:
            fh.writelines(json.dumps(r) + "\n" for r in rows)
    for split, rows in pairs.items():
        rng.shuffle(rows)
        with (args.out / f"pairs_{split}.jsonl").open("w") as fh:
            fh.writelines(json.dumps(r) + "\n" for r in rows)
        print(f"{split}: {len(rows)} pairs ({sum(r['label'] for r in rows)} positive)")
    print(f"Wrote {len(catalog)} catalog products and {len(offers)} offers to {args.out}")


if __name__ == "__main__":
    main()
