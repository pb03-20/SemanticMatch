"""Command line:
    semanticmatch load data/synthetic/catalog_a.jsonl        # add products to the catalog
    semanticmatch match "Zentro Wrls Headset Blk Model AB1234"
    semanticmatch match-file data/synthetic/offers_b.jsonl -o output/matches.jsonl
"""
import argparse
import json
import sys
from pathlib import Path

from .matcher import SemanticMatcher
from .schemas import Product, QueryProduct


def _read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="semanticmatch")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_load = sub.add_parser("load", help="add products (JSONL) to the catalog")
    p_load.add_argument("file", type=Path)
    p_match = sub.add_parser("match", help="match one product title")
    p_match.add_argument("title")
    p_match.add_argument("--top-k", type=int, default=5)
    p_file = sub.add_parser("match-file", help="match every product in a JSONL file")
    p_file.add_argument("file", type=Path)
    p_file.add_argument("-o", "--output", type=Path, default=Path("output/matches.jsonl"))
    args = parser.parse_args(argv)

    matcher = SemanticMatcher()
    if args.cmd == "load":
        products = [Product(**row) for row in _read(args.file)]
        new = matcher.add_products(products)
        print(f"Loaded {len(products)} products ({new} new). Catalog size: {len(matcher.catalog)}")
    elif args.cmd == "match":
        result = matcher.match(QueryProduct(title=args.title).as_product(), args.top_k)
        for c in result.candidates:
            flag = "MATCH" if c.is_match else "     "
            print(f"{flag} p={c.match_probability:.3f} cos={c.retrieval_score:.3f}  {c.product.id}  {c.product.title}")
    elif args.cmd == "match-file":
        args.output.parent.mkdir(parents=True, exist_ok=True)
        matched = 0
        with args.output.open("w") as out:
            for row in _read(args.file):
                result = matcher.match(QueryProduct(**row).as_product(), top_k=3)
                best = result.best_match
                matched += best is not None
                out.write(json.dumps({"id": row.get("id"), "title": row["title"],
                                      "match_id": best.product.id if best else None,
                                      "probability": best.match_probability if best else None}) + "\n")
        print(f"Matched {matched} products; results in {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
