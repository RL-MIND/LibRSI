"""Verify the released aggregate tables, or export PNGs from the original vector figures."""
import argparse
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs"
ART = DOC / "figures"
FIGURES = ("Fig4-final-accuracy", "Fig5-round-gains", "Fig6-update-history")
MODELS = ("Qwen3-4B", "Qwen3.5-35B-A3B")
TASKS = ("BFCL", "ALFWorld", "WebShop")


def read(name):
    with (DOC / "results" / (name + ".csv")).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def require(test, message):
    if not test:
        raise ValueError(message)


def verify():
    tables = [read(name) for name in ("final", "trajectory", "decisions")]
    final, gains, decisions = tables
    methods = [d["method"] for d in decisions]
    require(len(methods) == len(set(methods)) == 8, "method coverage")
    scores = {(r["method"], r["model"], r["benchmark"]): float(r["test_percent"])
              for r in final}
    require(len(scores) == len(final) == 48, "final scores")
    require(all(r["runs"] == "2" for r in final), "seed coverage")
    expected = []
    for method in methods:
        cells = []
        for model in MODELS:
            for bench in TASKS:
                v = scores[method, model, bench]
                require(0 <= v <= 100, "invalid score")
                best = max(scores[m, model, bench] for m in methods)
                cells.append(f"**{v:.2f}**" if v == best else f"{v:.2f}")
        expected.append([method, *cells])

    require([r["side"] for r in gains] == ["Model-side", "Harness-side"], "sides")
    for r in gains:
        require(r["runs"] == "48" and float(r["R0"]) == 0, "trajectory coverage")
        expected.append([r["side"], "0.00", *[f"{float(r[f'R{t}']):+.2f}" for t in range(1, 7)]])
    share = float(gains[0]["R3"]) / float(gains[0]["R6"])
    require(f"{share:.1%}" == "88.1%", "round-three share")
    for r in decisions:
        counts = [int(r[k]) for k in ("multiple", "one", "none")]
        require(sum(counts) == 12, r["method"])
        expected.append([r["method"], *map(str, counts)])
        for status in ("report", "verified"):
            keys = ("accepted", "no_nomination", status + "_rejected", status + "_unresolved")
            require(sum(int(r[k]) for k in keys) == 72, r["method"])
    for side, totals in [("Model-side", [31, 115, 57, 114, 2, 115, 1]),
                         ("Harness-side", [7, 37, 166, 85, 0, 85, 0])]:
        group = [r for r in decisions if r["side"] == side]
        cols = ("multiple", "accepted", "no_nomination", "report_rejected",
                "report_unresolved", "verified_rejected", "verified_unresolved")
        require([sum(int(d[k]) for d in group) for k in cols] == totals, side)

    for p in (DOC / "results.md", DOC / "results.zh-CN.md"):
        text = p.read_text(encoding="utf8")
        for row in expected:
            require("| " + " | ".join(row) + " |" in text, f"{p.name}: {row}")
        require(f"{share:.1%}" in text, p.name)
    for p in (ROOT / "README.md", ROOT / "README.zh-CN.md", DOC / "results.md", DOC / "results.zh-CN.md"):
        text = p.read_text(encoding="utf8")
        offsets = [text.index(name + ".png") for name in FIGURES]
        require(offsets == sorted(offsets), p.name)
        for r in gains:
            for t in ("R3", "R6"):
                require(f"{float(r[t]):+.2f}" in text, f"{p.name}: {t}")
    for name in FIGURES:
        for ext, magic in [(".pdf", b"%PDF-"), (".png", b"\x89PNG")]:
            require((ART / (name + ext)).read_bytes().startswith(magic), name + ext)


def render(folder):
    import pypdfium2 as pdf
    folder.mkdir(exist_ok=True, parents=True)
    for name in FIGURES:
        with pdf.PdfDocument(str(ART / (name + ".pdf"))) as doc:
            page = doc[0]
            image = page.render(scale=2560 / page.get_width())
            image.to_pil().save(folder / (name + ".png"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="check aggregates without any dependencies")
    parser.add_argument("--render", type=Path, metavar="DIR", help="requires pypdfium2 and Pillow")
    args = parser.parse_args()
    verify()
    print("Figures 4–6: aggregate tables and both language versions agree")
    if args.render:
        render(args.render)
