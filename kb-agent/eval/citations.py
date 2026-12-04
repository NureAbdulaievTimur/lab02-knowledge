import argparse
import json
import re
from pathlib import Path

CITATION_RE = re.compile(r"\[\[([^\]]+)\]\]")
SOURCE_ATTR_RE = re.compile(r'source="\[\[([^\]]+)\]\]"')


def check_citations(answer: str, observations: list[str]) -> dict:
    """Verify that every [[...]] citation in answer matches a source="[[...]]" in observations."""
    cited = [c.strip() for c in CITATION_RE.findall(answer or "")]
    available_sources: set[str] = set()
    for obs in observations:
        for src in SOURCE_ATTR_RE.findall(obs):
            available_sources.add(src.strip())
            # Also allow citing just [[Note Title]] when fragment is [[Note Title#Heading]]
            if "#" in src:
                available_sources.add(src.split("#", 1)[0].strip())

    matched = [c for c in cited if c in available_sources]
    unmatched = [c for c in cited if c not in available_sources]
    grounded = bool(cited) and len(unmatched) == 0

    return {
        "grounded": grounded,
        "total_citations": len(cited),
        "matched": matched,
        "unmatched": unmatched,
        "available_sources": sorted(available_sources),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Check citations in a saved trace JSON")
    parser.add_argument("trace_file", type=str, help="Path to trace JSON file")
    args = parser.parse_args()

    trace_path = Path(args.trace_file)
    data = json.loads(trace_path.read_text(encoding="utf-8"))
    answer = data.get("final_answer") or ""
    observations = [
        step.get("observation") or ""
        for step in data.get("trace", [])
        if step.get("observation")
    ]
    report = check_citations(answer, observations)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
