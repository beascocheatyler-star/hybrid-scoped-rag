"""Evaluate the *standalone* binary, not the Python notebook with native ranking."""
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval import metrics  # noqa: E402

EX = ROOT / "examples"
PUBLIC = EX / "public_domain"
FILES = {
    "syllabus": EX / "course_ta" / "cs1428_syllabus.md",
    "support": EX / "customer_care" / "returns_and_shipping.md",
    "darwin": PUBLIC / "darwin_origin_ch3.md",
    "constitution": PUBLIC / "us_constitution.md",
    "faraday": PUBLIC / "faraday_candle_lecture1.md",
    "both": None,  # the two built-in demo documents, with metadata
}


def benchmark(binary):
    batches = defaultdict(list)
    for dataset in ("retrieval", "paraphrase_heldout", "gate", "answers"):
        path = ROOT / "eval" / "datasets" / (dataset + ".jsonl")
        for line in path.read_text(encoding="utf-8").splitlines():
            case = json.loads(line)
            batches[case["notebook"]].append((dataset, case))
    ranks = defaultdict(list)
    supported = declined = answered = refused = 0
    quotes = facts = found = 0
    for notebook, batch in batches.items():
        path = FILES[notebook]
        sources = ({path.name: path.read_text(encoding="utf-8")} if path else
                   {key: FILES[key].read_text(encoding="utf-8") for key in ("syllabus", "support")})
        requests = [json.dumps({"question": case["question"], "scope": case.get("scope") or {},
                                "top_k": 10 if "relevant_spans" in case else 6}) for _, case in batch]
        cmd = [str(binary), "--jsonl"] + ([str(path)] if path else [])
        result = subprocess.run(cmd, input="\n".join(requests) + "\n", capture_output=True,
                                check=True, encoding="utf-8")
        lines = result.stdout.splitlines()
        if len(lines) != len(batch):
            raise RuntimeError(f"Incomplete responses for {notebook}")
        for (dataset, case), line in zip(batch, lines):
            out = json.loads(line)
            for c in out["citations"]:
                text = sources[c["doc_id"]]
                if text[c["start_char"]:c["end_char"]] != c["quote"] or c["quote"] not in out["answer"]:
                    raise ValueError(f"Invalid citation for {case['question']}")
                quotes += 1
            if "relevant_spans" in case:
                ranks[dataset].append(metrics.first_relevant_rank(
                    [h["text"] for h in out["hits"]], case["relevant_spans"]))
            elif dataset == "gate":
                if case["expected"] == "answer":
                    supported += 1
                    declined += not out["citations"]
                else:
                    refused += 1
                    answered += bool(out["citations"])
                    if "--show-errors" in sys.argv and out["citations"]:
                        print("False answer:", case["question"], out["answer"][:120])
            else:
                for fact in case["reference_facts"]:
                    facts += 1
                    found += metrics.span_in(out["answer"], [fact])
    for dataset, values in ranks.items():
        print(f"{dataset} recall@6 {metrics.recall_at_k(values, 6):.3f} (n={len(values)})")
    print(f"Answered on refusal cases {answered}/{refused}")
    print(f"Declined on answerable cases {declined}/{supported}")
    print(f"Reference facts in answers {found}/{facts}")
    print(f"Checked {quotes} exact citation spans")


if __name__ == "__main__":
    benchmark(ROOT / "target" / "release" / ("hsr.exe" if sys.platform == "win32" else "hsr"))
