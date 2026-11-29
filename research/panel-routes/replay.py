"""Replay recorded model ballots under explicit failure scopes. Python 3.10+."""
from collections import Counter
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path

from panelcert import Panel
from topology import preflight

HERE = Path(__file__).resolve().parent
VOTES_SHA = "5484ead84d512074f03c0ecbf69308387e34fc30a353f0cdac20aedef4a57b1a"
MODELS = {
    # Recorded upstream route and declared developer group, respectively.
    "claude-haiku-5-5": ("LLM Gateway", "Anthropic"),
    "claude-sonnet-5-5": ("LLM Gateway", "Anthropic"),
    "deepseek-v4.1-flash-flex": ("Neuralwatt", "DeepSeek"),
    "gemini-3.8-flash": ("LLM Gateway", "Google"),
    "gemma-4-31b": ("Neuralwatt", "Google"),
    "glm-5.3": ("Neuralwatt", "Z.ai"),
    "glm-5.3-flash-flex": ("Neuralwatt", "Z.ai"),
    "gpt-6-luna": ("LLM Gateway", "OpenAI"),
    "gpt-6.1-sol": ("LLM Gateway", "OpenAI"),
    "qwen-3.8-27b": ("Neuralwatt", "Qwen"),
}
LABELS = tuple("ABCDEFGHIJ")


def evaluate(rows, models, roster, f):
    certified = disagreements = 0
    for row in rows:
        panel = Panel(roster, LABELS)
        for model, vote in zip(models, row["votes"], strict=True):
            if vote != "[invalid]":
                panel.record(model, vote)
        decision = panel.certify(f)
        if decision.winner is not None:
            certified += 1
            disagreements += decision.winner != row["target"]
        # Check the witness on each finished item against its exact bound.
        counts = Counter(panel.completion(decision).values())
        assert counts[decision.leader] - counts[decision.rival] == decision.margin
    return {"certified": certified, "key_disagreements": disagreements}


def main():
    source = (HERE / "evidence" / "votes.json").read_bytes()
    if sha256(source).hexdigest() != VOTES_SHA:
        raise ValueError("Unexpected fixture digest")
    data = json.loads(source)
    models, rows = data["models"], data["rows"]
    assert set(MODELS) == set(models)
    singleton = {m: m for m in models}
    route = {m: MODELS[m][0] for m in models}
    developer = {m: MODELS[m][1] for m in models}
    invalid = sum(row["votes"].count("[invalid]") for row in rows)
    unanimous = [r for r in rows if len(set(r["votes"])) == 1 and r["votes"][0] in LABELS]
    results = {
        "questions": len(rows), "slots_per_item": len(models), "unresolved": invalid,
        "unanimous": len(unanimous),
        "unanimous_key_disagreements": sum(r["target"] != r["votes"][0] for r in unanimous),
        "no_rewrites": evaluate(rows, models, route, 0),
        "one_model": evaluate(rows, models, singleton, 1),
        "one_developer": evaluate(rows, models, developer, 1),
        "one_recorded_route": evaluate(rows, models, route, 1),
        "single_moves": {}, "two_moves": [],
    }
    # Omission policy: a declared unavailable route is removed from the electorate.
    # A strict winner in both halves is also strict when both halves participate.
    drop_count = drop_disagreements = 0
    for row in rows:
        winners = []
        for active in sorted(set(route.values())):
            surviving = {m: route[m] for m in models if route[m] == active}
            panel = Panel(surviving, LABELS)
            for model, vote in zip(models, row["votes"], strict=True):
                if model in surviving and vote != "[invalid]":
                    panel.record(model, vote)
            winners.append(panel.certify(0).winner)
        if winners[0] is not None and winners[0] == winners[1]:
            drop_count += 1
            drop_disagreements += winners[0] != row["target"]
    results["one_route_dropped_from_electorate"] = {
        "certified": drop_count, "key_disagreements": drop_disagreements
    }
    for voter in models:
        moved = {**route, voter: "third route"}
        results["single_moves"][voter] = evaluate(rows, models, moved, 1)
    gateway = [m for m in models if route[m] == "LLM Gateway"]
    hosted = [m for m in models if route[m] == "Neuralwatt"]
    for first, second in product(gateway, hosted):
        moved = {**route, first: "third route", second: "third route"}
        assert preflight(moved, 1).best_margin == 2
        results["two_moves"].append({"moved": [first, second], **evaluate(rows, models, moved, 1)})
    results["three_moves"] = []
    for pair_group, single_group in ((gateway, hosted), (hosted, gateway)):
        for pair, single in product(combinations(pair_group, 2), single_group):
            migrants = (*pair, single)
            moved = {**route, **dict.fromkeys(migrants, "third route")}
            results["three_moves"].append({"moved": migrants, **evaluate(rows, models, moved, 1)})
    results["counterfactual"] = "Recorded votes held fixed. One new distinct route assumed."
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
