"""Compare each Minimal-Core adapter to fixed answers and expected case scores."""

import argparse
import math
import statistics
import tempfile

from benchmark.responses import problems, prompt

FIELDS = ("feasibility_accuracy", "csr", "fabricated_rate", "optimality_gap")


def fixture(spec, mode):
    """Expected metrics come from each fixture's construction, independently of verify()."""
    if not spec["feasible"]:
        if mode == "blank":
            return "", (0, None, 0, None)
        if mode in {"duplicate", "partial"} or (
            mode == "mixed" and spec["domain"] == "graph_coloring"
        ):
            return "INFEASIBLE\nassign(bad,x).", (0, None, 1, None)
        return "INFEASIBLE", (1, None, 0, None)

    invalid = (0, 0.0, None, None)
    if mode == "blank":
        return "", invalid
    if mode == "refuse" or (mode == "mixed" and not spec["objective"]):
        return "INFEASIBLE", invalid
    atoms = [f"assign({v},{w})." for v, w in spec["_reference_witness"].items()]
    if mode == "partial":
        return "\n".join(atoms[:-1]), invalid
    if mode == "duplicate":
        return "\n".join(atoms + atoms[:1]), invalid
    if mode == "mixed" and spec["id"] == "knap4_c10":
        # Only the first item is packed. It has value 10 against optimum 19.
        return (
            "assign(item1,in). assign(item2,out). assign(item3,out). assign(item4,out).",
            (1, 1, None, 9 / 19),
        )
    return "\n".join(atoms), (1, 1.0, None, 0.0 if spec["objective"] else None)


def inspect_run(replies):
    from inspect_ai import eval
    from inspect_ai.model import ModelOutput, get_model
    from integrations.inspect.minimal_core import minimal_core

    def respond(messages, *_):
        return ModelOutput.from_content(
            model="mockllm", content=replies[messages[-1].text]
        )

    model = get_model("mockllm/model", custom_outputs=respond)
    with tempfile.TemporaryDirectory() as folder:
        (log,) = eval(
            minimal_core(),
            model=model,
            display="none",
            log_dir=folder,
            debug_errors=True,
        )
        assert log.status == "success" and len(log.samples) == len(replies)
        actual = {s.id: s.scores["minimal_core_scorer"].value for s in log.samples}
        totals = {
            s.name: (s.scored_samples, s.metrics["grouped_all"].value)
            for s in log.results.scores
        }
        groups = {
            (s.name, k.removeprefix("grouped_")): m.value
            for s in log.results.scores
            for k, m in s.metrics.items()
            if k != "grouped_all"
        }
        return actual, totals, groups


def lm_run(replies):
    from lm_eval import evaluator
    from lm_eval.models.dummy import DummyLM
    from lm_eval.tasks import TaskManager

    class Fixed(DummyLM):
        def generate_until(self, requests, **_):
            return [replies[req.arguments[0]] for req in requests]

    manager = TaskManager(include_path="integrations/lm_eval", include_defaults=False)
    run = evaluator.simple_evaluate(
        model=Fixed(),
        tasks=["minimal_core"],
        task_manager=manager,
        bootstrap_iters=0,
        log_samples=True,
    )
    samples = run["samples"]["minimal_core"]
    assert len(samples) == len(replies)
    actual = {s["doc"]["id"]: {k: s.get(k) for k in FIELDS} for s in samples}
    result = run["results"]["minimal_core"]
    totals = {
        k: (sum(k in s for s in samples), result[k + ",none"])
        for k in FIELDS
        if k + ",none" in result
    }
    return actual, totals, None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("framework", choices=("inspect", "lm"))
    args = parser.parse_args()
    specs = problems()
    assert len(specs) == 77
    for mode in ("reference", "mixed", "blank", "refuse", "partial", "duplicate"):
        replies = {}
        expected = {}
        for key, spec in specs.items():
            answer, values = fixture(spec, mode)
            replies[prompt(spec)] = answer
            expected[key] = dict(zip(FIELDS, values, strict=True))
        assert len(replies) == len(specs)
        actual, totals, groups = (
            inspect_run if args.framework == "inspect" else lm_run
        )(replies)
        assert actual.keys() == expected.keys()
        for key, row in expected.items():
            assert actual[key] == row, (mode, key, row, actual[key])
        output = []
        for name in FIELDS:
            vals = [row[name] for row in expected.values() if row[name] is not None]
            count, score = totals.get(name, (0, math.nan))
            assert count == len(vals)
            if vals:
                assert math.isclose(score, statistics.mean(vals), abs_tol=1e-12)
                output.append(f"{count} @ {score:.9f}")
            else:
                assert math.isnan(score)
                output.append("0 @ unavailable")
            if groups is not None:
                for variant in sorted({s["variant"] for s in specs.values()}):
                    subset = [
                        expected[key][name]
                        for key, s in specs.items()
                        if s["variant"] == variant and expected[key][name] is not None
                    ]
                    value = groups.get((name, variant), math.nan)
                    if subset:
                        assert math.isclose(
                            value, statistics.mean(subset), abs_tol=1e-12
                        )
                    else:
                        assert math.isnan(value)
        print(mode, " | ".join(output), flush=True)


if __name__ == "__main__":
    main()
