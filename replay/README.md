# Check Minimal-Core scores in both frameworks

[PR 14](https://github.com/sarkar-dipankar/minimal-core-benchmark/pull/14) uses one response scorer in Inspect AI and the LM Evaluation Harness. The adapters still need to select the same problems, return the right fields and aggregate over the right subsets. This replay supplies six fixed response sets for all 77 local problems, without calling a model.

The expected values are constructed from the stored labels, witnesses and the documented response contract. The script checks each problem and each metric against those expectations before comparing totals. It also checks each Inspect variant. A score reported for a metric with no eligible cases would fail the check.

| Response set | Feasibility accuracy | Mean constraint satisfaction | Fabrication rate | Mean optimality gap |
|---|---:|---:|---:|---:|
| Stored witnesses and explicit infeasibility | 77/77 | 63/63 | 0/14 | 0 across 11 |
| Mixed responses | 20/77 | 11/63 | 5/14 | 9/209 across 11 |
| Empty response | 0/77 | 0/63 | 0/14 | Unavailable |
| Always answer INFEASIBLE | 14/77 | 0/63 | 0/14 | Unavailable |
| Missing assignment, fabricated on infeasible | 0/77 | 0/63 | 14/14 | Unavailable |
| Duplicate assignment, fabricated on infeasible | 0/77 | 0/63 | 14/14 | Unavailable |

The mixed run solves the 11 optimization problems, declares the other 52 feasible problems infeasible, and includes an assignment on five infeasible graph-coloring problems. The only suboptimal solution packs item 1 in `knap4_c10`. It earns 10 against an optimum of 19. Dividing its relative gap of 9/19 by 11 gives 9/209.

## Reproduce

Use this fork's `reproduce/adapter-parity` branch. Run in its root on CPython 3.12. Each environment needs its framework. Inspect also loads its token-counting vocabulary, so cache it during setup.

```sh
python3.12 -m venv .inspect-env
python3.12 -m venv .lm-env
.inspect-env/bin/python -m pip install inspect-ai==0.3.298
.lm-env/bin/python -m pip install lm-eval==0.4.13
.inspect-env/bin/python -c 'import tiktoken; tiktoken.get_encoding("o200k_base")'
```

With the dependencies and vocabulary cached, both checks run offline. Use normal Python so that the replay assertions are active.

```sh
PYTHONPATH=. .inspect-env/bin/python replay/adapters.py inspect
PYTHONPATH=. .lm-env/bin/python replay/adapters.py lm
```

Both runs print eligible count and mean in the table's column order. When no gap is defined, Inspect records zero eligible samples with a NaN aggregate and lm-eval omits that field. The table labels both unavailable. The harness warns about unequal metric counts. This check covers the single task and its per-metric denominators. It makes no claim about weighting in a larger multi-task group.

Prepared with Codex.
