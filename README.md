# OrderPilot - Eval-Driven AI Agent for E-commerce Customer Support

[![CI](https://github.com/miladbehrooz/orderpilot-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/miladbehrooz/orderpilot-agent/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![LangGraph](https://img.shields.io/badge/built%20with-LangGraph-1c3c3c)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
![Status](https://img.shields.io/badge/status-under%20active%20development-orange)

OrderPilot is a customer-support agent for an online clothing shop, built with LangChain and
LangGraph. It verifies the customer, looks up their orders, and tells them whether an order
can still be cancelled or returned, and why.

The agent is only half of the project. The other half is an **evaluation suite** that runs
the agent on hand-written customer questions, several times each, and grades every run on
the answer, the tools it called and the arguments it passed. Each change to the agent is
measured, not just tried by hand.

> 🚧 **Work in progress.** Milestone 1 (read-only support) is done and evaluated. Writes
> (cancellations, returns, support tickets) and a multi-agent version are next; see the
> [roadmap](#roadmap).

## Example

<p align="center">
  <img src="docs/assets/example-chat.svg" width="640"
       alt="A customer, James Patel, asks to see his orders. The agent asks for his name, email and postal code, verifies him and lists three orders, flagging order 57000 as stuck in Processing for 15 days. He asks to cancel the processing order: the agent says it is eligible and that customer support can cancel it. He asks about order 57001: the agent says it can't be cancelled because it already shipped, but can be returned within 30 days of delivery.">
</p>

<p align="center"><em>An example conversation with real data. The decisions and numbers come from the tools, not from the model.</em></p>

## Highlights

- **Business rules live in code, not in the prompt**
- **Authentication is enforced by the graph**
- **The model can't act as another customer**
- **Reproducible by design**
- **Errors are data**
- **Engineering hygiene**

## Architecture

<p align="center">
  <img src="docs/assets/architecture-sketch.svg" width="830"
       alt="Architecture. A customer talks to a LangGraph agent. Inside it, an auth gate comes first, then a chat model that calls tools. The tools call the services, which read the database. An eval harness tests the agent.">
</p>

## Evaluation

Most agent demos show one good conversation. This one tests the agent the way it will fail
in practice: on the same questions many times, against known correct answers.

- **Hand-written cases** in [`evals/datasets/`](evals/datasets/), each tied to a scenario in
  [docs/scenarios.md](docs/scenarios.md): lookups, cancellation and return eligibility
  (inside or outside the 30-day window, not yet delivered, already returned, a single item of
  an order, …). Each case has a reference answer, key facts and the expected tool calls.
- **Metrics**, each answering one question:

  | Metric                  | Question                                         | Grader                                    |
  | ----------------------- | ------------------------------------------------ | ----------------------------------------- |
  | `answer_correctness`    | Is the final answer right?                       | LLM judge (OpenAI), against the reference |
  | `tool_correctness`      | Did the agent call the expected tools?           | Code: openevals trajectory match          |
  | `argument_correctness`  | With the expected arguments?                     | Code: openevals trajectory match          |
  | `reason_code`           | Did the eligibility tool return the right code?  | Code, against the reference               |
  | `step_count`            | How many tool calls did it take?                 | Code, reported as a number                |
  | `tool_selection`        | Were suitable tools called, in a sensible order? | LLM judge (OpenAI), reference-free        |
  | `argument_quality`      | Are the arguments the ones the customer meant?   | LLM judge (OpenAI), reference-free        |
  | `trajectory_efficiency` | Were needless tool calls avoided?                | LLM judge (OpenAI), reference-free        |

- **Hybrid grading.** The first four metrics compare against hand-written references,
  which are slow to write. The **reference-free LLM judges** read the whole run (tool calls
  and results included) and the agent's own rules, and grade it without a golden
  trajectory: tool selection, arguments and efficiency now, task completion and
  faithfulness to the tool results next. Rules that must never break (authentication, one
  customer never seeing another's data) stay **code checks**. The hand-written cases are kept as regression tests,
  and the judges are calibrated against human labels. See [docs/evals.md](docs/evals.md) and
  [docs/metrics.md](docs/metrics.md).

- **Reliability, not luck:** every case runs *k* times. The report shows the pass rate,
  **pass^k** (every run passed) and **pass@k** (at least one passed) per scenario, plus
  flaky cases and latency.
- **Latest full run:** 14 cases × 3 runs on Claude Haiku 5.5, all passed. The sample is
  small and the LLM judge is not yet calibrated against human labels; both are on the roadmap.


## Quickstart

### Prerequisites
- [uv](https://docs.astral.sh/uv/) (it installs Python 3.11+ for you)
- An Anthropic or OpenAI API key for the agent
- Optional: a free [LangSmith](https://smith.langchain.com) account for tracing, Studio and evals

### 1. Install
```bash
git clone https://github.com/miladbehrooz/orderpilot-agent.git
cd orderpilot-agent
uv sync
cp sample.env .env        # then set ANTHROPIC_API_KEY (or switch LLM_PROVIDER to openai)
```

### 2. Get the data
OrderPilot uses **theLook E-commerce**, a synthetic clothing-shop dataset from Google's
Looker team. Download it from
[Kaggle](https://www.kaggle.com/datasets/mustafakeser4/looker-ecommerce-bigquery-dataset)
and put these five CSVs in `data/`:

`users.csv` · `orders.csv` · `order_items.csv` · `products.csv` · `distribution_centers.csv`

Or with the [Kaggle CLI](https://www.kaggle.com/docs/api) (needs a Kaggle API token):
```bash
uvx kaggle datasets download mustafakeser4/looker-ecommerce-bigquery-dataset -p data --unzip
```

### 3. Build the database
```bash
uv run python scripts/build_db.py --data-dir data --out ecommerce.sqlite --today 2026-11-12
```
The script cleans the data, shifts all dates so the latest event falls just before
`--today`, validates the result and writes `ecommerce.sqlite`. Keep `--today 2026-11-12`: the
eval cases are pinned to that date. Details are in [docs/data.md](docs/data.md).

### 4. Chat with the agent
In the terminal:
```bash
uv run python -m orderpilot
```

Or with a UI, through the LangGraph dev server:
```bash
uv run langgraph dev      # serves the `orderpilot` graph at http://127.0.0.1:2024
```

| UI                   | Use it for                                                            | How                                                                                                                                    |
| -------------------- | --------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------- |
| **LangGraph Studio** | Debugging: graph view, state after each step, tool calls, time travel | Opens automatically. Needs `LANGSMITH_API_KEY` in `.env`.                                                                              |
| **Agent Chat UI**    | Chatting like a customer, demos                                       | Open [agentchat.vercel.app](https://agentchat.vercel.app), enter `http://127.0.0.1:2024` and graph ID `orderpilot`. No account needed. |

Safari blocks `https://` pages from reaching `localhost`. Use Chrome or Firefox, or run
`uv run langgraph dev --tunnel` and use the URL it prints.

**Demo customer.** The agent first asks who you are. Use the customer from the example
above (James Patel, `jamespatel@example.org`, postal code `68695-000`), or pick any
customer from the database:
```bash
sqlite3 ecommerce.sqlite "SELECT first_name, last_name, email, postal_code FROM users
  WHERE id IN (SELECT user_id FROM orders) ORDER BY random() LIMIT 3;"
```

**Tracing:** set `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` in `.env` to send every run
(model calls, tool calls, tokens, latency) to LangSmith. Tests never trace.

## Running the evals

1. In `.env`, set `LANGSMITH_API_KEY`, `OPENAI_API_KEY` (for the judge) and `EVAL_JUDGE_MODEL`.
2. Upload the cases to LangSmith, then run an experiment:
   ```bash
   uv run python -m evals.sync --dataset m1
   EVAL_REPEATS=1 uv run python -m evals.run --split smoke   # quick check
   uv run python -m evals.run --split full                   # k = EVAL_REPEATS (default 3)
   ```

Each case is one question from an already-verified customer. The report is printed and its
overall numbers are attached to the experiment in LangSmith. `sync` and `run` refuse to
start if the database was built with a different `--today` than the dataset expects.

To check how far the LLM judges can be trusted, they are graded against human labels in
the judge dataset, [`evals/datasets/m1-judges/`](evals/datasets/m1-judges/): real runs
labelled by hand, and failing turns written by hand where real failures are rare (their
tool results come from the real tools). `annotate queue` adds an experiment's runs worth
labelling (every run a judge failed, and one run per case) to a LangSmith annotation queue
per judge; `annotate pull` copies the labels and notes into the repo; `calibrate` grades
every labelled turn (no agent runs, nothing written to LangSmith) and says whether each
judge is ready to gate:
```bash
uv run python -m evals.annotate queue --experiment <experiment name> --dry-run  # what would be queued
uv run python -m evals.annotate queue --experiment <experiment name>            # fill the queues
uv run python -m evals.annotate pull --experiment <experiment name>             # labels -> runs.yaml
uv run python -m evals.calibrate --dry-run                                      # counts and cost
uv run python -m evals.calibrate                                                # accuracy, precision, TPR, TNR, κ, flips, readiness
```

## Development

```bash
uv run pytest                                   # unit tests (no real LLM calls)
uv run ruff check . && uv run ruff format .     # lint and format
uv run mypy                                     # strict type check
uv run pre-commit install                       # run the checks on every commit
```

## Roadmap

**Done**
- [x] Read-only tools: verify customer, list orders, order details, cancellation and return eligibility
- [x] Single-agent LangGraph loop with an auth gate and lockout
- [x] Terminal chat, LangGraph Studio and Agent Chat UI; LangSmith tracing
- [x] Eval harness on LangSmith: `answer_correctness`, `tool_correctness`, `argument_correctness`, `reason_code`, `step_count`; pass^k / pass@k report

**Next: evaluation**
- [x] Reference-free LLM judges of the trajectory: tool selection, argument quality, efficiency
- [ ] Reference-free LLM judges of the answer: task completion, faithfulness to tool results
- [x] Calibration tooling: annotation queues for human labels, a judge dataset of labelled runs and hand-written failing turns, and each judge's agreement with it (accuracy, precision, TPR, TNR, κ, flip rate, readiness)
- [ ] Calibrate every judge with human labels and its own dataset, before it gates anything
- [ ] Safety gates in code: no data leaks, no internal IDs, auth before data, prompt-injection cases
- [ ] Multi-turn conversations with a simulated customer
- [ ] Smoke evals in CI on every pull request

**Next: agent**
- [ ] Milestone 2 write tools: `cancel_order`, `return_items`, `create_support_ticket`
- [ ] Confirmation before any write, and grading on the database state after each conversation
- [ ] Authentication on the LangGraph server before any deployment
- [ ] A supervisor/worker multi-agent version, compared with the single agent on the same evals

## Known limitations
- The data is synthetic and the eval set is still small (14 cases). Results are a signal,
  not a benchmark.
- The LLM judges are not yet calibrated against human labels.
- The local LangGraph server has no authentication, so it is for local use only.


## License

[MIT](LICENSE)
