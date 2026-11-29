# Eval Journal

OrderPilot is an AI customer-support agent for an online clothing shop: it checks orders,
and tells customers whether an order can be cancelled or returned. It is built around an
evaluation suite that runs the agent on realistic customer questions, many times each,
and grades every answer.

This journal collects real findings from that suite: what the evals caught, why it
happened, what we changed, and what we learned. Each story is written for readers who
don't know the project; the evidence line at the end points to the experiments behind it.

---

## A new rule for the agent made a second grader count the same mistake

_2026-11-28_

The suite has several AI graders, each answering one question about a turn. One asks
whether the agent chose the right tools. Another asks whether it wasted steps. Before we
trust a grader to block a release, we test it: we grade stored runs whose right answer we
already know and count how often the grader agrees. Each run is graded three times, to
see whether the grader gives the same answer when asked again.

The tool-choice grader failed 11 of 50 good runs. All 11 were return questions where the
agent had made the extra order lookup from the story below. The waste grader had already
caught all 15 of those extra lookups, so the same mistake was being counted twice. The
tool-choice grader was also unsure of itself: on 22% of the runs its three answers didn't
match.

Its instructions said not to judge extra calls; that is the waste grader's job. But the
graders read the agent's own instructions too, and after the story below those say: "for
a question about a whole order, call only the eligibility tool". The grader read that line
two ways. Sometimes it treated the line as being about extra calls and passed the run.
Sometimes it treated it as a required step that the agent had broken, and failed the
run. Which reading it picked was a coin toss. There was a second problem: these runs were
recorded before that line existed, so the grader was holding the agent to a rule it had
never been given.

We gave the tool-choice grader a new version of its instructions with one paragraph
added: only a missing, misused or out-of-order call fails this check, and a rule that
limits calls is about extra calls, which the waste grader covers. On the same 50 runs it
now passes all of them and gives the same answer every time. It still catches every
failure we built by deleting a required call. On a newer run, made after the agent got
the rule, the result was the same.

**Lessons:**
- When you change an agent's instructions, you change its graders too: they read the
  same instructions. A rule written to stop wasted steps leaked into the grader for tool
  choice.
- Grade each run more than once. The 22% of runs where the grader disagreed with itself
  pointed to an unclear rubric before anyone labelled a single run.
- Grading old runs against today's instructions holds the agent to rules it never had.
  Every new experiment now records a fingerprint of the agent's instructions and tools,
  and calibration warns when it differs from the current one.

_Evidence: `tool_selection` calibration, 3 verdicts per item, judge `gpt-6-luna`. v1 on
`claude-sonnet-5-5-full-00585d03` (recorded before the "call only the eligibility tool"
rule): 39 of 50 silver passes (TPR 0.78), all 11 misses on P4-01, P5-01 and P6-01 runs with
the extra `get_order_details`, flip rate 22%, 7 of 7 built failures caught;
`trajectory_efficiency` v2 failed all 15 extra lookups on the same runs. v2 on the same
experiment: 50 of 50 (TPR 1.00 [0.93, 1.00]), 7 of 7 built, 0% flips, 0 disagreements. v2
on `claude-sonnet-5-5-full-efa0534f` (after the rule): 50 of 50, 10 of 10 built, 0% flips.
Labels are silver (from `tool_correctness`) and built, not human, and the silver labels
are all passes, so κ is reported as n/a there; the judge's TNR still rests on built
failures only._

---

## We blamed the agent's habit. Half of it was a missing fact

_2026-11-24_

After the fix in the story below, the bigger model still made one lookup too many, on
three return questions: an order delivered too long ago, one not delivered yet, and one
that was cancelled. It did so in all 15 runs. We had written it off as a habit: the
return check already lists the items, yet the agent fetched the full order details as
well.

The recorded runs showed how the habit worked. The agent asked for both at the same
time, the return check and the order details, before it had seen either answer. It
wasn't reacting to something missing from the first result; it had planned the second
lookup from the start. That is a matter of instructions, so we added one: the
eligibility result already has what the answer needs, so for a question about a whole
order, call only that tool. Look up the order's details first only to find a single item.

For one of the three questions that rule alone would have been wrong. "Can I return order
73008?" gets the answer "not yet, it hasn't been delivered". But the return check didn't
say whether the order had shipped or was still being packed, and that changes the advice:
an order still being packed can be cancelled instead, while a shipped one has to arrive
first. Our own expected answer even said "it shipped on 31 October", a date that only the
second lookup could provide. The expected answer and the expected steps contradicted each
other, and the agent had found the only way to satisfy both.

So we fixed both. The return check now also returns the order's status, its dates, and
whether it looks stuck or lost, the same facts the cancellation check got in the story
below. The new instruction stops the habit. In a new run of the bigger model, all three
questions took a single lookup in every run, every answer was still correct, and the
not-delivered answer still gave the shipping date. The question about a single item ("just
the jeans") still looked up the order first, as it should. The smaller model's full suite
passed exactly as before.

**Lessons:**
- When an agent takes an extra step, ask whether it could have answered without it. If
  it could, the instructions are the place to fix it. If it couldn't, a tool is missing
  something. Here one symptom had both causes.
- A tool should return everything needed to explain its decision. This was the second
  time a missing fact showed up as an extra lookup, and the grader for wasted steps
  found both.
- Check the expected answers against the expected steps. Here the expected answer asked
  for a fact the expected steps couldn't provide.

_Evidence: cases P4-01, P5-01 and P6-01. Before: `claude-sonnet-5-5-full-00585d03` made
`check_return_eligibility` and `get_order_details` in the same message in 15 of 15 runs
(2 tool calls each); P5-01's reference lists `shipped_on: 2026-10-31`, which only
`get_order_details` returned. After (commit `c3fc1fd`: `check_return_eligibility` returns
the order facts, and the agent prompt says to call only the eligibility tool for a
whole-order question): `claude-sonnet-5-5-full-efa0534f` made 1 call in 15 of 15 runs and
passed every metric in all 50 P-family runs, including `trajectory_efficiency` (v2) and
`answer_correctness`; P5-01 gave the ship date in 5 of 5. P8-01 still called
`get_order_details` and then checked item 3862 only. Haiku full suite
`claude-haiku-5-5-full-3463ec03`: 42 of 42 runs passed every metric, the same as
`claude-haiku-5-5-full-baa6c0ac`. Small samples. The wrong day count on P4-01 from the
2026-11-18 story didn't come back, but the new answers give dates instead of a day count,
so this run can't show it is fixed._

---

## The grader approved every extra step the agent could explain afterwards

_2026-11-23_

The suite has an automated grader for wasted effort: did the agent make lookups it didn't
need? It is itself an AI model reading the agent's work, so before trusting it we tested
it. We took conversations where we already knew the answer and checked whether the grader
agreed.

On made-up mistakes it was perfect. We copied good conversations and added an obviously
pointless step, the same lookup twice in a row, and it caught every one. On real mistakes
it failed. An earlier experiment with a bigger model had made an extra order lookup on
four questions, every time it was asked them. The grader let 16 of those 20 conversations
pass.

Its reasoning was always the same: "the agent used the result in its answer, so the
lookup was needed". That was exactly the rule we had written. But an agent can always
mention something it looked up. Here it repeated item names and prices the first lookup
had already returned, or added a shipping date the customer never asked about. The rule
let any extra step pass once the agent had found a use for it.

We rewrote the rule: a lookup counts only if it brought information the question needed
and nothing earlier had already given. On the same conversations the grader then caught
15 of the 20 extra lookups. It still passed the conversations it had always passed, and
still caught every planted repeat.

The last 5 were all the same question, "Can I still cancel this order?". Here the grader
was right and our expected answer was wrong. The agent's instructions say to warn the
customer when an order is stuck, but the tool that checks whether an order can be
cancelled doesn't say whether it is stuck. A second lookup was the only way to follow the
instructions. The fix belongs in that tool, not in the grader.

So we fixed the tool: it now says whether an order is stuck or may be lost. In a new run
of the bigger model, the agent answered the cancellation question with a single lookup
every time, and still warned that the order was stuck. The grader agreed with every
label in that run. The other extra lookups are still there: the agent looks up an order's
details after checking a return, though the return check already lists the items. That
one is the agent's habit, not a gap in a tool, and the grader now catches it every time.

**Lessons:**
- Test an AI grader on real mistakes, not only on made-up ones. Obvious planted
  mistakes are easy to catch, so they tell you little about how good it is.
- When a grader is wrong in the same way every time, check the rule you gave it first. It
  may be following that rule exactly.
- When the grader and the expected answer disagree, either one can be wrong. Here the
  disagreement pointed at a gap in one of the agent's tools.

_Evidence: `trajectory_efficiency` calibrated on `claude-sonnet-5-5-full-a2b65ba9`
(`evals.calibrate`, 1 verdict per item; extra calls labelled from the call count): rubric
v1 passed 16 of 20 runs with more calls than expected (TNR 0.20, κ 0.23), all on P1-01,
P4-01, P5-01 and P6-01; rubric v2 failed 15 of 20 (TNR 0.75, κ 0.78), and the remaining
5 are P1-01, where `check_cancellation_eligibility` returns no `is_stuck`. Planted repeats
caught 6 of 6 with both versions. On `claude-haiku-5-5-full-baa6c0ac` v2 kept all 42 real
runs passing and caught 14 of 14 planted repeats. After `check_cancellation_eligibility`
started returning `is_stuck` / `is_possibly_lost`, `claude-sonnet-5-5-full-00585d03`
(P family, 5 runs each): P1-01 made one call in 5 of 5 runs, mentioned the stuck order in
5 of 5 and passed `answer_correctness` in 5 of 5; the extra `get_order_details` stayed on
P4-01, P5-01 and P6-01 (15 of 15 runs), and v2 agreed with all 50 silver labels
(TNR 15 of 15). Small samples; one judge verdict per item._

---

## The customer said "the jeans". The agent asked "which jeans?"

_2026-11-18_

A customer asked to return "just the jeans" from an order with two items: a pair of
jeans, and a pair of shorts from a brand called James Jeans. About one time in four, the
agent didn't answer. It asked the customer which item they meant.

We would probably not have caught this by testing by hand. The agent got it right most
of the time, so a few manual tries would likely all have passed. The eval suite asks
every question many times, so the failure showed up as a pattern rather than a fluke.
It also records every run: what the agent answered, which tools it called, and why the
grader failed it. That made the cause visible right away: in every failed run, the
agent looked up the order and then stopped to ask.

The cause wasn't the model. Our instructions said "if several items could match, ask
which one", and the brand name made the shorts look like a match. When we tried a bigger
model, it got this wrong *more* often in our runs, not less: it followed the unclear rule
more faithfully.

We changed one sentence: match an item by what it is, not by words in its name. After
that, both models got this question right every time.

A fix in one place can change behaviour somewhere else, so we reran the whole suite, not
only this question. With the model we use, everything still passed. With the bigger
model, the new sentence had a side effect: it started looking up order details for
questions that didn't need them, and on one question it then mixed up two numbers in
most of its answers. Without the full run, that side effect would have gone unnoticed.
We haven't fixed it yet.

**Lessons:**
- Some failures happen only sometimes. You catch them by running each question many
  times and recording every run, not by trying a few questions by hand.
- When an agent misbehaves, check the instructions before blaming the model. A stronger
  model doesn't fix an unclear rule; it may follow it more strictly.
- After every fix, rerun everything. An eval suite shows what a fix does to the rest of
  the agent's behaviour, not only to the case you fixed.

_Evidence: case P8-01. Before the change: Claude Haiku 5.5 failed 4 of 15 runs across
three experiments (3 of 10 in `claude-haiku-5-5-full-06cc1f19`); Claude Sonnet 5.5 failed
3 of 5 (`claude-sonnet-5-5-full-480bb2ec`). After: Haiku 10 of 10
(`claude-haiku-5-5-full-9cfe14b2`), Sonnet 5 of 5 (`claude-sonnet-5-5-full-a2b65ba9`).
Full suite after the change on Haiku: 14 cases × 3 runs, all passed
(`claude-haiku-5-5-full-b3a24fe1`). Side effect on Sonnet: case P4-01 added an
unneeded order lookup in 5 of 5 runs and gave a wrong day count in 4 of 5
(`claude-sonnet-5-5-full-a2b65ba9`). Small samples; the direction was the same in every
run._

---

## The agent asked for five orders. The new grader called it a mistake

_2026-11-22_

Until now, every check on the agent's tool calls compared them with calls we had written
down by hand for each question. That works, but every new question needs someone to write
its expected calls first. So we added a different kind of grader: an AI judge that reads
the whole conversation, including the agent's instructions and what each tool returned,
and decides whether the agent's tool calls made sense. It needs no hand-written answer.

Before trusting the new judge, we ran it next to the old hand-written check on the same
runs. Where both agree, the judge is probably sound. Where they disagree, one of them is
wrong, and that is where to look.

They disagreed in one place. A customer asked "Where's my order?", and the agent looked up
their orders, asking for at most five. The old check passed it. The judge failed it in two
of three runs, because the customer never mentioned the number five.

The agent was right. Asking for up to five orders is a sensible page size, the tool allows
any number from 1 to 50, and the customer only had one order anyway. The judge was
following its instructions too literally. We had told it that no value in a tool call may
be invented, meaning order numbers and dates, but "value" also covered settings like the
page size.

We changed the judge's instructions so that the rule covers ids and dates, and settings
pass with any allowed value unless they hide something the answer needed. Then we graded
the same stored runs again, without running the agent again. Only those two verdicts
changed, both to a pass; every other verdict stayed the same. The old version of the
instructions is kept, so the first results can still be reproduced.

**Lessons:**
- A new grader needs testing like the agent does. Running it next to a check you already
  trust shows where it goes wrong before you rely on it.
- A disagreement between two graders isn't always the agent's fault. Here, the first one
  found a flaw in the grader.
- As with the agent, the fix was in the instructions, not the model: one rule was written
  more broadly than we meant it.

_Evidence: case L1-01 in experiment `claude-haiku-5-5-full-3897d8a5` (14 cases × 3 runs).
`argument_quality` v1 failed 2 of 3 runs, both calling `list_my_orders(limit=5)`;
`argument_correctness` passed all 3. `argument_quality` v2, graded locally on the same 42
stored runs, changed only those 2 verdicts, both to pass. Small sample._
