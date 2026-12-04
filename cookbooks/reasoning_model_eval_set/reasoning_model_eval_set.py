# /// script
# requires-python = ">=3.10"
# dependencies = ["system-one-adapter[openai]>=0.2.1", "typesafe-sdk>=0.7.0", "ipython", "cooksafe>=0.3.0,<0.4.0"]
# ///

# %% [markdown]
# # Build an eval set with a reasoning model
#
# TypeSafe's open-source
# [`system-one-adapter`](https://github.com/typesafe-ai/system-one-adapter-python) client
# lets you answer System One questions with an LLM instead of Jev, which is useful for
# comparing Jev with an LLM on cost, speed, and intelligence. You ask an LLM your
# question set once, save its answers as the ground truth (the answers you treat as correct),
# and score Jev against them.
#
# Using `gpt-6.1-sol`, a reasoning model, we created an eval set holding the model's answer
# to a set of questions for 216 messages from a public banking dataset. On the two questions
# people had labelled, the reasoning model matched the human label on 214 of 216 messages for
# whether a message fits any category, and on 187 of 200 for which category. Per message it
# took a median 4.71 seconds and cost \$0.00433 on average. Jev agreed with it on 90% to 100%
# of the messages for each question, at a median 0.28 seconds and an average \$0.00004 per
# message.
#
# ```mermaid
#   %%{init: {"fontFamily": "Inter, sans-serif", "flowchart": {"wrappingWidth": 300, "subGraphTitleMargin": {"top": 12, "bottom": 36}}}}%%
# flowchart LR
#     IN["message +<br/>the app's questions"]
#
#     subgraph LLM["system-one-adapter<br/>calls an LLM"]
#         L["reasoning model,<br/>run once"]
#     end
#
#     subgraph JEV["Jev answers<br/>the same questions"]
#         direction TB
#         C["<b>Choice:</b> category"]
#         N["<b>Nouls:</b> seven yes-or-no<br/>questions"]
#         C ~~~ N
#     end
#
#     EVAL["<b>eval set</b><br/>ground truth, saved once"]
#     AGREE["<b>agreement()</b><br/>per question,<br/>in your code"]
#
#     IN -- "SystemOneAdapterClient" --> LLM
#     IN -- "TypeSafeClient" --> JEV
#     LLM --> EVAL
#     EVAL --> AGREE
#     JEV -- "answers +<br/>probabilities" --> AGREE
#     style LLM fill:none,stroke:#71717a,stroke-width:1.5px,stroke-dasharray: 6 4
# ```
#
# You end up with `eval_set.jsonl`, an eval set holding the reasoning model's answer to
# every question for every message, and `agreement()`, which scores Jev against that file.

# %% [markdown]
# ## Setup
#
# ```bash
# pip install 'system-one-adapter[openai]' ipython 'cooksafe>=0.3.0,<0.4.0'
# ```
#
# With uv, `uv run reasoning_model_eval_set.py` installs the dependencies for you.
#
# The page replays saved answers, so you can run it as published without an API key. To
# change a request, set `TYPESAFE_API_KEY` and `OPENAI_API_KEY`; in Colab, add them in the
# Secrets panel.
#
# The numbers below came from `jev-1.14.0` and `gpt-6.1-sol` on 2026-11-24.

# %%
import json
import os
import statistics
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

from cooksafe import JsonCache, make_playground_link
from IPython.display import Markdown, display
from system_one_adapter import SystemOneAdapterClient
from typesafe_sdk import Choice, Noul, NoulAnswer, NoulCriteria, TypeSafeClient

TYPESAFE_MODEL = "jev-1.14.0"  # the page's model; "jev-latest" runs the newest, live
LLM_MODEL = "gpt-6.1-sol"  # the reasoning model that writes the ground truth, at its default effort
YES = 0.5  # a Noul at or above this counts as yes, in the eval set and when scoring Jev
SURE_YES, SURE_NO = 0.7, 0.3  # route() acts on a Noul above or below these; between is unsure
# Dollars per million input and output tokens, from each provider's price list on 2026-11-24.
PRICES = {"gpt-6.1-sol": (2.00, 10.00), "jev-1.14.0": (0.042, 0.0)}
LLM_WORKERS = 4  # 216 OpenAI calls; each call's time is measured inside the call

# The keys this cookbook uses. In Colab, keys saved in the Secrets panel are copied in here.
KEYS = ["TYPESAFE_API_KEY", "OPENAI_API_KEY"]
try:
    from google.colab import userdata
except ImportError:  # not in Colab
    userdata = None
for key in KEYS:
    if userdata is not None and key not in os.environ:
        try:
            os.environ[key] = userdata.get(key)
        except (userdata.SecretNotFoundError, userdata.NotebookAccessError):
            pass  # not saved, or this notebook may not read it

jev = TypeSafeClient(
    api_key=os.environ.get("TYPESAFE_API_KEY", "cache-only"),  # keyless kernels replay the cache
    base_url=os.environ.get("TYPESAFE_ENDPOINT"),
    timeout=120.0,
)
# The adapter reads OPENAI_API_KEY itself, on the first call that misses the cache.
llm = SystemOneAdapterClient(
    provider="openai",
    structured_outputs=True,  # OpenAI's strict JSON-schema output
    llm_answer_mode="probabilities",  # a probability per option, like Jev's answers
    normalize_probabilities=True,  # rescale any distribution that doesn't sum to 1
    n_retry_malformed_structure=2,
)

EXAMPLES = (
    "https://raw.githubusercontent.com/typesafe-ai/typesafe-public-examples/pub-20261202-77144e/"
    "cookbooks/reasoning_model_eval_set"
)


def download(name: str) -> Path:
    """Fetch one of this cookbook's files from typesafe-public-examples unless it is on disk."""
    path = Path(name)
    if not path.exists():
        urllib.request.urlretrieve(f"{EXAMPLES}/{name}", path)
    return path


CACHE = Path("reasoning_model_eval_set_cache.json")
# True fills CACHE with the published answers, so the run makes no requests. To run
# live, set it to False and delete CACHE; a CACHE already on disk is never overwritten.
DOWNLOAD_CACHE = True
if DOWNLOAD_CACHE:
    download(CACHE.name)
json_cache = JsonCache(CACHE, indent=None)

# %% [markdown]
# ## Load the support messages
#
# The messages come from [Banking77](https://huggingface.co/datasets/PolyAI/banking77)
# (Casanueva et al., 2020, CC BY 4.0): short questions that customers sent a mobile bank.
# People labelled each one with one of 77 intents, the specific thing the customer wants,
# such as `card_arrival`. The support app in this cookbook sorts messages into seven
# categories of the bank's service, so we map 50 of the intents onto them in `CATEGORIES`.
# The other 27 span two categories or fall outside all seven, such as
# `card_payment_wrong_exchange_rate` and the currency-exchange intents, and are left out. We
# took four messages per intent from Banking77's test split, picked at random with a fixed
# seed, and saved them in `banking77_sample.jsonl`.
#
# The app also has to notice a message that fits none of the seven categories, so the file
# adds four messages from each of Banking77's four currency-exchange intents, such as
# `exchange_rate`, picked the same way. That makes 216 messages: 200 with a category and 16
# with none.
#
# Banking77 also has separate intents for messages that read almost the same, such as
# `card_arrival` and `card_delivery_estimate`, or `pending_transfer` and `failed_transfer`.
# Both intents in each pair map to the same category, so `category` can't tell them apart.
# The yes-or-no questions can, such as `still_pending` for a pending transfer against a
# failed one.

# %%
CATEGORIES = {
    "getting_a_card": [
        "activate_my_card", "card_arrival", "card_delivery_estimate",
        "get_disposable_virtual_card", "get_physical_card", "getting_spare_card",
        "getting_virtual_card", "order_physical_card",
    ],
    "card_problem": [
        "card_not_working", "compromised_card", "contactless_not_working",
        "lost_or_stolen_card", "pin_blocked", "virtual_card_not_working",
    ],
    "card_payment": [
        "Refund_not_showing_up", "card_payment_fee_charged", "card_payment_not_recognised",
        "declined_card_payment", "pending_card_payment", "request_refund",
        "reverted_card_payment?", "transaction_charged_twice",
    ],
    "transfer": [
        "beneficiary_not_allowed", "cancel_transfer", "declined_transfer", "failed_transfer",
        "pending_transfer", "transfer_fee_charged", "transfer_not_received_by_recipient",
        "transfer_timing",
    ],
    "top_up": [
        "automatic_top_up", "pending_top_up", "top_up_by_card_charge", "top_up_failed",
        "top_up_limits", "top_up_reverted", "topping_up_by_card",
    ],
    "cash_withdrawal": [
        "atm_support", "cash_withdrawal_charge", "cash_withdrawal_not_recognised",
        "declined_cash_withdrawal", "pending_cash_withdrawal", "wrong_amount_of_cash_received",
    ],
    "account_and_identity": [
        "edit_personal_details", "lost_or_stolen_phone", "passcode_forgotten",
        "terminate_account", "unable_to_verify_identity", "verify_my_identity",
        "why_verify_identity",
    ],
}
# Intents the app has no category for: their messages should fit no category.
OUTSIDE = ["exchange_charge", "exchange_rate", "exchange_via_app", "fiat_currency_support"]
CATEGORY_OF = {intent: cat for cat, intents in CATEGORIES.items() for intent in intents}

MESSAGES = [
    json.loads(line)
    for line in download("banking77_sample.jsonl").read_text(encoding="utf-8").splitlines()
]
for row in MESSAGES:
    row["category"] = CATEGORY_OF.get(row["intent"])  # None for the OUTSIDE intents

print(f"{len(MESSAGES)} messages")
for category, n in Counter(r["category"] or "(no category)" for r in MESSAGES).most_common():
    print(f"  {category:<22}{n:>4}")
print()
for row in MESSAGES[:3]:
    print(f"{row['id']}  [{row['intent']}]  {row['text']}")

# %% [markdown]
# ## Write the questions
#
# Each message goes to both models as `{"message": ...}`, and all eight questions about it
# go in one request. The [parallel questions](/cookbooks/parallel_questions) cookbook shows
# that this is cheaper and faster than asking them one at a time.
#
# - `category` is a `Choice` question over the seven categories. The app reads its top
#   option to pick which team gets the message.
# - `fits_a_category` is a `Noul` question asking whether any category fits. A `Choice`
#   question always picks an option, so this answer tells the app when to ignore `category`.
# - Six more `Noul` questions are inputs to `route()`, which decides what happens to the
#   message.
#
# We keep the decision in `route()`, so each question asks only about what a person could see
# in the message. In `route()`, a Noul at 0.7 or above counts as yes and one at 0.3 or below
# counts as no. Three questions flag money or a card at risk: `not_their_transaction`,
# `card_lost_or_stolen` and `money_lost`. When one of them comes back between 0.3 and 0.7,
# the message goes to `review`, so a person checks it before anything else happens.


# %%
def noul(instructions: str, yes: str, no: str) -> Noul:
    return Noul(instructions=instructions, criteria=NoulCriteria(true=yes, false=no))


QUESTIONS = {
    "category": Choice(
        instructions="Which part of the bank's service is `message` about?",
        criteria={
            "getting_a_card": "ordering, receiving or activating a new or replacement card, "
            "physical or virtual, and what it is for",
            "card_problem": "the card itself does not work, including its PIN and "
            "contactless, or it is lost, stolen or compromised",
            "card_payment": "a purchase made with the card: pending, declined, charged, "
            "reverted or refunded",
            "transfer": "money sent from the account to another account by bank transfer",
            "top_up": "adding money to the account",
            "cash_withdrawal": "taking cash out at an ATM",
            "account_and_identity": "verifying identity, the app passcode, personal details, "
            "or closing the account",
        },
    ),
    "money_lost": noul(
        "Does the customer say money left their account that should not have?",
        yes="they were charged twice, charged a fee they did not expect, charged for "
        "something they did not buy, or got less cash than they asked for",
        no="no money has wrongly left the account: they are waiting for something to go "
        "through, it was declined, or they are asking how something works",
    ),
    "still_pending": noul(
        "Is the customer waiting for a payment, transfer, top-up, refund or withdrawal to "
        "go through?",
        yes="they started one and say it has not finished, arrived or shown up yet",
        no="nothing they started is still in progress: it was declined, failed or reversed, "
        "or they ask in general how long things take",
    ),
    "fits_a_category": noul(
        "Is `message` about cards, card payments, bank transfers, top-ups, cash withdrawals, "
        "or the customer's account and identity checks?",
        yes="the message is about one of those parts of the bank's service",
        no="the message is about some other service the bank offers",
    ),
    "not_their_transaction": noul(
        "Does the customer say there is a transaction on their account that they did not "
        "make?",
        yes="they say a payment, withdrawal or charge on their account was not made by them",
        no="every transaction they mention is one they made, or they mention no transaction",
    ),
    "card_lost_or_stolen": noul(
        "Does the customer say their card is lost or stolen?",
        yes="they say their card is lost, missing or stolen",
        no="they still have their card, or the message is not about a card",
    ),
    "annoyed": noul(
        "Does the wording of `message` show the customer is annoyed?",
        yes="they complain, blame the bank, or show impatience, for example with repeated "
        "questions or exclamation marks",
        no="they ask or report calmly, even if something has gone wrong",
    ),
    "general_question": noul(
        "Is the customer asking a general question about how the bank works?",
        yes="the answer would be the same for any customer, such as how to do something in "
        "the app, fees, limits, delivery times, or why the bank asks for something",
        no="they ask about something that happened on their own account, such as a payment "
        "that failed or a card that has not arrived",
    ),
}


def state(message: str) -> dict:
    return {"message": message}


RISKS = ("not_their_transaction", "card_lost_or_stolen", "money_lost")


def route(answers: dict) -> str:
    """The app's decision, from the Noul answers. Every combination has an outcome."""
    if answers["not_their_transaction"] >= SURE_YES:
        return "fraud_team"
    if answers["card_lost_or_stolen"] >= SURE_YES:
        return "block_card"
    if answers["money_lost"] >= SURE_YES:
        return "agent_today"
    if any(answers[q] > SURE_NO for q in RISKS):
        return "review"  # a risk question came back unsure: a person checks it first
    if answers["fits_a_category"] < SURE_YES:
        return "agent_queue"  # no team's category fits, or it's unclear which does
    if answers["still_pending"] >= SURE_YES:
        return "status_update"
    if answers["general_question"] >= SURE_YES and answers["annoyed"] <= SURE_NO:
        return "help_article"
    return "agent_queue"


# %% [markdown]
# ## Answer them with a reasoning model
#
# We send each message and the questions to `gpt-6.1-sol` through the adapter with
# `ask_llm()`. Its `answers` have the same format as a Jev response, so one helper,
# `answers_of()`, reads both. The adapter also adds `input_tokens_total` and
# `output_tokens_total` to `usage`. Both include the tokens of any retry the adapter made
# after a reply that didn't match the answer format. The output count also includes the
# reasoning tokens, the ones the model spends working before it answers.


# %%
def as_json(questions: dict) -> str:
    return json.dumps(
        {k: q.model_dump(mode="json", exclude_none=True) for k, q in questions.items()},
        sort_keys=True,
    )


def answers_of(response) -> dict:
    """P(yes) for each Noul, and the option probabilities for each Choice."""
    return {
        qid: answer.noul if isinstance(answer, NoulAnswer) else answer.probabilities
        for qid, answer in sorted(response.answers.items())
    }


@json_cache
def ask_llm(message: str, questions_json: str, llm_model: str) -> dict:
    started = perf_counter()
    response = llm.system_one(state(message), json.loads(questions_json), model=llm_model)
    return {
        "answers": answers_of(response),
        "seconds": round(perf_counter() - started, 2),
        "input_tokens": response.usage.input_tokens_total,
        "output_tokens": response.usage.output_tokens_total,
    }


with ThreadPoolExecutor(max_workers=LLM_WORKERS) as pool:
    SOL = list(
        pool.map(
            lambda row: ask_llm(row["text"], as_json(QUESTIONS), llm_model=LLM_MODEL),
            MESSAGES,
        )
    )

example = SOL[0]["answers"]
print(MESSAGES[0]["text"])
for qid, value in example.items():
    if isinstance(value, dict):
        top = max(value, key=value.get)
        print(f"  {qid:<22}{top} ({value[top]:.2f})")
    else:
        print(f"  {qid:<22}{value:.2f}")

# %% [markdown]
# ## Check the reasoning model against the human labels
#
# Two questions have a human label: `category`, the category that each message's Banking77
# intent maps to, and `fits_a_category`, which is yes for every message except the
# currency-exchange ones. Before trusting the model on the six questions with no human
# label, check it on these two. The `category` check skips the messages that have no
# category.


# %%
def top_option(probabilities: dict) -> str:
    return max(probabilities, key=probabilities.get)


fits_right = sum(
    (sol["answers"]["fits_a_category"] >= YES) == (row["category"] is not None)
    for row, sol in zip(MESSAGES, SOL)
)
print(f"fits_a_category: {LLM_MODEL} matches the human label for {fits_right} of {len(MESSAGES)}")
for row, sol in zip(MESSAGES, SOL):
    if (sol["answers"]["fits_a_category"] >= YES) != (row["category"] is not None):
        print(f"  [{row['intent']}] {sol['answers']['fits_a_category']:.2f}  {row['text']}")

IN_CATEGORY = [(row, sol) for row, sol in zip(MESSAGES, SOL) if row["category"] is not None]
misses = [
    (row, top_option(sol["answers"]["category"]))
    for row, sol in IN_CATEGORY
    if top_option(sol["answers"]["category"]) != row["category"]
]
right = len(IN_CATEGORY) - len(misses)
print(f"\ncategory: {LLM_MODEL} matches the human label for {right} of {len(IN_CATEGORY)}")
for row, picked in misses:
    print(f"  [{row['intent']} -> {row['category']}] {LLM_MODEL}: {picked}\n    {row['text']}")

# %% [markdown]
# In the two `fits_a_category` misses, the human label is open to question: Banking77 files
# a message about a lost phone and one about cryptocurrency under intents we mapped to a
# category, and none of the seven categories clearly describes them. Some of the 13
# `category` misses also come from the label. "WHAT CAN I DO AFTER THE CARD MISSING" is
# labelled `activate_my_card`. Banking77 files the three PIN questions under
# `get_physical_card`, though the category criteria put the PIN in `card_problem`. Other
# messages don't point to any one category, such as "There is a fee on my account. Why?".
# The rest fit two categories under these criteria: a virtual card rejected at a merchant is
# both a card that doesn't work and a declined purchase, and where the criteria overlap like
# this, the eval set's answer is as unclear as the criteria are. So the reasoning model
# agrees with people closely enough to trust its answers on the six questions that have no
# human label.
#
# ## Save the eval set
#
# Each line of `eval_set.jsonl` holds a message, its human intent and category, and the
# reasoning model's answer to every question, stored twice: as probabilities, and as a
# label. The label is yes or no for a `Noul` (yes at 0.5 or above) and the top option for
# `category`. From here on, this file is the ground truth.


# %%
def labels_of(answers: dict) -> dict:
    return {
        qid: top_option(value) if isinstance(value, dict) else value >= YES
        for qid, value in answers.items()
    }


with open("eval_set.jsonl", "w", encoding="utf-8") as f:
    for row, sol in zip(MESSAGES, SOL):
        record = {
            "id": row["id"],
            "message": row["text"],
            "human_intent": row["intent"],
            "human_category": row["category"],
            "labels": labels_of(sol["answers"]),
            "probabilities": sol["answers"],
        }
        f.write(json.dumps(record) + "\n")

EVAL_SET = [json.loads(line) for line in Path("eval_set.jsonl").read_text().splitlines()]
yes_counts = Counter(
    qid for r in EVAL_SET for qid, label in r["labels"].items() if label is True
)
print(f"{len(EVAL_SET)} rows. Messages {LLM_MODEL} answered yes for:")
for qid in QUESTIONS:
    if qid != "category":
        print(f"  {qid:<22}{yes_counts[qid]:>4}")

# %% [markdown]
# ## Ask Jev the same questions
#
# Jev gets the same request through `ask_jev()`, which is `ask_llm()` with the Jev client in
# place of the adapter. The state, the questions and `answers_of()` don't change. We send
# Jev one message's request at a time, so each recorded time covers that request alone.


# %%
@json_cache
def ask_jev(message: str, questions_json: str, model: str) -> dict:
    started = perf_counter()
    response = jev.system_one(state(message), json.loads(questions_json), model=model)
    return {
        "answers": answers_of(response),
        "seconds": round(perf_counter() - started, 2),
        "input_tokens": response.usage.input_tokens,
        "output_tokens": 0,  # Jev bills input tokens only
    }


JEV = [ask_jev(r["message"], as_json(QUESTIONS), model=TYPESAFE_MODEL) for r in EVAL_SET]

# %% [markdown]
# ## Score Jev against the eval set
#
# We compare one run's answers with the eval set, question by question, in `agreement()`. For
# a `Noul`, Jev agrees when its P(yes) lands on the same side of 0.5 as the reasoning
# model's. For `category`, Jev agrees when its top option is the same, and the messages the
# eval set says fit no category are skipped. The table below shows each `Noul`'s agreement
# separately for the messages the reasoning model said yes to and the ones it said no to. The
# `route()` row counts the messages where `route()` reaches the same decision from both
# models' answers.


# %%
def agreement(answers: list[dict], eval_set: list[dict]) -> dict:
    """For each question: (eval-set yes rows matched, yes rows, no rows matched, no rows)."""
    result = {}
    for qid in answers[0]:
        cells = [0, 0, 0, 0]
        for mine, row in zip(answers, eval_set):
            truth = row["labels"][qid]
            if isinstance(truth, str):  # a Choice: compare the top option
                if row["labels"].get("fits_a_category") is False:
                    continue  # the eval set says no category fits, so it isn't scored
                cells[1] += 1
                cells[0] += top_option(mine[qid]) == truth
            else:
                cells[1 if truth else 3] += 1
                cells[0 if truth else 2] += (mine[qid] >= YES) == truth
        result[qid] = cells
    return result


def pct(matched: int, total: int) -> str:
    return f"{matched}/{total} ({matched / total:.0%})" if total else "-"


scores = agreement([j["answers"] for j in JEV], EVAL_SET)
routes = [
    (route(j["answers"]), route(r["probabilities"])) for j, r in zip(JEV, EVAL_SET)
]
rows = [
    "| question | agrees overall | when the eval set says yes | when it says no |",
    "|---|---:|---:|---:|",
]
for qid, (yes_hit, yes_n, no_hit, no_n) in scores.items():
    rows.append(
        f"| `{qid}` | {pct(yes_hit + no_hit, yes_n + no_n)} | "
        f"{pct(yes_hit, yes_n) if qid != 'category' else ''} | "
        f"{pct(no_hit, no_n) if qid != 'category' else ''} |"
    )
same_route = sum(a == b for a, b in routes)
rows.append(f"| `route()` | {pct(same_route, len(routes))} | | |")
display(Markdown("\n".join(rows)))

# %% [markdown]
# Jev picks the same category for 97% of the messages that have one, and agrees on 90% to
# 100% of the answers to each `Noul`. On the messages the eval set marks yes, it finds all 6
# lost or stolen cards and all 23 messages still pending, and 9 of the 10 transactions the
# customer didn't make. It finds 15 of the 18 messages that the eval set says fit no
# category. Of the messages the eval set marks yes, it misses 4 of 29 for `money_lost` and
# 20 of 97 for `general_question`, and agrees on only 7 of 13 for `annoyed`. Each `route()`
# decision depends on seven answers, and a probability that crosses 0.3 or 0.7 can change it.
# The two models' answers lead to the same decision for 175 of 216 messages.

# %%
outside = [(r, j) for r, j in zip(EVAL_SET, JEV) if r["human_category"] is None]
sure = [(r, j) for r, j in outside if max(j["answers"]["category"].values()) >= SURE_YES]
print(f"{len(sure)} of {len(outside)} currency-exchange messages put {SURE_YES} or more on one category")
for r, j in sure:
    top = top_option(j["answers"]["category"])
    print(f"  {top:<22}{j['answers']['category'][top]:.2f}  {r['message']}")
fits = [j["answers"]["fits_a_category"] for _, j in outside]
print(
    f"fits_a_category: {sum(p < SURE_NO for p in fits)} under {SURE_NO}, "
    f"the rest {min(p for p in fits if p >= SURE_NO):.2f} to {max(fits):.2f}"
)
print(f"routes: {dict(Counter(route(j['answers']) for _, j in outside))}")

# %% [markdown]
# On the 16 currency-exchange messages, Jev's `category` answer still puts 0.7 or more on one
# category for 8 of them, such as 0.94 on `account_and_identity` for "Can I change my
# currency from USD to EUR?". Its `fits_a_category` answer is under 0.3 for 7 of them, and
# between 0.3 and 0.63 for the other 9. All 16 are under 0.7, so the app sends them to
# `agent_queue` and never reads their `category`.

# %%
def per_row(results: list[dict], model: str) -> tuple[float, float]:
    """Median seconds per message, and mean dollars per message."""
    price_in, price_out = PRICES[model]
    dollars = [
        (r["input_tokens"] * price_in + r["output_tokens"] * price_out) / 1e6 for r in results
    ]
    return statistics.median(r["seconds"] for r in results), statistics.fmean(dollars)


rows = ["| model | seconds per message (median) | cost per message |", "|---|---:|---:|"]
for name, results in ((LLM_MODEL, SOL), (TYPESAFE_MODEL, JEV)):
    seconds, dollars = per_row(results, name)
    rows.append(f"| `{name}` | {seconds:.2f} | \\${dollars:.5f} |")
(sol_s, sol_d), (jev_s, jev_d) = per_row(SOL, LLM_MODEL), per_row(JEV, TYPESAFE_MODEL)
rows.append(f"\nJev: {sol_s / jev_s:.0f}x faster, {sol_d / jev_d:.0f}x cheaper per message")
display(Markdown("\n".join(rows)))

# %% [markdown]
# The reasoning model's requests ran four at a time, and each one was timed on its own.
#
# ## Read where Jev disagrees
#
# The table below shows one disagreement for each of four causes: an unclear question, a
# message that doesn't say enough, an eval-set answer that doesn't follow the criteria, and a
# Jev mistake.
#
# | message | question | reasoning model | Jev | what it shows |
# |---|---|---|---|---|
# | "What should I do if I see a payment I didn't make?" | `not_their_transaction` | 0.30 | 0.80 | the question doesn't say whether a "what if" counts |
# | "I need it delivered by Saturday." | `fits_a_category` | 0.85 | 0.07 | the message doesn't say what's being delivered; the reasoning model assumes a card |
# | "I want a refund because my package has been taking too long to arrive. How do I go about doing that?" | `annoyed` | 0.62 | 0.29 | the criteria say to judge the wording, which reads calm, so Jev's answer fits them better than the eval set's |
# | "I made this payment days ago so why hasn't it gone through yet?" | `category` | `card_payment` | `transfer` | Jev is wrong: the human label is `card_payment` too |
#
# The first disagreement suggests a change to the question: name the "what if" case in the
# criteria. No rewording fixes the second: give the model more state, such as the customer's
# open card orders, or let `route()` send it to a person. The third is a reason to read the
# eval set's answers on a subjective question, such as `annoyed`, before you trust them:
# there, the reasoning model can be the one that doesn't follow the criteria. On the human
# labels, Jev gets the category right for 186 of 200 messages and `fits_a_category` right
# for 202 of 216, compared with 187 and 214 for the reasoning model.

# %%
in_category = [(j, r) for j, r in zip(JEV, EVAL_SET) if r["human_category"] is not None]
jev_category = sum(
    top_option(j["answers"]["category"]) == r["human_category"] for j, r in in_category
)
jev_fits = sum(
    (j["answers"]["fits_a_category"] >= YES) == (r["human_category"] is not None)
    for j, r in zip(JEV, EVAL_SET)
)
print(f"against the human labels, jev gets category right for {jev_category} of {len(in_category)}")
print(f"and fits_a_category right for {jev_fits} of {len(EVAL_SET)}\n")
for qid in QUESTIONS:
    for row, j in zip(EVAL_SET, JEV):
        if qid == "category" and row["labels"]["fits_a_category"] is False:
            continue
        truth, mine = row["labels"][qid], j["answers"][qid]
        jev_label = top_option(mine) if isinstance(mine, dict) else mine >= YES
        if jev_label != truth:
            shown = f"{mine:.2f}" if not isinstance(mine, dict) else jev_label
            sol = row["probabilities"][qid]
            sol_shown = f"{sol:.2f}" if not isinstance(sol, dict) else truth
            message = " ".join(row["message"].split())
            print(f"{qid:<22} {LLM_MODEL} {sol_shown:<21} jev {shown:<21} {message}")

# %% [markdown]
# ## Find where Jev is unsure
#
# Split Jev's `Noul` answers into three ranges of P(yes) and check how often each range
# agrees with the eval set.

# %%
BANDS = [("below 0.3", 0.0, 0.3), ("0.3 to 0.7", 0.3, 0.7), ("0.7 and above", 0.7, 1.01)]
band_counts = {name: [0, 0] for name, _, _ in BANDS}
for row, j in zip(EVAL_SET, JEV):
    for qid, p in j["answers"].items():
        if isinstance(p, dict):
            continue
        for name, lo, hi in BANDS:
            if lo <= p < hi:
                band_counts[name][1] += 1
                band_counts[name][0] += (p >= YES) == row["labels"][qid]
rows = ["| Jev's P(yes) | Noul answers | agree with the eval set |", "|---|---:|---:|"]
for name, (hit, n) in band_counts.items():
    rows.append(f"| {name} | {n} | {pct(hit, n)} |")
display(Markdown("\n".join(rows)))

# %% [markdown]
# 1,412 of Jev's 1,512 Noul answers are below 0.3 or at 0.7 and above, and both groups agree
# with the eval set 98% of the time. The 100 between 0.3 and 0.7 agree 68% of the time. That
# band is why the app sends a message to `review` when a risk question lands in it. In your
# app, a message where Jev answers between 0.3 and 0.7 can go to the reasoning model
# instead. The adapter takes the same questions, so you change only the client for those
# messages. The [SDE cascade](/cookbooks/sde_cascade) cookbook does the same for structured
# data extraction, sending a field to a reasoning model only when Jev's check on it fails.
#
# ## Open it in the playground
#
# The link opens "What should I do if I see a payment I didn't make?" with the eight
# questions, so you can try a criterion that names the "what if" case.

# %%
PLAYGROUND_ID = "test-1086"  # "What should I do if I see a payment I didn't make?"
message = next(r["message"] for r in EVAL_SET if r["id"] == PLAYGROUND_ID)
playground_link = make_playground_link(state(message), QUESTIONS)
display(Markdown(f"🔗 [Open in the TypeSafe playground]({playground_link})"))
