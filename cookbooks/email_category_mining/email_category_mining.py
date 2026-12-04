# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "typesafe-sdk>=0.7.0",
#   "openai>=2.0.0",
#   "matplotlib",
#   "ipython",
#   "cooksafe>=0.3.0,<0.4.0",
# ]
# ///

# %% [markdown]
# # Email category discovery
#
# A shared support mailbox holds a few thousand emails with no labels, and each new email
# needs to reach the right team. First you need a list of categories, and the
# right list depends on the mailbox. Some topics are common, some are rare, and some are
# about things only your company has.
#
# An LLM can read some of your mail and make an initial list of categories.
# Here it read 80 emails and wrote 15 categories that look sensible.
# But when Jev sorted 500 emails into them, two categories were too broad, holding 18% and
# 17% of the mail, and one was nearly empty at 0.4%. Another 6% of the emails had no clear
# category, so a person would have to check each one before it could be routed to a team.
#
# In this cookbook the LLM writes the categories and Jev sorts a sample of the mail into
# them. Your code then counts how many emails land in each category and scores the list:
# the percentage of the sample that Jev places clearly in a category that is neither too
# broad nor nearly empty. Your code sends the problems it finds back to the LLM for a
# revision, and keeps the revision only if the score goes up:
#
# ```mermaid
#   %%{init: {"fontFamily": "Inter, sans-serif", "flowchart": {"rankSpacing": 35, "wrappingWidth": 300, "subGraphTitleMargin": {"top": 12, "bottom": 36}}}}%%
# flowchart LR
#     llm["<b>LLM</b><br/>reads the brief and<br/>sample emails, writes or<br/>revises the categories"]
#
#     subgraph JEV["Jev sorts every<br/>sample email"]
#         direction TB
#         choice["<b>Choice:</b> which<br/>category is it about?"]
#         fits["<b>Noul:</b> does one of<br/>the categories cover it?"]
#         %% Invisible link stacks the two; they are answered in parallel.
#         choice ~~~ fits
#     end
#
#     check["<b>your code</b><br/>scores the list, keeps it<br/>only if the score goes up"]
#     left{"<b>does the kept<br/>list still have<br/>problems?</b>"}
#     done["final categories"]
#
#     llm -- "categories:<br/>names + definitions" --> JEV
#     JEV --> check --> left
#     left -- "no" --> done
#     left -- "yes: problems,<br/>how full each category is,<br/>example emails" --> llm
# ```
#
# Over six rounds the score rose from 59 to 98. On 250 emails held back as new mail, the
# first list sent 16 to a person and the final list sent 7. Once the list is settled, routing
# needs no LLM. Jev sorted the 250 new emails in 13 requests and 8.1 seconds of request time.
# Sending the same emails to an LLM, one call per email, took 500.5 seconds of request time.
# Each email also records the team it was written for, which the loop never sees. Jev matched
# that team on 86.4% of the new emails, and the LLM on 87.6%.
#
# You end up with a category list written for your mailbox and a `route()` function that
# sends each new email to a team, or to a person when Jev isn't sure.

# %% [markdown]
# ## Setup
#
# ```bash
# pip install openai matplotlib ipython 'cooksafe>=0.3.0,<0.4.0'
# ```
#
# With uv, `uv run email_category_mining.py` installs the dependencies for you.
#
# The code downloads the published answers into `email_category_mining_cache.json`, so it
# runs as published without an API key. To run live, set `DOWNLOAD_CACHE = False` and
# delete that file. A live run asks the LLM again, so its categories and numbers will
# differ from the ones below. A live run, or any request you change, misses the cache and
# needs `TYPESAFE_API_KEY` for Jev and `OPENAI_API_KEY` for the LLM. In Colab, add them in
# the Secrets panel.
#
# Numbers below came from `jev-1.14.0`, `gpt-6.1-sol` and `gpt-6-luna` on 2026-11-18.

# %%
import hashlib
import json
import os
import random
import re
import textwrap
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
from cooksafe import JsonCache, make_playground_link
from IPython.display import Markdown, display
from typesafe_sdk import Choice, Noul, NoulCriteria, TypeSafeClient

TYPESAFE_MODEL = "jev-1.14.0"  # the page's model; "jev-latest" runs the newest, live
PROPOSER = "gpt-6.1-sol"  # the LLM that writes and revises the categories, one call a round
LLM_BASELINE = "gpt-6-luna"  # one call per new email, to compare with Jev in step 5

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

# %%
EXAMPLES = (
    "https://raw.githubusercontent.com/typesafe-ai/typesafe-public-examples/pub-20261126-3b33a9/"
    "cookbooks/email_category_mining"
)


def download(name: str) -> Path:
    """Fetch one of this cookbook's files from typesafe-public-examples unless it is on disk."""
    path = Path(name)
    if not path.exists():
        urllib.request.urlretrieve(f"{EXAMPLES}/{name}", path)
    return path


CACHE = Path("email_category_mining_cache.json")
# True fills CACHE with the published answers, so the run makes no requests. To run
# live, set it to False and delete CACHE; a CACHE already on disk is never overwritten.
DOWNLOAD_CACHE = True
if DOWNLOAD_CACHE:
    download(CACHE.name)
json_cache = JsonCache(CACHE)

# %% [markdown]
# ## Step 1: describe the mailbox
#
# The brief is what you know about the mailbox before you read any of it. It names the shop
# and what you want the categories for, and gives no hints about what they should be.
#
# The same cell holds everything else you would change for your own mailbox: the questions
# Jev answers, the LLM's instructions, the limits the code checks each round against, and
# the map from category to team.

# %%
MAILBOX_FILE = "acme_store_emails.json"
# What you know about the mailbox before reading it. No category hints.
BRIEF = (
    "Shared support inbox for Acme Store, an online shop for furniture, home "
    "goods and garden equipment. I want to know what people write to us about, so each "
    "email can go to the right team."
)

MAX_CATEGORIES = 15  # the LLM may return fewer
LOOP_SAMPLE = 500  # emails Jev sorts each round
FIRST_LOOK = 80  # emails the LLM reads before writing the first list
EXAMPLES_PER_FLAG = 4  # emails the LLM sees for each problem the check flags
PER_REQUEST = 20  # emails per Jev request; each email gets its own two questions
MAX_ROUNDS = 8

# Limits the code checks each round's answers against.
EMPTY_BELOW = 0.01  # a category holding under 1% of the sample is nearly empty
OVERFULL_ABOVE = 0.15  # a category holding over 15% is too broad
FITS_NO_BELOW = 0.3  # "fits any category" below this means the email fits nothing
FITS_YES_ABOVE = 0.7  # ... above this means it clearly fits
UNSURE_BELOW = 0.5  # top category probability below this means Jev is torn
NEEDS_PERSON_MAX = 0.03  # flag when over 3% of the sample would go to a person
OVERLAP_MAX = 0.02  # flag a pair of categories Jev is undecided about, for over 2%


# Each question carries its own email. The Choice's options carry the definitions; the Noul
# refers to the same list, which the state holds once as `categories`.
def category_question(email: str, categories: dict[str, str]) -> Choice:
    return Choice(
        instructions=f"Which category is this email about?\n\n{email}",
        criteria=categories,
    )


FITS_CRITERIA = NoulCriteria(
    true="One of the categories in `categories` covers what the email asks or reports",
    false="What the email asks or reports falls outside every category in `categories`",
)


def fits_question(email: str) -> Noul:
    return Noul(
        instructions=f"Does one of the categories in `categories` cover this email?\n\n{email}",
        criteria=FITS_CRITERIA,
    )


PROPOSAL_SCHEMA = {
    "type": "object",
    "properties": {
        "categories": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "definition": {"type": "string"},
                },
                "required": ["name", "definition"],
                "additionalProperties": False,
            },
        },
        "changes": {"type": "string"},
    },
    "required": ["categories", "changes"],
    "additionalProperties": False,
}

PROPOSER_TASK = f"""You design the categories for sorting a support mailbox.

What the mailbox owner told you:
{BRIEF}

A fast classifier will sort every email into exactly one of your categories, reading only
the category names and definitions you write. Write at most {MAX_CATEGORIES} categories.

- `name`: short snake_case words that say what the emails are about, such as
  `password_reset`. No numbering, no "other" or "misc" category: emails that fit nothing are
  caught separately.
- `definition`: one sentence saying which emails belong, written so a person could sort an
  email by it. Where two categories could be confused, say what separates them.
- Categories should not overlap, and each should hold a useful share of the mail: big enough
  to matter, narrow enough that one team could handle it.
- `changes`: one or two sentences on what you changed and why. On the first list, say how you
  chose the categories."""

# Written by hand after reading the final categories in step 3. A category with no team
# keeps its name.
TEAMS = {
    "delivery_status": "deliveries",
    "delivery_delays": "deliveries",
    "delivery_arrangements": "deliveries",
    "returns_cancellations": "returns",
    "refund_status": "returns",
    "wrong_or_missing_items": "returns",
    "damaged_faulty_recalled_items": "product care",  # damage, faults, warranty and recalls
    "product_information": "product help",
    "assembly_help_and_booking": "product help",
    "payments_invoices_security": "billing",
    "membership_management": "billing",
    "discounts_rewards": "billing",
    "account_privacy_preferences": "accounts and privacy",
    "service_feedback": "customer care",
    "supplier_offers": "partnerships",
}
PERSON = "a person"

# %% [markdown]
# The mailbox is synthetic: an LLM wrote every email, following a plan modelled on a real
# mailbox. A few topics are common, and many rare topics are easy to miss when you read a
# sample. About a quarter of the mail is about things only this shop has: the Acme Plus
# membership, the Ember heater recall, parcel lockers, the assembly service and more. A
# brief can't predict those, so the categories have to come from the emails.
#
# Each email also records the team and the topic it was written for, in its `domain` and
# `topic` fields. These are hidden labels: the loop never sees them, and they are used
# only to check the result.
#
# The loop works on a random sample of 500 emails from the mailbox, with a fixed seed so
# the sample is the same on every run. Another 250 emails are held back as new mail.


# %%
@json_cache
def load_mailbox(file: str, sha256: str, loop_sample: int, seed: int) -> dict:
    """Read the emails and pick the seeded loop sample; cached, so the sample stays fixed.

    `sha256` is the file's hash, so a changed file misses the cache instead of replaying.
    """
    emails = json.loads(download(file).read_text(encoding="utf-8"))
    mailbox = [e for e in emails if e["set"] == "mailbox"]
    sample = random.Random(seed).sample(range(len(mailbox)), loop_sample)
    return {
        "mailbox": mailbox,
        "new": [e for e in emails if e["set"] == "new"],
        "sample": sorted(sample),
    }


def as_text(email: dict) -> str:
    if not email["subject"]:
        return email["body"]
    return f"Subject: {email['subject']}\n\n{email['body']}"


DATA = load_mailbox(
    MAILBOX_FILE,
    hashlib.sha256(download(MAILBOX_FILE).read_bytes()).hexdigest(),
    LOOP_SAMPLE,
    seed=1,
)
MAILBOX, NEW = DATA["mailbox"], DATA["new"]
SAMPLE = [MAILBOX[i] for i in DATA["sample"]]
emails_by_id = {e["id"]: e for e in MAILBOX}
print(f"{len(MAILBOX):,} emails in the mailbox, {len(SAMPLE)} in the loop sample, "
      f"{len(NEW)} held back as new mail")
print("\n" + as_text(SAMPLE[0]))

# %% [markdown]
# ## Step 2: propose a list of categories with an LLM
#
# The LLM reads the brief and 80 random emails from the sample, and writes up to 15
# categories, each a snake_case name and a one-sentence definition. The definitions matter
# as much as the names, because they become the criteria Jev sorts by. The LLM's reply
# follows the JSON schema in `PROPOSAL_SCHEMA`, so we read the list straight out of it.


# %%
def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


@json_cache
def propose(prompt: str, schema: str, model: str) -> dict:
    """One proposer call. Every number in `prompt` is rounded so a replay hits the cache."""
    from openai import OpenAI

    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY", "cache-only"))
    started = perf_counter()
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "categories", "strict": True, "schema": json.loads(schema)},
        },
    )
    return {
        "proposal": json.loads(response.choices[0].message.content),
        "seconds": round(perf_counter() - started, 3),
        "input_tokens": response.usage.prompt_tokens,
        "output_tokens": response.usage.completion_tokens,
    }


def first_prompt(emails: list[dict]) -> str:
    if not emails:
        return f"{PROPOSER_TASK}\n\nYou have not seen any emails yet. Start from the brief."
    shown = "\n\n---\n\n".join(as_text(e) for e in emails)
    return f"{PROPOSER_TASK}\n\nA random sample of {len(emails)} emails:\n\n{shown}"


def to_categories(proposal: dict) -> dict[str, str]:
    categories = {}
    for c in proposal["categories"][:MAX_CATEGORIES]:
        name = slug(c["name"])
        if name and name not in categories:
            categories[name] = c["definition"].strip()
    return categories


def wrap(text: str, indent: str = "    ") -> str:
    return textwrap.fill(text, 92, initial_indent=indent, subsequent_indent=indent)


first_look = random.Random(2).sample(SAMPLE, FIRST_LOOK)
result = propose(first_prompt(first_look), json.dumps(PROPOSAL_SCHEMA), model=PROPOSER)
print(wrap(result["proposal"]["changes"], indent=""))
for name, definition in to_categories(result["proposal"]).items():
    print(f"\n{name}\n{wrap(definition)}")

# %% [markdown]
# The list covers the common topics. It also has two categories for things only this shop
# has, `acme_plus_membership` and `parcel_collection`. The brief mentions neither, so they
# came from the emails.
#
# ## Step 3: check and refine the list
#
# ### Sort the sample with Jev
#
# To see how the whole sample spreads across the list, Jev sorts all 500 emails into it. Each
# email gets its own two questions, with the email in their instructions, so although a
# request sorts 20 emails, no question has to find its email among the other 19. The
# categories are the same for every email, so the state holds them once, as `categories`. The
# two questions are:
#
# - A `Choice` question over the categories, with each definition as that option's
#   criterion. The top option is the email's category, and its probability shows how sure
#   Jev is.
# - A `Noul` question asking whether one of the categories covers the email. A Choice
#   question has no "none of these" answer, so this question catches the emails that fit no
#   category.
#   This is the [companion Noul](/patterns/companion-noul) pattern, which the
#   [Line-by-line Search](/cookbooks/semantic_find) cookbook also uses.
#
# Sorting the 500-email sample once takes 25 requests. Raise `PER_REQUEST` for short emails
# and lower it for long ones, so each request stays within Jev's [context
# length](/models#context-length). The [Parallel questions](/cookbooks/parallel_questions)
# cookbook measures what batching questions into one request saves.


# %%
def as_json(questions: dict) -> str:
    return json.dumps(
        {k: q.model_dump(mode="json", exclude_none=True) for k, q in questions.items()}
    )


def from_json(questions: str) -> dict:
    kinds = {"choice": Choice, "noul": Noul}
    return {k: kinds[q["type"]].model_validate(q) for k, q in json.loads(questions).items()}


@json_cache
def _system_one(state: str, questions: str, model: str) -> dict:
    client = TypeSafeClient(
        api_key=os.environ.get("TYPESAFE_API_KEY", "cache-only"),  # keyless replays the cache
        base_url=os.environ.get("TYPESAFE_ENDPOINT"),
        timeout=120.0,
    )
    started = perf_counter()
    response = client.system_one(
        state=json.loads(state), questions=from_json(questions), model=model
    )
    return {
        "answers": response.model_dump(mode="json", exclude={"model"})["answers"],
        "seconds": round(perf_counter() - started, 3),
        "input_tokens": response.usage.input_tokens or 0,
        "output_tokens": response.usage.output_tokens or 0,
    }


def batch_request(emails: list[dict], categories: dict[str, str]) -> tuple[dict, dict]:
    """One request: the categories once in the state, two questions per email."""
    state = {"categories": categories}
    questions = {}
    for i, email in enumerate(emails):
        questions[f"email_{i}_category"] = category_question(as_text(email), categories)
        questions[f"email_{i}_fits"] = fits_question(as_text(email))
    return state, questions


def sort_emails(emails: list[dict], categories: dict[str, str]) -> tuple[list[dict], dict]:
    """Sort every email; returns one answer per email and the request totals."""
    batches = [emails[i : i + PER_REQUEST] for i in range(0, len(emails), PER_REQUEST)]

    def run(batch: list[dict]) -> dict:
        state, questions = batch_request(batch, categories)
        return _system_one(json.dumps(state), as_json(questions), model=TYPESAFE_MODEL)

    # 25 requests for the sample, 120 for the whole mailbox; four at a time
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(run, batches))
    answers = []
    for batch, result in zip(batches, results):
        for i, email in enumerate(batch):
            probabilities = result["answers"][f"email_{i}_category"]["probabilities"]
            ranked = sorted(probabilities.items(), key=lambda kv: -kv[1])
            answers.append({
                "id": email["id"],
                "category": ranked[0][0],
                "top": ranked[0][1],
                "runner_up": ranked[1][0] if len(ranked) > 1 else None,
                "fits": result["answers"][f"email_{i}_fits"]["noul"],
            })
    totals = {
        "requests": len(results),
        "seconds": sum(r["seconds"] for r in results),
        "input_tokens": sum(r["input_tokens"] for r in results),
    }
    return answers, totals


# %% [markdown]
# ### Count each category's emails and score the list
#
# When Jev isn't sure any category covers an email, or isn't sure which category it belongs
# to, the email needs a person to check it before it is routed. We count the answers and
# flag four problems:
#
# - **too broad:** a category holds over 15% of the sample, so it mixes different kinds of
#   email.
# - **nearly empty:** a category holds under 1%.
# - **needs a person:** over 3% of the sample would go to a person.
# - **overlap:** for over 2% of the sample, Jev's top two options are the same pair of
#   categories, and Jev isn't sure which of the two the email belongs to.
#
# The score is the percentage of the sample that can go straight to a category with no
# problem: the email doesn't need a person, and its category is neither too broad nor
# nearly empty.


# %%
def needs_person(answer: dict) -> bool:
    """The routing rule: no clear fit, or torn between categories, goes to a person."""
    return answer["fits"] < FITS_YES_ABOVE or answer["top"] < UNSURE_BELOW


def check(answers: list[dict], categories: dict[str, str]) -> dict:
    """Shares per category and the problems the LLM should fix."""
    n = len(answers)
    to_person = [a for a in answers if needs_person(a)]
    fits_nothing = [a for a in answers if a["fits"] < FITS_NO_BELOW]
    placed = [a for a in answers if a["fits"] >= FITS_NO_BELOW]
    shares = Counter(a["category"] for a in placed)
    torn = Counter(
        tuple(sorted((a["category"], a["runner_up"])))
        for a in placed
        if a["top"] < UNSURE_BELOW and a["runner_up"]
    )
    flags = []
    for name in categories:
        share = shares[name] / n
        if share < EMPTY_BELOW:
            flags.append({"kind": "empty", "categories": [name], "share": share})
        elif share > OVERFULL_ABOVE:
            flags.append({"kind": "overfull", "categories": [name], "share": share})
    if len(to_person) / n > NEEDS_PERSON_MAX:
        flags.append({"kind": "needs_person", "categories": [], "share": len(to_person) / n})
    for pair, count in torn.most_common():
        if count / n > OVERLAP_MAX:
            flags.append({"kind": "overlap", "categories": list(pair), "share": count / n})
    # The score: share of the sample that goes straight to a category with no problem.
    problem_categories = {f["categories"][0] for f in flags if f["kind"] in ("empty", "overfull")}
    clean = [a for a in answers if not needs_person(a) and a["category"] not in problem_categories]
    return {
        "score": round(100 * len(clean) / n),
        "shares": {name: shares[name] / n for name in categories},
        "fits_nothing": len(fits_nothing) / n,
        "unsure": sum(1 for a in placed if a["top"] < UNSURE_BELOW) / n,
        "needs_person": len(to_person) / n,
        "flags": flags,
    }


FLAG_TEXT = {
    "empty": "`{0}` holds only {share} of the sample: nearly nothing belongs there.",
    "overfull": "`{0}` holds {share} of the sample: too broad, it mixes kinds of email.",
    "needs_person": "{share} of the sample has no category that clearly covers it, so it "
    "would go to a person instead of a team.",
    "overlap": "{share} of the sample is torn between `{0}` and `{1}`: they overlap.",
}


def describe(flag: dict) -> str:
    return FLAG_TEXT[flag["kind"]].format(*flag["categories"], share=f"{flag['share']:.0%}")


# %% [markdown]
# ### Ask the LLM for a revision
#
# The LLM gets its current list, each category's share of the sample, the score, and every
# problem, each with a few emails that show it. It returns the full revised list. If an
# earlier revision of the same list was turned down, the prompt says what that revision
# changed and what it scored, so the LLM tries something else.


# %%
def flag_examples(flag: dict, answers: list[dict], emails: dict, round_no: int) -> list[str]:
    """A few emails that show the problem. An empty category has none to show."""
    if flag["kind"] == "overfull":
        pool = [a for a in answers if a["category"] == flag["categories"][0]]
    elif flag["kind"] == "needs_person":  # the worst fits teach the most
        worst = sorted((a for a in answers if needs_person(a)), key=lambda a: a["fits"])
        return [as_text(emails[a["id"]]) for a in worst[: EXAMPLES_PER_FLAG * 3]]
    elif flag["kind"] == "overlap":
        pair = set(flag["categories"])
        pool = [
            a for a in answers
            if a["top"] < UNSURE_BELOW and {a["category"], a["runner_up"]} == pair
        ]
    else:
        return []
    picked = random.Random(round_no).sample(pool, min(EXAMPLES_PER_FLAG, len(pool)))
    return [as_text(emails[a["id"]]) for a in picked]


def revise_prompt(
    categories: dict[str, str], report: dict, examples: list[tuple], turned_down: list[dict]
) -> str:
    current = "\n".join(f"- {name}: {definition}" for name, definition in categories.items())
    shares = "\n".join(
        f"- {name}: {share:.0%}" for name, share in
        sorted(report["shares"].items(), key=lambda kv: -kv[1])
    )
    problems = []
    for flag, shown in examples:
        block = describe(flag)
        if shown:
            block += " Emails that show it:\n\n" + "\n\n---\n\n".join(shown)
        problems.append(block)
    return (
        f"{PROPOSER_TASK}\n\nYour current categories:\n{current}\n\n"
        f"The classifier sorted {LOOP_SAMPLE} emails. Share of the sample in each category:\n"
        f"{shares}\n- fits nothing: {report['fits_nothing']:.0%}\n"
        f"- no clear category, would go to a person: {report['needs_person']:.0%}\n"
        f"Score: {report['score']} of 100 emails route themselves to a category with no "
        "problem.\n\n"
        "Problems found:\n\n" + "\n\n=====\n\n".join(problems) + "\n\n"
        + tried(turned_down)
        + "Return the full revised list. Keep what works; fix the problems."
    )


def tried(turned_down: list[dict]) -> str:
    """Revisions of this list that scored no higher, so the LLM tries something else."""
    if not turned_down:
        return ""
    lines = [
        f"- {t['changes']} Result: score {t['score']} with {t['problems']} problems."
        for t in turned_down
    ]
    return (
        "Revisions of this list already tried and turned down, because their score was not "
        "higher:\n" + "\n".join(lines) + "\n\n"
    )


def better(new: dict, old: dict) -> bool:
    """Keep a revision only if it raises the score."""
    return new["score"] > old["score"]


# %% [markdown]
# ### Run the loop
#
# For each round, Jev sorts the sample into the newest list, and we check and score it. A
# revision replaces the kept list only if it scores higher. A tie is turned down even when it
# has no problems, and the next round starts again from the kept list. The next prompt lists
# the revisions that were turned down, so the LLM tries something else. The loop stops when
# the kept list has no problems, or after `MAX_ROUNDS` rounds.

# %%
history = []  # every list Jev sorted, kept or not
kept = None  # the best list so far: its categories, answers and report
turned_down: list[dict] = []  # revisions of the kept list that scored no higher

for round_no in range(1, MAX_ROUNDS + 1):
    categories = to_categories(result["proposal"])
    answers, totals = sort_emails(SAMPLE, categories)
    report = check(answers, categories)
    keep = kept is None or better(report, kept["report"])
    history.append({
        "round": round_no,
        "categories": categories,
        "changes": result["proposal"]["changes"],
        "report": report,
        "totals": totals,
        "kept": keep,
        "answers": answers,
    })
    if keep:
        verdict = "kept"
    else:
        left = len(kept["report"]["flags"])
        verdict = (f"turned down; round {kept['round']} stays, {left} "
                   f"problem{'' if left == 1 else 's'} left")
    problems = len(report["flags"])
    print(f"round {round_no}: {len(categories)} categories, score {report['score']}, "
          f"{problems} problem{'' if problems == 1 else 's'} -> {verdict}")
    print(f"  Jev: {totals['requests']} requests, {totals['seconds']:.1f} s of request time; "
          f"needs a person: {report['needs_person']:.1%}")
    print(wrap(f"LLM: {result['proposal']['changes']}", indent="  "))
    for flag in report["flags"]:
        print(wrap(f"problem: {describe(flag)}", indent="  "))
    print()
    if keep:
        kept = {"round": round_no, "categories": categories, "answers": answers, "report": report}
        turned_down = []
    else:
        turned_down.append({
            "changes": result["proposal"]["changes"],
            "problems": len(report["flags"]),
            "score": report["score"],
        })
    if not kept["report"]["flags"] or round_no == MAX_ROUNDS:
        break
    examples = [
        (f, flag_examples(f, kept["answers"], emails_by_id, round_no))
        for f in kept["report"]["flags"]
    ]
    result = propose(
        revise_prompt(kept["categories"], kept["report"], examples, turned_down),
        json.dumps(PROPOSAL_SCHEMA),
        model=PROPOSER,
    )

FINAL = kept["categories"]

# %%
CHART_PALETTES = {
    "light": {
        "surface": "#ffffff", "ink": "#0b0b0b", "ink2": "#52514e", "muted": "#898781",
        "grid": "#e1e0d9", "axis": "#c3c2b7", "blue": "#2a78d6", "orange": "#eb6834",
    },
    "dark": {
        "surface": "#0d0a0f", "ink": "#fafafa", "ink2": "#d4d4d8", "muted": "#a1a1aa",
        "grid": "#2e2e33", "axis": "#52525b", "blue": "#5b9be8", "orange": "#f08050",
    },
}
PROBLEM_NAMES = {
    "overfull": "too broad", "empty": "nearly empty",
    "needs_person": "needs a person", "overlap": "overlap",
}


def style(ax, p: dict) -> None:
    ax.set_facecolor(p["surface"])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(p["axis"])
    ax.tick_params(colors=p["muted"], labelcolor=p["ink2"], labelsize=8.5)


def problem_label(report: dict) -> str:
    kinds = Counter(f["kind"] for f in report["flags"] if f["kind"] != "needs_person")
    lines = [f"{n} {PROBLEM_NAMES[kind]}" for kind, n in kinds.items()]
    if report["needs_person"] > NEEDS_PERSON_MAX:
        lines.append(f"{report['needs_person']:.0%} need a person")
    return "\n".join(lines) or "no problems"


def draw_loop(p: dict):
    """Score per round: kept lists filled, turned-down lists hollow, problems under each."""
    fig, ax = plt.subplots(figsize=(8, 4.4), facecolor=p["surface"])
    style(ax, p)
    ax.grid(axis="y", color=p["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    rounds = [h["round"] for h in history]
    best, top = [], 0
    for h in history:
        top = h["report"]["score"] if h["kept"] else top
        best.append(top)
    ax.step(rounds, best, where="post", color=p["blue"], linewidth=1.5, zorder=2)
    for kept_round, marker in ((True, "kept"), (False, "turned down")):
        xs = [h["round"] for h in history if h["kept"] == kept_round]
        ys = [h["report"]["score"] for h in history if h["kept"] == kept_round]
        ax.scatter(
            xs, ys, s=70, zorder=3, label=marker, linewidth=1.8,
            color=p["blue"] if kept_round else p["surface"],
            edgecolor=p["blue"] if kept_round else p["orange"],
        )
    for h in history:
        ax.annotate(f"{h['report']['score']}", (h["round"], h["report"]["score"]),
                    textcoords="offset points", xytext=(0, 9), ha="center",
                    color=p["ink"], fontsize=9)
    ax.set_xticks(rounds, [f"round {h['round']}\n{problem_label(h['report'])}"
                           for h in history])
    ax.set_xlim(0.4, len(history) + 0.6)
    ax.set_ylim(50, 105)
    ax.set_ylabel("score: % of the sample that goes straight\nto a category with no problem",
                  color=p["ink2"], fontsize=9)
    ax.set_title("The score of each round's list, and whether the loop kept it",
                 loc="left", color=p["ink"], fontsize=10.5)
    ax.legend(frameon=False, labelcolor=p["ink2"], fontsize=8.5, loc="lower right")
    fig.tight_layout()
    return fig


def draw_buckets(p: dict):
    """Each category's share of the sample, round 1 against the final list."""
    final = next(h for h in reversed(history) if h["kept"])
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.4), facecolor=p["surface"], sharex=True)
    for ax, h in zip(axes, (history[0], final)):
        style(ax, p)
        flagged = {f["categories"][0] for f in h["report"]["flags"]
                   if f["kind"] in ("empty", "overfull")}
        rows = sorted(h["report"]["shares"].items(), key=lambda kv: (kv[1], kv[0]))
        bars = ax.barh(
            [name for name, _ in rows], [100 * share for _, share in rows], height=0.7,
            color=[p["orange"] if name in flagged else p["blue"] for name, _ in rows],
        )
        ax.bar_label(bars, labels=[f"{100 * share:.1f}%" for _, share in rows],
                     padding=3, color=p["ink2"], fontsize=7.5)
        for limit in (100 * EMPTY_BELOW, 100 * OVERFULL_ABOVE):
            ax.axvline(limit, color=p["muted"], linestyle="--", linewidth=1)
        ax.tick_params(axis="y", labelsize=8)
        ax.set_xlabel("% of the sample", color=p["ink2"], fontsize=9)
        ax.set_title("round 1 list" if h is history[0] else "final list",
                     loc="left", color=p["ink"], fontsize=10)
    axes[0].set_xlim(0, 21)
    fig.suptitle("Each category's share of the sample, in the round 1 list and the final list",
                 x=0.01, ha="left", color=p["ink"], fontsize=10.5)
    fig.text(0.01, 0.01, f"orange: too broad or nearly empty   dashed lines: the "
             f"{EMPTY_BELOW:.0%} and {OVERFULL_ABOVE:.0%} limits",
             color=p["ink2"], fontsize=8.5)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return fig


# The docs build sets COOKSAFE_RENDER and also draws a dark copy.
for draw in (draw_loop, draw_buckets):
    for theme in ("light", "dark") if os.environ.get("COOKSAFE_RENDER") else ("light",):
        fig = draw(CHART_PALETTES[theme])
        display(fig, metadata={"theme": theme})
        plt.close(fig)

# %% [markdown]
# Round 1 scored 59. `delivery_tracking` (18%) and `damaged_wrong_faulty_items` (17%) were
# too broad, `trade_orders` held 0.4%, and 6% of the sample needed a person. Round 2 split
# both broad categories in two, dropped `trade_orders`, and added
# `account_privacy_preferences`, `assembly_help_and_booking` and `job_opportunities`. It
# also widened `payments_invoices_security` to cover suspicious messages. The score rose
# to 97 with one problem left: `job_opportunities` held 0.4%. The output above shows each
# share as a whole percent, so the nearly empty categories read as 0%.
#
# After round 2, nothing was too broad. The score could rise only by fixing
# `job_opportunities` or by sending fewer emails to a person, which 2% to 3% of the sample
# still needed. Rewording the categories moved few of those emails, so rounds 3 to 5 also
# scored 97 and were turned down, even though rounds 3 and 4 had no problems. Dropping
# `job_opportunities` didn't help on its own: its emails then fit nothing and needed a
# person instead.
#
# To stop as soon as the problems are gone, change `better()` to also keep a revision that
# ties the score and has fewer problems. Here that would have ended the loop after round 3,
# with a score of 97 and 14 categories.
#
# ## Step 4: sort the whole mailbox
#
# Jev sorts the whole mailbox into the final list once: 2,400 emails in 120 requests.
#
# To check the result, each category is matched to the hidden team that most of its emails
# were written for. Agreement is the share of emails whose own team label matches their
# category's team.

# %%
mailbox_answers, mailbox_totals = sort_emails(MAILBOX, FINAL)
final_report = check(mailbox_answers, FINAL)


def agreement(answers: list[dict], label: str) -> tuple[float, dict]:
    """Share of emails whose hidden label matches the most common label in their category."""
    by_category: dict[str, Counter] = {}
    for a in answers:
        by_category.setdefault(a["category"], Counter())[emails_by_id[a["id"]][label]] += 1
    majority = {c: counts.most_common(1)[0][0] for c, counts in by_category.items()}
    hits = sum(1 for a in answers if emails_by_id[a["id"]][label] == majority[a["category"]])
    return hits / len(answers), majority


team_agreement, MAJORITY = agreement(mailbox_answers, "domain")
topic_agreement, _ = agreement(mailbox_answers, "topic")
hidden_teams = sorted({e["domain"] for e in MAILBOX})
print(f"{len(MAILBOX):,} emails, {mailbox_totals['requests']} requests, "
      f"{mailbox_totals['seconds']:.1f} s of request time\n")
for name, share in sorted(final_report["shares"].items(), key=lambda kv: (-kv[1], kv[0])):
    print(f"{share:6.1%}  {name}  (hidden team: {MAJORITY[name]})")
    print(wrap(FINAL[name], indent="        "))
print(f"{final_report['fits_nothing']:6.1%}  fit nothing")
print(f"\nagreement with the {len(hidden_teams)} hidden teams: {team_agreement:.1%}")
print(f"agreement with the {len({e['topic'] for e in MAILBOX})} hidden topics: "
      f"{topic_agreement:.1%}")
print(f"teams with a category of their own: {len(set(MAJORITY.values()))} of "
      f"{len(hidden_teams)}; none for {', '.join(sorted(set(hidden_teams) - set(MAJORITY.values())))}")

# Labels only check the result; the loop never saw them.
print("\nagreement on the sample, round by round:")
for h in history:
    h["sample_agreement"], _ = agreement(h["answers"], "domain")
    print(f"  round {h['round']} (score {h['report']['score']}, "
          f"{'kept' if h['kept'] else 'turned down'}): {h['sample_agreement']:.1%}")

# %% [markdown]
# On the whole mailbox, the largest category holds 11.2% of the mail and 0.1% fits nothing.
# The final list agrees with the 11 hidden teams on 86.8% of the emails.
#
# The score measures how well the categories split the mail: none too broad or nearly
# empty, and few emails that need a person. It doesn't check that emails reach the right
# team, so the score rose from 59 to 98 while agreement on the sample stayed between
# 87.6% and 89.2%.
#
# Only 7 of the 11 teams have a category of their own. The other four teams' mail went
# into categories that mostly hold other mail: the Ember heater recall into
# `damaged_faulty_recalled_items`, the assembly service into `assembly_help_and_booking`,
# and job applications and spam, under 2% of the mailbox, into other categories. This run's
# brief names no teams. Naming yours in the brief might give each one a category of its own.
#
# ## Step 5: route new email with just Jev
#
# What the LLM found in the mailbox is now in the category names and definitions, so
# sorting a new email needs only Jev. The `TEAMS` map in step 1 gives each final category
# a team. We send an email to its category's team when Jev is sure of both answers, and to
# a person otherwise. This is the "needs a person" rule from step 3.


# %%
def route(answer: dict) -> str:
    """Code decides: a clear fit and a clear category go to that team, anything else to a person."""
    if needs_person(answer):
        return PERSON
    return TEAMS.get(answer["category"], answer["category"])


new_answers, new_totals = sort_emails(NEW, FINAL)
routes = Counter(route(a) for a in new_answers)
print(f"{len(NEW)} new emails, {new_totals['requests']} Jev requests")
for team, count in sorted(routes.items(), key=lambda kv: (-kv[1], kv[0])):
    print(f"  {count:4d}  {team}")

# The same new mail sorted into the round 1 list: how many would have needed a person?
first_answers, _ = sort_emails(NEW, history[0]["categories"])
print(f"\nwith the round 1 list, {sum(needs_person(a) for a in first_answers)} of "
      f"{len(NEW)} would need a person")

# %% [markdown]
# Of the 250 new emails, 7 went to a person and the rest to a team. With the round 1 list,
# 16 would have gone to a person.
#
# ### Compare with one LLM call per email
#
# The same 250 emails also went to an LLM, one call per email, with the final list in the
# prompt. The LLM picks a category and says whether any category covers the email.


# %%
@json_cache
def llm_sort(email: str, categories: str, model: str) -> dict:
    """One LLM call per email: pick a category, and say whether any fits."""
    from openai import OpenAI

    names = list(json.loads(categories))
    listed = "\n".join(f"- {k}: {v}" for k, v in json.loads(categories).items())
    schema = {
        "type": "object",
        "properties": {"category": {"type": "string", "enum": names}, "fits": {"type": "boolean"}},
        "required": ["category", "fits"],
        "additionalProperties": False,
    }
    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY", "cache-only"))
    started = perf_counter()
    response = client.chat.completions.create(
        model=model,
        messages=[{
            "role": "user",
            "content": (
                "Sort this customer email into one category, and say whether any "
                f"category really covers it.\n\nCategories:\n{listed}\n\n{email}"
            ),
        }],
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "sort", "strict": True, "schema": schema},
        },
    )
    return {
        **json.loads(response.choices[0].message.content),
        "seconds": round(perf_counter() - started, 3),
        "input_tokens": response.usage.prompt_tokens,
        "output_tokens": response.usage.completion_tokens,
    }


final_json = json.dumps(FINAL)
# 250 calls, four at a time
with ThreadPoolExecutor(max_workers=4) as pool:
    llm_answers = list(
        pool.map(lambda e: llm_sort(as_text(e), final_json, model=LLM_BASELINE), NEW)
    )

llm_seconds = sum(a["seconds"] for a in llm_answers)
jev_hits = sum(e["domain"] == MAJORITY.get(a["category"]) for e, a in zip(NEW, new_answers))
llm_hits = sum(e["domain"] == MAJORITY.get(a["category"]) for e, a in zip(NEW, llm_answers))
same = sum(j["category"] == l["category"] for j, l in zip(new_answers, llm_answers))

display(Markdown("\n".join([
    f"| {len(NEW)} new emails | Jev | one `{LLM_BASELINE}` call per email |",
    "| - | - | - |",
    f"| requests | {new_totals['requests']} | {len(llm_answers)} |",
    f"| request time, summed | {new_totals['seconds']:.1f} s | {llm_seconds:.1f} s |",
    f"| agrees with the hidden teams | {jev_hits / len(NEW):.1%} | {llm_hits / len(NEW):.1%} |",
])))
print(f"the LLM took {llm_seconds / new_totals['seconds']:.0f} times Jev's request time; "
      f"the two picked the same category for {same} of {len(NEW)} emails ({same / len(NEW):.0%})")

# An estimate, not a run: the loop's sorts at the LLM's measured time per email.
loop_sorts = sum(len(h["answers"]) for h in history)
loop_seconds = sum(h["totals"]["seconds"] for h in history)
per_email = llm_seconds / len(NEW)
print(f"\nthe loop: {loop_sorts:,} sorts, {loop_seconds:.0f} s of Jev request time")
print(f"estimate with one LLM call per sort, at {per_email:.1f} s each: "
      f"about {loop_sorts * per_email / 60:.0f} minutes")

# %% [markdown]
# Jev agreed with the hidden teams on 86.4% of the new emails, and the LLM on 87.6%. The
# two picked the same category for 91% of them. The LLM took 61 times as much request time
# as Jev: 250 calls of one email each, against 13 requests of up to 20 emails. Both sent
# four requests at a time.
#
# The loop sorted far more emails than routing did: six rounds of 500 made 3,000 sorts,
# which took 96 s of Jev request time. At the LLM's measured 2.0 s per email, the same
# sorts would take an estimated 100 minutes.
#
# To use your own mailbox, swap `acme_store_emails.json` for your emails, each with an
# `id`, a `subject`, a `body` and a `set` (`mailbox` or `new`). Rewrite `BRIEF`, and write
# `TEAMS` once you have read your final list. If your emails have no team labels,
# drop the agreement checks.
#
# If you have labelled data, check the [Autoresearch feature
# discovery](/cookbooks/autoresearch_feature_discovery) cookbook: its loop scores each change
# against your labels.
#
# ## Open it in the playground
#
# The link holds one request for one new email: the final list in the state, and the
# email's two questions.

# %%
state, questions = batch_request(NEW[:1], FINAL)
playground_link = make_playground_link(state, questions)
display(Markdown(f"🔗 [Open in the TypeSafe playground]({playground_link})"))
