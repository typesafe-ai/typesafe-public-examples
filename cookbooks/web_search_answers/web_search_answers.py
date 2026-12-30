# /// script
# requires-python = ">=3.10"
# dependencies = ["typesafe-sdk>=0.7.0", "ipython", "cooksafe>=0.4.0,<0.5.0"]
# ///

# ruff: noqa: E402

# %% [markdown]
# # Answers from web search
#
# Ask a web search assistant "Can a jaguar reach 200 km/h?". A basic one searches, gives
# the top five results to a model, and returns the model's answer. All five results are
# about the animal, so the answer is no. The Jaguar F-Type car can reach 300 km/h, so for
# the car the answer is yes.
#
# Here we build a pipeline that answers questions from the results of a web search API,
# with Jev making the small decisions around the search: whether to search at all, which
# results to read, and when to stop reading. Each decision is a yes/no or pick-one
# question, and Jev answers it with a probability that your code acts on. For the jaguar
# question, Jev spots that "jaguar" could be an animal or a car, and the pipeline returns
# an answer for each meaning.
#
# Each of the seven steps adds one of these decisions to the pipeline:
#
# 1. Does the question need a search? "Is 2 + 2 equal to 4?" goes straight to an answer.
# 2. Which results help answer the question? A page on where jaguars live answers a
#    different question.
# 3. Which results copy a result the pipeline already kept? One page can come back at two
#    addresses.
# 4. Which results come from low-quality sites? A unit-converter site can rank next to
#    an encyclopedia.
# 5. Can the answer change, and which results are out of date? A January status report
#    says little about today.
# 6. Does the question name something with two meanings? "Jaguar" is a cat and a car.
# 7. Is the answer clear, or should the pipeline read the next page of results? An answer
#    still in doubt after five results reads five more.
#
# ```mermaid
#   %%{init: {"fontFamily": "Inter, sans-serif", "flowchart": {"rankSpacing": 40, "nodeSpacing": 22, "wrappingWidth": 300, "curve": "linear", "subGraphTitleMargin": {"top": 12, "bottom": 36}}}}%%
# flowchart LR
#     Q["question"]
#
#     subgraph PLAN["Jev, before<br/>searching"]
#         P["search?<br/>can it change?<br/>two meanings?"]
#     end
#
#     subgraph PAGE["Jev, for each<br/>page of results"]
#         S["relevant? low quality?<br/>out of date? a copy?"]
#     end
#
#     Q --> PLAN
#     PLAN -- "no search<br/>needed" --> M["answer without<br/>searching"]
#     PLAN -- "search, once<br/>per meaning" --> PAGE
#     PAGE --> A{"<b>answer<br/>settled?</b>"}
#     A -- "no" --> NEXT["read the<br/>next page"]
#     NEXT --> S
#     A -- "yes" --> OUT["answer and<br/>probability"]
# ```
#
# Each step uses one of the [patterns](/patterns), so you can take any step into your own
# pipeline. You end up with `answer()`, which takes a question and returns one answer per
# meaning, each with its probability and the results it read. Then you run every version
# of the pipeline on 16 test questions. The full pipeline gets all 16 right, against 13 for
# the basic pipeline, and sends 75 requests to Jev instead of 16.

# %% [markdown]
# ## Setup
#
# ```bash
# pip install ipython 'cooksafe>=0.4.0,<0.5.0'
# ```
#
# With uv, `uv run web_search_answers.py` installs the dependencies for you.
#
# The code replays saved answers and saved search results, so it runs as published without
# an API key. To send a changed request, set `TYPESAFE_API_KEY`; in Colab, add it in the
# Secrets panel.
#
# The numbers on this page came from `jev-1.14.0` on 2026-11-26.

# %%
import json
import os
import urllib.request
from pathlib import Path

from cooksafe import JsonCache, make_playground_link
from IPython.display import Markdown, display
from typesafe_sdk import Choice, Noul, NoulCriteria, TypeSafeClient

TYPESAFE_MODEL = "jev-1.14.0"  # the page's model; "jev-latest" needs a live run
TODAY = "2026-11-26"  # the day the search results were saved; "latest" is judged against it

# The keys this cookbook uses. In Colab, keys saved in the Secrets panel are copied in here.
KEYS = ["TYPESAFE_API_KEY"]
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

client = TypeSafeClient(
    api_key=os.environ.get("TYPESAFE_API_KEY", "cache-only"),  # keyless kernels replay the cache
    base_url=os.environ.get("TYPESAFE_ENDPOINT"),
    timeout=120.0,
)

EXAMPLES = (
    "https://raw.githubusercontent.com/typesafe-ai/typesafe-public-examples/pub-20261229-c726ed/"
    "cookbooks/web_search_answers"
)


def download(name: str) -> Path:
    """Fetch one of this cookbook's files from typesafe-public-examples unless it is on disk."""
    path = Path(name)
    if not path.exists():
        url = f"{EXAMPLES}/{name}"
        try:
            urllib.request.urlretrieve(url, path)
        except OSError as error:
            raise OSError(f"{url}: {error}") from error
    return path


CACHE = Path("web_search_answers_cache.json")
# True fills CACHE with the published answers, so the run makes no requests. To run
# live, set it to False and delete CACHE; a CACHE already on disk is never overwritten.
DOWNLOAD_CACHE = True
if DOWNLOAD_CACHE:
    download(CACHE.name)
json_cache = JsonCache(CACHE)

# %% [markdown]
# ## Load the questions and the search results
#
# We wrote the 16 questions in `questions.json` so that each step has something to handle:
# sums and textbook facts, figures that are easy to misremember, answers that changed this
# year, and three names with two meanings. Each question has a type, and the type sets the
# form of its answer:
#
# - A `yes_no` question gets yes or no.
# - A `which` question picks one of its options.
# - A `how_much` question picks one of its ranges, such as "between 0.3 kg and 0.5 kg".
#   With ranges, a number becomes a pick-one answer, so it gets a probability like the
#   other types.
#
# Each question also records the right answer on 2026-11-26, the day we saved the search
# results.
#
# The top 15 results for every query on this page are in `search_results.json`, saved from
# a commercial web search API. Each result is a title, an address, and an extract of up to
# a few hundred words from the page. The API ranks results well. The 13 questions that go
# to search read 65 results on their first pages, and the relevance check in step 2 drops
# only two of them. So most of the steps choose between results that are on topic.

# %%
QUESTIONS = {q["id"]: q for q in json.loads(download("questions.json").read_text())}
SAVED_RESULTS = json.loads(download("search_results.json").read_text())

PAGE_SIZE = 5  # results per search
MAX_PAGES = 3  # so no answer reads more than 15 results


def web_search(query: str) -> list[dict]:
    """Return ranked results as [{"title", "url", "text"}], at least 15 of them."""
    raise NotImplementedError(f"No saved results for {query!r}: call your search API here")


def search(query: str, page: int) -> list[dict]:
    """One page of results. Each result gets an id from its rank, such as r1 or r12."""
    if query not in SAVED_RESULTS:
        SAVED_RESULTS[query] = web_search(query)
    ranked = SAVED_RESULTS[query]
    start = page * PAGE_SIZE
    return [
        {"id": f"r{start + i + 1}", **result}
        for i, result in enumerate(ranked[start : start + PAGE_SIZE])
    ]


for result in search(QUESTIONS["shard_height"]["text"], 0):
    print(f"{result['id']:<4}{' '.join(result['title'].split())[:40]:<42}{result['url'][:46]}")

# %% [markdown]
# To answer from your own search API, put the call in `web_search()`. The rest of the code
# gets results only through `search()`, so nothing else needs to change.
#
# ## Ask Jev for the answer
#
# Getting the answer takes one request. The state holds today's date, the question, and
# the sources, which are the search results the pipeline kept. A `yes_no` question becomes
# a `Noul` question, and a `which` or `how_much` question becomes a `Choice` question with
# the same options. With no sources in the state, Jev answers from what it knows.


# %%
@json_cache
def ask(state: dict, questions: dict, model: str) -> dict:
    """One System One request. Returns each Noul's P(yes) and each Choice's probabilities."""
    response = client.system_one(state=state, questions=questions, model=model)
    return {
        qid: answer.noul if answer.type == "noul" else answer.probabilities
        for qid, answer in response.answers.items()
    }


REQUESTS = []  # one entry per request, so answer() can count them


def jev(state: dict, questions: dict) -> dict:
    REQUESTS.append(1)
    return ask(state, questions, model=TYPESAFE_MODEL)


def answer_question(question: dict, meaning: str | None) -> Noul | Choice:
    about = " Read `question` as being about `meaning`." if meaning else ""
    if question["type"] == "yes_no":
        return Noul(
            instructions=f"The correct answer to `question` is yes.{about}",
            criteria=NoulCriteria(
                true="Yes is the correct answer, as of `today`",
                false="No is the correct answer, as of `today`",
            ),
        )
    return Choice(
        instructions=f"Which option is the correct answer to `question`, as of `today`?{about}",
        criteria=question["options"],
    )


def read_answer(question: dict, raw) -> tuple[str, float]:
    """The answer and its probability: P(yes) or P(no), or the top option's probability."""
    if question["type"] == "yes_no":
        return ("yes", raw) if raw >= 0.5 else ("no", 1 - raw)
    best = max(raw, key=raw.get)
    return best, raw[best]


def text_of(result: dict) -> dict:
    return {k: result[k] for k in ("title", "url", "text")}


def answer_from(question: dict, sources: list[dict], meaning: str | None = None):
    state = {"today": TODAY, "question": question["text"]}
    if meaning:
        state["meaning"] = meaning
    if sources:
        state["sources"] = [text_of(s) for s in sources]
    raw = jev(state, {"answer": answer_question(question, meaning)})["answer"]
    return read_answer(question, raw)


for qid in ("two_plus_two", "voyager_order", "jaguar_speed"):
    question = QUESTIONS[qid]
    label, p = answer_from(question, search(question["text"], 0))
    print(f"{question['text']:<44}{label:>4}  {p:.2f}")

# %% [markdown]
# That is the top-five pipeline: one search and one request per question. All three
# answers are right, and the jaguar answer is only about the cat.
#
# ## Step 1: decide whether to search
#
# Before searching, send a request with only the user's question in the state, and ask one
# `Noul` question: can the question be answered from general knowledge, with no need to
# look anything up? On a clear yes, skip the search, and Jev answers the question with no
# search results in the state. This is the
# [screen with a Noul first](/patterns/noul-screen) pattern. An answer given without a
# search has no results to check it against, so the code skips the search only when
# P(yes) is 0.9 or higher (`NO_SEARCH_NEEDED`). Choosing a path by comparing a probability
# to a threshold is [routing by probability](/patterns/probability-routing).
#
# <Note>
#   Here we have Jev answer the question itself, which suits one as simple as 2 + 2. A
#   question that needs no search could go anywhere else, such as to an LLM. When a Jev
#   request depends on a fact you can look up, [send that fact in the
#   state](/best-practices/structure-state-and-questions#send-only-the-relevant-context).
# </Note>

# %%
NO_SEARCH_NEEDED = 0.9  # nothing checks an answer given without a search, so it needs a clear yes

NO_SEARCH_QUESTION = Noul(
    instructions="`question` can be answered correctly from general knowledge, "
    "with no need to look anything up",
    criteria=NoulCriteria(
        true="Arithmetic, a definition, or a well-known fact that does not change",
        false="A specific figure, date or name that is easy to misremember, a fact "
        "about recent events, or anything that can change",
    ),
)


def plan_questions(steps: set) -> dict:
    """The questions about the question alone, asked in one request before any search."""
    questions = {"no_search_needed": NO_SEARCH_QUESTION}
    if "freshness" in steps:
        questions["changes"] = CHANGES_QUESTION
    if "meanings" in steps:
        questions.update(meaning_questions())
    return questions


def plan(question: dict, steps: set) -> dict:
    return jev({"today": TODAY, "question": question["text"]}, plan_questions(steps))


for qid in ("two_plus_two", "kg_in_pound", "voyager_order", "jaguar_speed"):
    p = plan(QUESTIONS[qid], {"route"})["no_search_needed"]
    verdict = "answer now" if p >= NO_SEARCH_NEEDED else "search"
    print(f"{QUESTIONS[qid]['text']:<56}{p:.2f}  {verdict}")

# %% [markdown]
# "Is 2 + 2 equal to 4?" reads 0.99 and skips the search. The kilograms question reads
# 0.87. That leans towards yes, but it is under 0.9, so the pipeline searches. The Voyager
# question reads 0.47 and searches. Voyager 2 launched 16 days before Voyager 1, which is
# the kind of easy-to-misremember fact that needs a search. The jaguar question reads 0.65
# and searches too.
#
# Over all 16 questions, three skip the search, and all three answers are right.
#
# ## Step 2: keep the results that answer the question
#
# Ask one `Noul` question per result: does this result help answer the question? Put the
# five results of a page in the state together, keyed by their ids. Each question points
# at one result by its id, so one request, the screening request, checks a whole page.
# Drop a result whose P(yes) is under 0.5 (`RELEVANT`) before the answer request. This is
# [screen with a Noul first](/patterns/noul-screen), applied to each result. The
# [classifying RAG passages](/cookbooks/classifying_rag_passages) cookbook filters
# passages from a document store the same way.

# %%
RELEVANT = 0.5  # keep a result unless Jev leans towards no


def relevant_question(result_id: str, meaning: str | None) -> Noul:
    about = " about `meaning`" if meaning else ""
    return Noul(
        instructions=f"`results.{result_id}` helps answer `question`{about}",
        criteria=NoulCriteria(
            true="The result states or directly supports an answer to the question",
            false="The result is about something else, or mentions the topic without "
            "saying anything that answers the question",
        ),
    )


def screen_questions(page: list[dict], steps: set, meaning: str | None) -> dict:
    """One Noul per result for each check the enabled steps add."""
    questions = {}
    for r in page:
        questions[f"{r['id']}_relevant"] = relevant_question(r["id"], meaning)
        if "quality" in steps:
            questions[f"{r['id']}_low_quality"] = low_quality_question(r["id"])
        if "freshness" in steps:
            questions[f"{r['id']}_out_of_date"] = out_of_date_question(r["id"])
    return questions


def screen(question: dict, page: list[dict], steps: set, meaning=None, changes=None):
    """Split a page into kept and dropped results, with the reason for each drop."""
    state = {"today": TODAY, "question": question["text"]}
    if meaning:
        state["meaning"] = meaning
    state["results"] = {r["id"]: text_of(r) for r in page}
    answers = jev(state, screen_questions(page, steps, meaning))
    kept, dropped = [], []
    for r in page:
        # Steps 4 and 5 add the low_quality and out_of_date answers.
        low_quality = answers.get(f"{r['id']}_low_quality")
        out_of_date = answers.get(f"{r['id']}_out_of_date")
        if answers[f"{r['id']}_relevant"] < RELEVANT:
            dropped.append((r, "not relevant"))
        elif low_quality is not None and low_quality >= LOW_QUALITY:
            dropped.append((r, "low quality"))
        elif out_of_date is not None and changes != "never" and out_of_date >= OUT_OF_DATE:
            dropped.append((r, "out of date"))
        else:
            kept.append(r)
    return kept, dropped


def show_screen(qid: str, steps: set, page_number: int = 0, changes=None):
    question = QUESTIONS[qid]
    page = search(question["text"], page_number)
    kept, dropped = screen(question, page, steps, None, changes)
    print(question["text"])
    for r in kept:
        print(f"  keep  {r['id']:<4}{' '.join(r['title'].split())[:60]}")
    for r, why in dropped:
        print(f"  drop  {r['id']:<4}{' '.join(r['title'].split())[:44]:<46}{why}")


show_screen("jaguar_speed", {"relevance"}, page_number=1)

# %% [markdown]
# This is the second page of results for the jaguar question. All five are about jaguars,
# and only `r6` gives a top speed, about 80 km/h. The other four describe how jaguars hunt
# and where they live, so the relevance check drops all four.
#
# ## Step 3: collapse duplicate results
#
# The same page can come back twice under two addresses, and a news story can come back
# from the outlet that wrote it and again from each site that republished it. A copy adds
# no new facts. If the answer depends on how many sources agree, a copy makes one source
# count twice.
#
# Ask one `Noul` question per pair of results: is the new result a copy of one ranked
# above it? Each new result is checked against every result kept before it, and all the
# pairs for a page go in one request. A copy is dropped, and the higher-ranked result
# stays. This is the
# [collapse duplicates](/patterns/collapse-duplicates) pattern.

# %%
DUPLICATE = 0.7  # drop a result only when it is clearly a copy


def duplicate_question(new_id: str, earlier_id: str) -> Noul:
    return Noul(
        instructions=f"`results.{new_id}` is a copy of `results.{earlier_id}`",
        criteria=NoulCriteria(
            true="The same page or article: the same text at another address, a mirror, "
            "a republished copy, or a page that repeats the other almost word for word",
            false="Different pages, even if they agree on the facts or cover the same event",
        ),
    )


def collapse_duplicates(kept_before: list[dict], new: list[dict]):
    """Drop each new result that copies a result ranked above it."""
    pool = kept_before + new
    if not new or len(pool) < 2:
        return new, []
    questions = {
        f"{n['id']}_copies_{e['id']}": duplicate_question(n["id"], e["id"])
        for i, n in enumerate(pool)
        if n in new
        for e in pool[:i]
    }
    answers = jev({"results": {r["id"]: text_of(r) for r in pool}}, questions)
    unique, copies = [], []
    for n in new:
        copy_of = [
            e
            for e in kept_before + unique
            if answers.get(f"{n['id']}_copies_{e['id']}", 0) >= DUPLICATE
        ]
        if copy_of:
            copies.append((n, copy_of[0]))
        else:
            unique.append(n)
    return unique, copies


for qid in ("shard_height", "world_cup_winner"):
    question = QUESTIONS[qid]
    first, _ = screen(question, search(question["text"], 0), {"relevance"})
    second, _ = screen(question, search(question["text"], 1), {"relevance"})
    unique, copies = collapse_duplicates(first, second)
    print(f"{question['text']}  ({len(first) + len(second)} relevant results)")
    for n, e in copies:
        print(f"  {n['id']:<4}copies {e['id']:<4}{n['url'][:64]}")
    if not copies:
        print("  no copies")

# %% [markdown]
# The Shard's `r7` is the same Skyscraper Center page as `r3`, at a second address, and
# the check drops it. The World Cup results include a BBC match report, a BBC live page
# and several FIFA pages about the same final. They agree on every fact, and none of them
# counts as a copy, because each is a separate page.
#
# In this run, every copy sits past the first page of five results. So this step drops
# results only once the pipeline reads past the first page.
#
# ## Step 4: drop low-quality sources
#
# Some results answer the question but come from pages written to rank high in search
# rather than to inform: converter sites, homework-answer sites, fact lists with no author.
# Add a second `Noul` question per result to the same screening request. The pipeline
# already sends that request, so this step adds no requests. Putting extra questions in a
# request you already send, and letting the code decide which answers to use, is
# [speculative fan-out](/patterns/fan-out).

# %%
LOW_QUALITY = 0.7  # drop a source only on a clear yes


def low_quality_question(result_id: str) -> Noul:
    return Noul(
        instructions=f"`results.{result_id}` is a low-quality source",
        criteria=NoulCriteria(
            true="A page written to rank in search: a content farm, a homework-answer or "
            "quiz site, an unattributed fact list, or a page that copies other sites",
            false="A primary, official, reference, news, academic or expert source",
        ),
    )


show_screen("kg_in_pound", {"relevance", "quality"})
print()
show_screen("great_wall_orbit", {"relevance", "quality"})

# %% [markdown]
# For the kilograms question, the three converter sites are dropped, and the Wikipedia
# article and a UN statistical yearbook stay. For the Great Wall, a fact-check site is
# dropped, and pages from NASA and Scientific American stay. Neither answer changes. What
# changes is which results each answer reads.
#
# ## Step 5: check that results are current
#
# Some answers change over time. "The most recent World Cup" had a different answer in
# June, and a page written before July can still rank high. Ask two more questions:
#
# - In the request before the search, a `Choice` question: how fast can the answer change?
#   On `years` or `weeks`, the question goes to search even when step 1 would skip it,
#   because what Jev remembers can be out of date.
# - In the screening request, one more `Noul` question per result: is this result out of
#   date as of today? The code drops a result for being out of date only when the
#   question's answer can change.
#
# Both questions go in requests the pipeline already sends, so this step is speculative
# fan-out too.

# %%
OUT_OF_DATE = 0.7  # drop a result only when it is clearly out of date

CHANGES_QUESTION = Choice(
    instructions="How fast can the correct answer to `question` change?",
    criteria={
        "never": "Never: arithmetic, science, geography, or a fixed fact about the past",
        "years": "Over years: a record, a ranking, a population, the tallest or largest",
        "weeks": "Within weeks or months: the latest release, the most recent winner, "
        "the current holder of a post, an upcoming event",
    },
)


def out_of_date_question(result_id: str) -> Noul:
    return Noul(
        instructions=f"`results.{result_id}` is out of date for `question` as of `today`",
        criteria=NoulCriteria(
            true="It describes an earlier state of affairs: an older release, a previous "
            "winner, or plans that have since happened",
            false="What it says still holds on `today`",
        ),
    )


def how_fast(question: dict) -> str:
    changes = plan(question, {"route", "freshness"})["changes"]
    return max(changes, key=changes.get)


for qid in ("latest_python", "jwst_operating", "voyager_order"):
    print(f"{QUESTIONS[qid]['text']:<56}{how_fast(QUESTIONS[qid])}")
print()
show_screen(
    "jwst_operating",
    {"relevance", "quality", "freshness"},
    page_number=1,
    changes=how_fast(QUESTIONS["jwst_operating"]),
)

# %% [markdown]
# The questions about the latest Python version and about whether the telescope still
# works both come back `weeks`, so both go to search. On the second page of telescope
# results, the January 2026 status report is dropped as out of date: it is from ten months
# before `today`. The NASA fact sheet is dropped too, as not relevant: it describes the
# telescope but gives no status.
#
# ## Step 6: split a question that has two meanings
#
# "Can a jaguar reach 200 km/h?" has one right answer for the cat and another for the car.
# A search API can return results for only one of them, and the pipeline then answers
# for that meaning alone.
#
# Add one `Noul` question per meaning to the request before the search: could a reader take
# the question to be about an animal, about a vehicle, about a place, and so on? You set
# the list of meanings; ours covers the kinds of things our questions ask about. Use one
# Noul question per meaning, rather than one Choice question over all of them, so that
# more than one meaning can come back yes. That is the "one Noul question per option"
# variant of the [companion Noul](/patterns/companion-noul) pattern.
#
# When two or more meanings reach 0.6 (`MEANING_FITS`), the pipeline runs once for each of
# the two most likely. Each run adds its meaning to the search query and to the state of
# every request, so the results, the screening and the answer are all about that meaning.

# %%
MEANINGS = {
    "animal": "an animal",
    "vehicle": "a car, a car maker, or another vehicle",
    "place": "a place, such as a country, island or city",
    "software": "a programming language or other software",
    "substance": "a chemical element or other substance",
    "space_object": "a planet, moon or other object in space",
}
MEANING_FITS = 0.6  # a meaning counts when Jev leans clearly towards yes
MAX_MEANINGS = 2  # each meaning is a whole run of the pipeline, so run the two most likely


def meaning_questions() -> dict:
    return {
        f"means_{name}": Noul(
            instructions=f"A reader could take `question` to be about {description}",
            criteria=NoulCriteria(
                true=f"The question names something, and {description} goes by that "
                "name; the rest of the question does not rule it out",
                false=f"Nothing that is {description} goes by the name in the question, "
                "or the question's wording makes clear it is about something else",
            ),
        )
        for name, description in MEANINGS.items()
    }


def meanings_of(plan_answers: dict) -> list[str]:
    """The meanings that fit, most likely first, at most MAX_MEANINGS of them."""
    fits = [m for m in MEANINGS if plan_answers[f"means_{m}"] >= MEANING_FITS]
    return sorted(fits, key=lambda m: -plan_answers[f"means_{m}"])[:MAX_MEANINGS]


for qid in ("jaguar_speed", "java_age", "mercury_liquid", "latest_python", "shard_height"):
    answers = plan(QUESTIONS[qid], {"route", "freshness", "meanings"})
    ranked = sorted(MEANINGS, key=lambda m: -answers[f"means_{m}"])[:3]
    top = "  ".join(f"{m} {answers[f'means_{m}']:.2f}" for m in ranked)
    print(f"{QUESTIONS[qid]['text']:<46}{top}")

# %% [markdown]
# Jaguar, Java and Mercury each have two meanings above 0.6: the jaguar is an animal and
# a car, Java is a programming language and an island, and Mercury is a metal and a
# planet. "Python" comes back as software alone, because "stable version" rules out
# the snake. The Shard fits none of the six kinds, so it gets one run with no meaning
# added.
#
# The third meanings come close: an animal reads 0.58 for Java, and software reads 0.57
# for Mercury, both just under 0.6. If a third meaning passed, it would cost a third run
# with a third search, so `MAX_MEANINGS` keeps only the two most likely.
#
# ## Step 7: read more results until the answer settles
#
# Five results can be too few for one question and more than enough for another. Read a
# page, answer, and decide whether to read the next page:
#
# - Stop when the answer's probability reaches `SETTLED` (0.95).
# - Stop when the last page kept the same answer and moved its probability by less than
#   `STEADY` (0.03): the answer has stopped moving.
# - Stop after `MAX_PAGES` (3) pages, and return the answer as it stands.
#
# The answer's probability decides whether to keep reading, so this is
# [routing by probability](/patterns/probability-routing) run in a loop.

# %%
SETTLED = 0.95  # a clear answer: stop reading
STEADY = 0.03  # the last page moved the answer less than this: stop reading


def read_until_settled(question: dict, query: str, steps: set, meaning=None, changes=None):
    kept, history, searches = [], [], 0
    for page_number in range(MAX_PAGES if "loop" in steps else 1):
        page = search(query, page_number)
        searches += 1
        new = page
        if "relevance" in steps:
            new, _ = screen(question, page, steps, meaning, changes)
        if "duplicates" in steps:
            new, _ = collapse_duplicates(kept, new)
        kept += new
        history.append(answer_from(question, kept, meaning))
        if history[-1][1] >= SETTLED:
            break
        if len(history) > 1:
            (before, p_before), (now, p_now) = history[-2:]
            if now == before and abs(p_now - p_before) < STEADY:
                break
    return {"answer": history[-1], "history": history, "sources": kept, "searches": searches}


LOOP_STEPS = {"relevance", "duplicates", "quality", "freshness", "loop"}
for qid, meaning in (("jaguar_speed", "animal"), ("jaguar_speed", "vehicle")):
    question = QUESTIONS[qid]
    query = f"{question['text']} (meaning {MEANINGS[meaning]})"
    run = read_until_settled(question, query, LOOP_STEPS, MEANINGS[meaning])
    trail = "  ->  ".join(f"{label} {p:.2f}" for label, p in run["history"])
    print(f"{meaning:<9}{trail}   ({len(run['sources'])} results kept)")

# %% [markdown]
# The cat answer settled on the first page: two results passed the checks, and the answer
# was no at 0.97. The car answer took two pages. After the first page it was yes at 0.90,
# under `SETTLED`, so the pipeline read a second page. That page moved it by 0.02, to
# 0.92. The move was smaller than `STEADY`, so the loop stopped there, with nine results
# kept.
#
# ## Put the steps together
#
# The `answer()` function first sends the request before the search. Then it either
# answers without searching, or reads results until the answer settles, once per meaning.
# The `steps` argument lists the steps to switch on, so one function runs every version of
# the pipeline on this page. The [web search answers](/demos/web-search-answers) page takes
# the jaguar question through each version, one step at a time.


# %%
def answer(question: dict, steps: set) -> dict:
    REQUESTS.clear()
    runs, searches, changes, meanings = [], 0, None, []
    if steps & {"route", "freshness", "meanings"}:
        planned = plan(question, steps)
        if "freshness" in steps:
            changes = max(planned["changes"], key=planned["changes"].get)
        if "meanings" in steps:
            meanings = meanings_of(planned)
        may_skip = changes in (None, "never") and len(meanings) < 2
        if "route" in steps and may_skip and planned["no_search_needed"] >= NO_SEARCH_NEEDED:
            runs.append({"meaning": None, "answer": answer_from(question, []), "sources": []})
    if not runs:
        for meaning in meanings if len(meanings) > 1 else [None]:
            query, about = question["text"], None
            if meaning:
                about = MEANINGS[meaning]
                query = f"{query} (meaning {about})"
            run = read_until_settled(question, query, steps, about, changes)
            searches += run["searches"]
            runs.append({"meaning": meaning, "answer": run["answer"], "sources": run["sources"]})
    return {"runs": runs, "searches": searches, "requests": len(REQUESTS)}


ALL_STEPS = {"route", "relevance", "duplicates", "quality", "freshness", "meanings", "loop"}
for qid in ("two_plus_two", "java_age"):
    result = answer(QUESTIONS[qid], ALL_STEPS)
    print(QUESTIONS[qid]["text"])
    for run in result["runs"]:
        label, p = run["answer"]
        print(f"  {run['meaning'] or '-':<10}{label:>4}  {p:.2f}  from {len(run['sources'])} results")
    print(f"  {result['searches']} searches, {result['requests']} requests")

# %% [markdown]
# "Is 2 + 2 equal to 4?" costs two requests and no search: the request before the search,
# and the answer request. The Java question splits into the language
# and the island, and costs three searches and ten requests. The island run read a second
# page, then stopped because its answer, yes at 0.86, moved by less than `STEADY`.
#
# ## Measure each step
#
# Run all 16 questions through each version of the pipeline, adding one step at a time. A
# question with two meanings counts as right only when the pipeline answers both meanings
# and gets both right. In the table, "Results read" counts the results in each final
# answer request, added up over all 16 questions. "Requests" counts the requests sent to
# Jev.

# %%
STAGES = [
    ("Top five results", set()),
    ("+ decide whether to search", {"route"}),
    ("+ keep relevant results", {"route", "relevance"}),
    ("+ collapse duplicates", {"route", "relevance", "duplicates"}),
    ("+ drop low-quality sources", {"route", "relevance", "duplicates", "quality"}),
    ("+ check results are current", ALL_STEPS - {"meanings", "loop"}),
    ("+ split two meanings", ALL_STEPS - {"loop"}),
    ("+ read until settled", ALL_STEPS),
]


def is_right(question: dict, result: dict) -> bool:
    expected = question["answer"]
    given = {run["meaning"]: run["answer"][0] for run in result["runs"]}
    if isinstance(expected, dict):
        return all(given.get(meaning) == label for meaning, label in expected.items())
    return all(label == expected for label in given.values())


rows = [
    "| Pipeline | Right answers | Searches | Results read | Requests |",
    "|---|---|---|---|---|",
]
for name, steps in STAGES:
    right = searches = results_read = requests = 0
    for question in QUESTIONS.values():
        result = answer(question, steps)
        right += is_right(question, result)
        searches += result["searches"]
        results_read += sum(len(run["sources"]) for run in result["runs"])
        requests += result["requests"]
    rows.append(
        f"| {name} | {right} of {len(QUESTIONS)} | {searches} | {results_read} | {requests} |"
    )
display(Markdown("\n".join(rows)))

# %% [markdown]
# The first five steps keep 13 of 16 right and cut the results read from 80 to 55. The
# three questions that skip the search account for 15 of that cut. The low-quality check
# drops seven results, the relevance check two, and the freshness check one. The duplicate
# check drops none, because in this run every copy sits past the first page.
#
# Splitting the three names with two meanings takes the right answers to 16 of 16, and
# adds three searches. Reading until settled adds three more: a second page for each of
# the three answers still under `SETTLED` after the first page.
#
# The steps cost requests to Jev: 75 for the 16 questions, against 16 for the top-five
# pipeline. A question that goes to search sends the request before the search. Then, for
# each page it reads, it sends a screening request, a duplicate check and an answer
# request.
#
# ## Open it in the playground
#
# The link opens the request the full pipeline sends for "Can a jaguar reach 200 km/h?"
# before it searches.

# %%
playground_link = make_playground_link(
    {"today": TODAY, "question": QUESTIONS["jaguar_speed"]["text"]},
    plan_questions(ALL_STEPS),
)
display(Markdown(f"🔗 [Open in the TypeSafe playground]({playground_link})"))
