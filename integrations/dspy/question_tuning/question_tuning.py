# /// script
# requires-python = ">=3.11"
# dependencies = ["dspy==3.5.0", "dspy-side-questions==0.2.0", "matplotlib", "ipython",
#                 "cooksafe>=0.4.0,<0.5.0"]
# ///

# %% [markdown]
# # Question tuning
#
# A bank's support chat asks Jev one Noul question: *"Does the customer ask for a
# refund?"*. The bank's labels count "how do I cancel a purchase?" as a refund request but
# not "my refund still hasn't arrived". Jev answers both the other way.
#
# Here we tune that question against the labels using DSPy: its wording, and its yes and no
# [criteria](/primitives/advanced#structured-noul-criteria). The [DSPy
# quickstart](/cookbooks/dspy_quickstart) covers how a System One question works inside a
# DSPy program.
#
# Tuning keeps one question and writes the labels' rules into its criteria. That fits when
# you want one decision from one answer. When the rules are separate factors that you also
# want to see or act on one by one, ask each as its own question and combine the answers in
# code. The last section does that on the same data, and reaches about the same score.
#
# The starting question is called the seed. It gets 86% of the messages right. A confident
# answer is a Noul near 0 or near 1. Of the seed's 387 confident answers, 42 are wrong.
#
# The tuning is a loop called `TailTune`, written as a DSPy optimizer. Each step takes the
# messages Jev got confidently wrong and makes one change: it adds some of them to the
# criteria examples, or it has an LLM rewrite the question and its yes and no rules. A
# change stays only if it scores better on a separate set of messages it wasn't built from.
# On the bank's messages the loop kept two changes: four examples, then one rewrite of the
# rules. The rewrite made almost all of the gain:
#
# | | Brier score | Accuracy at 0.5 | Confident and wrong |
# |---|---:|---:|---:|
# | seed question | 0.107 | 86% | 42 of 387 |
# | tuned question | 0.026 | 98% | 2 of 386 |
#
# The Brier score is the average squared difference between Jev's Noul and the label, with
# the label as 1 for yes and 0 for no. Lower is better, and a confident wrong answer costs
# the most. Accuracy at 0.5 counts a Noul of 0.5 or more as yes. Both questions
# are scored on the same 419 test messages, which the loop never saw.
#
# You end up with one tuned System One question, with its rules and any examples the loop
# kept. Save it as a DSPy predictor, or open it in the playground.

# %% [markdown]
# ## Setup
#
# ```bash
# pip install 'dspy==3.5.0' 'dspy-side-questions==0.2.0' matplotlib ipython 'cooksafe>=0.4.0,<0.5.0'
# ```
#
# With uv, `uv run question_tuning.py` installs the dependencies for you.
#
# The first run downloads the labeled messages and a cache of the published answers into
# the folder you run it from. The cache holds every Jev answer and LLM reply, each keyed
# on the request and the model that produced it.
#
# The code replays saved answers, so it runs as published without an API key. To change a
# request, set `TYPESAFE_API_KEY` and `OPENAI_API_KEY`; in Colab, add them in the Secrets
# panel. `OPENAI_API_KEY` is for the LLM that rewrites the rules and writes the side
# questions. To use another LLM that DSPy supports, change `REFLECTION_LM`.
#
# A live run takes several minutes and makes about 5,000 Jev requests and eight LLM calls.
# It uses paid APIs, and its results may differ from those shown here.
#
# The numbers below came from `jev-1.14.0` and `openai/gpt-5-mini` on 2026-11-13, and the
# side questions on 2026-12-07. The `Noul` field type and `ReAnchor`, the optimizer that
# fits the yes/no threshold, are in `dspy.experimental` and can change between DSPy
# releases. SideQuestions, used in the last step, is a prototype. So the install command
# pins both packages to the versions used here.

# %%
import contextlib
import copy
import io
import json
import logging
import os
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import dspy
from cooksafe import JsonCache, make_playground_link
from dspy.experimental import Noul, ReAnchor
from dspy.lm15 import Message, Response, TypeSafeLM, Usage
from dspy.teleprompt import Teleprompter
from dspy_side_questions import SideQuestions, llm_proposer
from IPython.display import Markdown, display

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

TYPESAFE_MODEL = "jev-1.14.0"  # pinned: "jev-latest" could switch to another model mid-loop
REFLECTION_LM = "openai/gpt-5-mini"  # rewrites the rules; it never answers a question
TAIL = 0.25  # a Noul at or below 0.25, or at or above 0.75, is a confident answer
STEP_EXAMPLES = 4  # confident errors that one examples step adds: 2 false positives + 2 false negatives
STEP_MISTAKES = 8  # errors that the LLM reads in one rules step
MAX_EXAMPLES = 8  # per side; every example adds tokens to every later request
MAX_CHARS = {"instructions": 300, "what": 500}  # the loop rejects a rewritten text longer than this
STEPS, PATIENCE = 8, 2  # stop after 2 steps in a row with no gain, or after 8 steps
THREADS = 8  # parallel Jev requests; more than about 16 in total hits the rate limit

# %%
EXAMPLES = (
    "https://raw.githubusercontent.com/typesafe-ai/typesafe-public-examples/pub-20261228-3d2bec/"
    "integrations/dspy/question_tuning"
)


def download(name: str) -> Path:
    """Fetch one of this cookbook's files from typesafe-public-examples unless it is on disk."""
    path = Path(name)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"{EXAMPLES}/{name}"
        try:
            urllib.request.urlretrieve(url, path)
        except OSError as error:
            raise OSError(f"{url}: {error}") from error
    return path


CACHE = Path("question_tuning_cache.json")
# True fills CACHE with the published answers, so the run makes no requests. To run
# live, set it to False and delete CACHE; a CACHE already on disk is never overwritten.
DOWNLOAD_CACHE = True
if DOWNLOAD_CACHE:
    download(CACHE.name)
json_cache = JsonCache(CACHE, indent=None)

# %%
class CachedJev:
    """Sends DSPy's requests to Jev and saves each answer in CACHE."""

    supports_decision_requests = True  # DSPy sends Jev questions, not a chat prompt

    def __init__(self):
        # with no key, the run can still replay the answers in CACHE
        self.jev = TypeSafeLM(api_key=os.environ.get("TYPESAFE_API_KEY", "cache-only"))
        self.log: list | None = None  # set to a list to record the requests as Jev receives them

    def complete(self, request):
        sent = json.loads(self.jev.build_request(request, stream=False).body)
        if self.log is not None:
            self.log.append({"state": sent["state"], "questions": sent["questions"]})

        @json_cache
        def jev(state: dict, questions: list, model: str) -> dict:
            """One Jev request, exactly as DSPy built it."""
            answers = self.jev.complete(request).provider_data["typesafe"]["answers"]
            return {"answers": answers}

        result = jev(sent["state"], sent["questions"], model=sent["model"])
        return Response(
            id=None,
            model=sent["model"],
            message=Message.assistant(""),
            finish_reason="stop",
            usage=Usage(),
            provider_data={"typesafe": result},  # where DSPy reads the answers
        )


engine = CachedJev()
# a loop makes thousands of requests, so retry rate-limited ones
dspy.configure(lm=dspy.LM(f"typesafe:{TYPESAFE_MODEL}", engine=engine, cache=False, num_retries=6))
dspy.disable_logging()  # the optimizers below print a progress bar per row otherwise
logging.getLogger("dspy").setLevel(logging.WARNING)

# %% [markdown]
# ## Load the labeled messages
#
# The messages are from [Banking77](https://github.com/PolyAI-LDN/task-specific-datasets)
# (PolyAI, CC BY 4.0), a set of customer messages to a bank. Each message is tagged with one
# of 77 intents, meaning what the customer is asking for. The `banking77_refunds.json` file
# holds 811 of them; the attribution and the changes made are in
# [`DATA_LICENSE.md`](https://github.com/typesafe-ai/typesafe-public-examples/blob/pub-20261228-3d2bec/integrations/dspy/question_tuning/DATA_LICENSE.md).
# The rows labeled yes are every message tagged `request_refund`. The rows labeled no come
# from 8 intents close to a refund request, such as `Refund_not_showing_up` and
# `transaction_charged_twice`, plus a random sample of the other intents. Those close
# intents are the hard part: some of their messages mention refunds but have a different
# intent label.
#
# Each of the 811 rows has a `split` field that puts it in one of three sets, fixed before
# the loop starts:
#
# - 196 **train** rows (`train`), where the loop finds Jev's errors.
# - 196 **validation** rows (`val`), which decide whether a change is kept.
# - 419 **test** rows (`test`), scored only after the loop ends.
#
# A change is built from train errors and judged on validation rows. A change that helps
# only on those train errors doesn't lower the validation score, so it is rejected. The
# test rows play no part in choosing the result, so they show how the tuned question does
# on new messages.


# %%
ROWS = json.loads(download("banking77_refunds.json").read_text())
SPLITS = {name: [r for r in ROWS if r["split"] == name] for name in ("train", "val", "test")}
for name, rows in SPLITS.items():
    print(f"{name:<6}{len(rows):>4} rows, {sum(r['label'] for r in rows):>3} yes")
print()
for r in SPLITS["train"][:4]:
    print(f"{'yes' if r['label'] else 'no':<4} {r['intent']:<28} {r['text']}")


def to_examples(rows: list[dict]) -> list[dspy.Example]:
    """DSPy examples: the label is under the output field's name, as in any DSPy trainset."""
    return [
        dspy.Example(message=r["text"], is_refund=bool(r["label"]), intent=r.get("intent", "")).with_inputs("message")
        for r in rows
    ]


TRAIN, VAL, TEST = (to_examples(SPLITS[name]) for name in ("train", "val", "test"))

# %% [markdown]
# ## Ask the seed question
#
# The [DSPy quickstart](/cookbooks/dspy_quickstart) asks the same refund question. It
# shows how DSPy turns a signature, DSPy's declaration of a task's inputs and outputs, into
# a Jev request. Below, the signature's instructions go to Jev as state, the input field
# `message` holds the customer's message, and the `Noul` output field `is_refund` is the
# question.
#
# DSPy stores the question's text and criteria in `predict.fields`, next to its threshold.
# Together they form one JSON document that the loop can read and write: an `instructions`
# string with the question text, and for each of `true` and `false`, a `what` rule and an
# `examples` list. Because the rule and the examples are separate, the
# LLM can rewrite the rule while the loop manages the examples. The seed question starts
# with empty example lists.


# %%
# The dict form of a DSPy signature: a class with the same two fields and this docstring is
# the same thing.
RefundRequest = dspy.Signature(
    {
        "message": (str, dspy.InputField(desc="the customer's message")),
        "is_refund": (Noul, dspy.OutputField(desc="Does the customer ask for a refund?")),
    },
    "A message that a customer sent to a bank's support chat.",
)

FIELD = "is_refund"
SIDES = ("true", "false")
SEED = {
    "instructions": "Does the customer ask for a refund?",
    "criteria": {
        "true": {"what": "The customer asks for a refund.", "examples": []},
        "false": {"what": "The customer does not ask for a refund.", "examples": []},
    },
}


def to_request(question: dict) -> dict:
    """The question as Jev receives it. A side with no examples is a plain string."""
    criteria = {
        side: dict(c) if c["examples"] else c["what"]
        for side, c in question["criteria"].items()
    }
    return {"instructions": question["instructions"], "criteria": criteria}


def write_question(student: dspy.Predict, question: dict) -> dspy.Predict:
    """A copy of the predictor that asks this question."""
    predict = student.deepcopy()
    config = {k: v for k, v in predict.fields.get(FIELD, {}).items() if k not in ("instructions", "criteria")}
    config.update(to_request(question))
    predict.fields[FIELD] = config
    return predict


def read_question(predict: dspy.Predict) -> dict:
    """The question document back out of a predictor."""
    config = predict.fields.get(FIELD, {})
    criteria = predict.get_criteria(FIELD) or {}
    sides = {}
    for side in SIDES:
        entry = criteria.get(side) or ""
        sides[side] = ({"what": entry, "examples": []} if isinstance(entry, str)
                       else {"what": entry.get("what", ""), "examples": list(entry.get("examples", []))})
    return {"instructions": config.get("instructions") or SEED["instructions"], "criteria": sides}


def answers(predict: dspy.Predict, rows: list[dict]) -> list[float]:
    """Jev's Noul for every row: one request per message, a few at a time."""
    with ThreadPoolExecutor(max_workers=THREADS) as pool:
        return list(pool.map(lambda r: predict(message=r["text"]).is_refund.probability, rows))


def brier(rows: list[dict], nouls: list[float]) -> float:
    """The mean of (Noul - label)². 0 is perfect, and a confident error costs the most."""
    return sum((n - r["label"]) ** 2 for r, n in zip(rows, nouls)) / len(rows)


def accuracy(rows: list[dict], nouls: list[float], threshold: float = 0.5) -> float:
    return sum(int(n >= threshold) == r["label"] for r, n in zip(rows, nouls)) / len(rows)


ask = write_question(dspy.Predict(RefundRequest), SEED)
seed_val = answers(ask, SPLITS["val"])
print(f"seed question on the validation rows: Brier {brier(SPLITS['val'], seed_val):.4f}, "
      f"accuracy {accuracy(SPLITS['val'], seed_val):.3f}")

# %% [markdown]
# The Brier score printed above is the mean of (Noul - label)² over the messages. A score
# of 0 is perfect. Three made-up rows show how it adds up:
#
# | message | label | Noul | Noul - label | squared |
# |---|---:|---:|---:|---:|
# | "I want my money back for this charge" | 1 | 0.95 | -0.05 | 0.0025 |
# | "How do I cancel a purchase?" | 1 | 0.20 | -0.80 | 0.64 |
# | "My refund still hasn't arrived" | 0 | 0.60 | 0.60 | 0.36 |
#
# Brier = (0.0025 + 0.64 + 0.36) / 3 = 0.334. The second row is wrong with a confident
# Noul, and it costs almost twice as much as the third row, which is wrong with a Noul
# nearer 0.5. Accuracy at 0.5 counts each of them as one mistake. The loop tries to lower the
# Brier score, not to raise accuracy, because the Brier score improves whenever a Noul
# moves toward the right answer, even before it crosses 0.5. If Jev
# answered 0.5 for every message, the Brier score would be 0.25.
#
# ## Find the confident errors
#
# Jev answers each train row, and we keep the confident errors: a Noul at or below 0.25 on a
# row labeled yes, or at or above 0.75 on a row labeled no. We call these two ranges, near 0
# and near 1, the tails.


# %%
def tail_errors(rows: list[dict], nouls: list[float], tail: float = TAIL) -> list[dict]:
    """Wrong answers in the tails, most confident first."""
    errors = [
        {**r, "id": i, "noul": n, "kind": "FN" if r["label"] else "FP"}
        for i, (r, n) in enumerate(zip(rows, nouls))
        if int(n >= 0.5) != r["label"] and (n <= tail or n >= 1 - tail)
    ]
    return sorted(errors, key=lambda e: (-abs(e["noul"] - 0.5), e["id"]))


def balanced(errors: list[dict], size: int) -> list[dict]:
    """Up to `size` errors, in equal parts false positives and false negatives, most confident
    first. If one kind has fewer than its half, the other kind fills the rest."""
    picked = [e for kind in ("FP", "FN") for e in [e for e in errors if e["kind"] == kind][: size // 2]]
    rest = [e for e in errors if e not in picked]
    return (picked + rest[: size - len(picked)])[:size]


seed_train = answers(ask, SPLITS["train"])
errors = tail_errors(SPLITS["train"], seed_train)
print(f"{len(errors)} confident errors on {len(SPLITS['train'])} train rows\n")
for e in balanced(errors, 8):
    print(f"{e['kind']} {e['noul']:.2f} {e['intent']:<28} {e['text'][:80]}".rstrip())

# %% [markdown]
# Here, "wrong" means Jev disagrees with the dataset's label. Neither "My order hasn't
# shown up yet, what can I do?" nor "My product was faulty." explicitly asks for a refund,
# but Banking77 labels both `request_refund`. Jev's confident "no" on each counts as a false
# negative: a row labeled yes that Jev answered no. The loop learns to match the labels, so
# check that they describe the behavior you want before you tune against them.
#
# The false negatives (`FN` above) include indirect requests, such as a canceled purchase
# or a faulty product, and questions about the refund policy. The false positives (`FP`),
# rows labeled no that Jev answered yes, include a refund that hasn't arrived and a
# duplicate charge. The question has to make the same distinctions the labels make.
#
# ## Move the errors into the examples
#
# The first kind of step needs no LLM. It takes the most confident false positives and
# false negatives, the same number of each, and adds each message to the yes or the no
# `examples` list, whichever its label says. Jev then answers the validation rows with the
# new question, and the change stays only if the validation Brier score is lower. Every
# example is sent with every later request, so the loop caps the number of examples on
# each side.


# %%
def add_examples(question: dict, errors: list[dict], max_examples: int = MAX_EXAMPLES) -> list[dict]:
    """A false negative is a yes example, a false positive a no example. A full side takes no more."""
    added = []
    for error in errors:
        examples = question["criteria"]["true" if error["label"] else "false"]["examples"]
        if error["text"] not in examples and len(examples) < max_examples:
            examples.append(error["text"])
            added.append(error)
    return added


with_examples = copy.deepcopy(SEED)
add_examples(with_examples, balanced(errors, STEP_EXAMPLES))
print(json.dumps(to_request(with_examples), indent=2, ensure_ascii=False))
val_1 = answers(write_question(ask, with_examples), SPLITS["val"])
kept_examples = brier(SPLITS["val"], val_1) < brier(SPLITS["val"], seed_val)
print(f"\nvalidation Brier {brier(SPLITS['val'], seed_val):.4f} -> {brier(SPLITS['val'], val_1):.4f}: "
      f"{'kept' if kept_examples else 'rejected, the seed question stays the best so far'}")
best_so_far = with_examples if kept_examples else copy.deepcopy(SEED)

# %% [markdown]
# The step was kept, by a small margin: the validation Brier score fell from 0.1051 to
# 0.1036. The question with these four examples is now the best so far, and the next step
# starts from it.
#
# ## Let an LLM rewrite the rules
#
# The second kind of step sends an LLM the current question and some of the messages Jev
# got wrong with it, with Jev's Noul and the correct answer for each. The LLM writes three
# short texts: the question (`instructions`) and its two rules, what counts as yes
# (`criteria.true.what`) and what counts as no (`criteria.false.what`). Jev receives all
# three as part of the Noul question, not as state, with the examples next to them in
# `criteria`. The LLM can't change the examples; only the loop adds them. The loop checks
# each new text and rejects it if it is longer than its limit in `MAX_CHARS` or copies
# wording from a labeled message. When a text is rejected, its field keeps the old text.
#
# The rewrite is a DSPy signature too. It runs on the LLM set in `REFLECTION_LM`, not on
# Jev.


# %%
class RewriteRules(dspy.Signature):
    """You maintain one yes/no question that a classifier answers about a single customer message.
    The classifier returns the probability of yes.

    Labeled example messages are stored apart from your text, in `criteria.true.examples` and
    `criteria.false.examples`. Code maintains those lists. You cannot change them and you must not repeat them.
    Your job is the wording around them: the question, one general rule for what counts as yes, and one
    general rule for what counts as no.

    Study the mistakes and the examples. Find the rule that the labels follow and that the current wording
    misses. Then rewrite the three texts. Describe kinds of situations. Do not quote or paraphrase a specific
    message, and do not mention amounts, merchants, names or dates. Do not add output-format rules: the
    classifier can only return a probability.
    """

    question: str = dspy.InputField(desc="the current question as JSON: instructions, and for yes (true) and no (false) a `what` rule and an `examples` list")
    mistakes: str = dspy.InputField(desc="messages the classifier answered with the current question, with its probability of yes and the correct answer, as JSON")
    diagnosis: str = dspy.OutputField(desc="two sentences: which rule do the labels follow that the current wording misses?")
    new_question: str = dspy.OutputField(desc="the yes/no question, one sentence, at most 30 words")
    counts_as_yes: str = dspy.OutputField(desc="what counts as yes: one general rule, at most 50 words")
    counts_as_no: str = dspy.OutputField(desc="what counts as no: one general rule, at most 50 words")


@json_cache
def rewrite_rules(prompt: str, question: str, mistakes: str, attempt: int, model: str) -> dict:
    """One call to the LLM that rewrites the rules. `prompt` is `str(RewriteRules)`: its instructions and every
    field's description, so an edited prompt runs live. `attempt` makes a retry on the same
    input a new sample."""
    lm = dspy.LM(model, temperature=1.0, max_tokens=16000, cache=False)
    with dspy.context(lm=lm):
        out = dspy.Predict(RewriteRules)(question=question, mistakes=mistakes)
    return {
        "diagnosis": str(out.diagnosis or ""),
        "instructions": str(out.new_question or ""),
        "true_what": str(out.counts_as_yes or ""),
        "false_what": str(out.counts_as_no or ""),
    }


def feedback(error: dict) -> dict:
    """One error, described for the LLM."""
    return {"message": error["text"], "probability_of_yes": round(error["noul"], 2),
            "correct_answer": "yes" if error["label"] else "no",
            "verdict": "false negative" if error["label"] else "false positive", "intent": error["intent"]}


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


class CopyGuard:
    """Finds labeled messages copied into rule text: five words in a row that a message has, or a
    whole message of three or more words. It catches copying. It cannot catch a paraphrase."""

    def __init__(self, messages: list[str]):
        words = [_words(m) for m in messages]
        self.ngrams = {tuple(w[i : i + 5]) for w in words for i in range(len(w) - 4)}
        self.whole = {" ".join(w) for w in words if len(w) >= 3}

    def quoted(self, text: str) -> bool:
        words = _words(text)
        padded = f" {' '.join(words)} "
        return any(tuple(words[i : i + 5]) in self.ngrams for i in range(len(words) - 4)) or any(
            f" {m} " in padded for m in self.whole
        )


GUARD = CopyGuard([r["text"] for r in SPLITS["train"] + SPLITS["val"]])


def apply_rewrite(question: dict, reply: dict, guard: CopyGuard = GUARD) -> list[str]:
    """Put the LLM's three texts into the question. Returns the fields that the guard rejected."""
    rejected = []
    targets = [("instructions", question, "instructions"),
               ("true_what", question["criteria"]["true"], "what"),
               ("false_what", question["criteria"]["false"], "what")]
    for key, holder, field in targets:
        new = " ".join(reply[key].split())
        if not new or len(new) > MAX_CHARS[field] or guard.quoted(new):
            rejected.append(key)
        else:
            holder[field] = new
    return rejected


def mistakes_for_llm(question: dict, rows: list[dict], nouls: list[float]) -> list[dict]:
    """Up to 8 errors: the confident ones first, then the less confident ones. Messages already in the examples are left out."""
    held = {t for side in SIDES for t in question["criteria"][side]["examples"]}
    confident = [e for e in tail_errors(rows, nouls) if e["text"] not in held]
    rest = [e for e in tail_errors(rows, nouls, tail=0.5) if e["text"] not in held and e not in confident]
    return (balanced(confident, STEP_MISTAKES) + rest)[:STEP_MISTAKES]


train_best = answers(write_question(ask, best_so_far), SPLITS["train"])
picked = mistakes_for_llm(best_so_far, SPLITS["train"], train_best)
reply = rewrite_rules(str(RewriteRules), json.dumps(best_so_far, indent=2, ensure_ascii=False),
                      json.dumps([feedback(e) for e in picked], indent=2, ensure_ascii=False), 0,
                      model=REFLECTION_LM)
rewritten = copy.deepcopy(best_so_far)
rejected = apply_rewrite(rewritten, reply)
print(f"diagnosis: {reply['diagnosis'].strip()}\n")
print("question: ", rewritten["instructions"])
print("yes when: ", rewritten["criteria"]["true"]["what"])
print("no when:  ", rewritten["criteria"]["false"]["what"])
print(f"rejected by the guard: {rejected or 'none'}")
val_2 = answers(write_question(ask, rewritten), SPLITS["val"])
val_best = val_1 if kept_examples else seed_val
print(f"\nvalidation Brier {brier(SPLITS['val'], val_best):.4f} -> {brier(SPLITS['val'], val_2):.4f}")

# %% [markdown]
# The rewritten rules say which kinds of message the labels count as yes and which
# as no. A cancellation, a return or a question about the refund policy counts as yes. A
# disputed, unauthorized or duplicate charge, or a question about a refund already
# requested, counts as no. With these rules, the validation Brier score fell from 0.1036 to
# 0.0262.
#
# ## Run the loop
#
# We wrap the two kinds of step in a DSPy optimizer, `TailTune`, so the loop works like
# any other DSPy optimizer: `compile()` takes a predictor (the `dspy.Predict` that asks the
# question) and labeled examples, and returns a new predictor. GEPA, one of DSPy's built-in
# prompt optimizers, runs with Jev but doesn't do this job: it rewrites the signature's
# instructions, which Jev receives as state, and leaves the question and its criteria
# unchanged. The name `TailTune` comes from the errors it learns from, the confident errors
# in the tails.
#
# Each step starts from the best question so far, and the steps alternate: examples, rules,
# examples, rules. A rules step gives the LLM a few errors, the confident ones first, then
# less confident ones if there aren't enough. The loop stops after `PATIENCE` steps in a
# row with no gain on the validation rows, or at a step limit.
#
# ```mermaid
#  %%{init: {"fontFamily": "Inter, sans-serif", "flowchart": {"rankSpacing": 35, "wrappingWidth": 300, "subGraphTitleMargin": {"top": 8, "bottom": 36}}}}%%
# flowchart LR
#     best["best question<br/>so far"]
#     subgraph train["Jev: train rows"]
#         q1["<b>Noul:</b> best<br/>question"]
#     end
#     change["<b>code:</b> add criteria examples<br/>or <b>LLM:</b> rewrite the rules"]
#     subgraph val["Jev: validation rows"]
#         q2["<b>Noul:</b> new<br/>question"]
#     end
#     %% Edges end on the questions, not the boxes: edges into the boxes let the loop-back
#     %% edge reverse the layout.
#     best --> q1
#     q1 -- "confident<br/>errors" --> change
#     change --> q2
#     q2 -. "keep if validation<br/>Brier is lower,<br/>then repeat" .-> best
# ```
#
# Jev answers every question in the loop. The LLM only rewrites the question and its two
# rules.


# %%
class TailTune(Teleprompter):
    """A DSPy optimizer for the text of a Noul question: its instructions, its two rules and its
    examples. It alternates an examples step and a rules step."""

    def __init__(self, *, steps: int = STEPS, patience: int = PATIENCE):
        super().__init__()
        self.steps, self.patience = steps, patience
        self.report: dict = {}

    def compile(self, student: dspy.Predict, *, trainset: list, valset: list) -> dspy.Predict:
        train = [{"text": e.message, "label": int(e.is_refund), "intent": getattr(e, "intent", "")} for e in trainset]
        val = [{"text": e.message, "label": int(e.is_refund)} for e in valset]
        if not train or not val:
            raise ValueError("trainset and valset must both contain labeled examples")
        if {r["text"] for r in train} & {r["text"] for r in val}:
            raise ValueError("trainset and valset must not share a message")
        guard = CopyGuard([r["text"] for r in train + val])

        def val_brier(question: dict) -> float:
            return brier(val, answers(write_question(student, question), val))

        seed = read_question(student)
        scored = [{"question": seed, "val_brier": val_brier(seed), "parent": None, "step": {}}]
        best, seen, calls, no_gain = 0, {json.dumps(seed)}, 0, 0
        offered: dict[int, set[str]] = {}  # question -> train messages already tried on it as examples
        attempts: dict[str, int] = {}
        for turn in range(1, self.steps + 1):
            if no_gain >= self.patience:
                break
            parent = scored[best]["question"]
            nouls = answers(write_question(student, parent), train)
            held = {t for side in SIDES for t in parent["criteria"][side]["examples"]}
            room = lambda e: len(parent["criteria"]["true" if e["label"] else "false"]["examples"]) < MAX_EXAMPLES
            tried = offered.setdefault(best, set())
            errors = [e for e in tail_errors(train, nouls) if e["text"] not in held]
            fresh = [e for e in errors if e["text"] not in tried and room(e)]
            kind = "examples" if turn % 2 else "rules"
            if kind == "examples" and not fresh:
                kind = "rules"
            question = copy.deepcopy(parent)
            step = {"turn": turn, "kind": kind, "confident_errors": len(errors)}
            if kind == "examples":
                chosen = balanced(fresh, STEP_EXAMPLES)
                tried.update(e["text"] for e in chosen)
                step["added"] = len(add_examples(question, chosen))
            else:
                chosen = mistakes_for_llm(parent, train, nouls)
                if not chosen:
                    break  # no error is left on the train rows
                inputs = (json.dumps(parent, indent=2, ensure_ascii=False),
                          json.dumps([feedback(e) for e in chosen], indent=2, ensure_ascii=False))
                attempt = attempts[inputs] = attempts.get(inputs, -1) + 1  # a retry is a new sample
                reply = rewrite_rules(str(RewriteRules), *inputs, attempt, model=REFLECTION_LM)
                calls += 1
                step["rejected"] = apply_rewrite(question, reply, guard)
            no_gain += 1
            if json.dumps(question) in seen:
                continue  # nothing changed, or this question was scored before
            seen.add(json.dumps(question))
            scored.append({"question": question, "val_brier": val_brier(question), "parent": best, "step": step})
            if scored[-1]["val_brier"] < scored[best]["val_brier"]:
                best, no_gain = len(scored) - 1, 0
        self.report = {"candidates": scored, "best": best, "llm_calls": calls}
        return write_question(student, scored[best]["question"])


def kept_steps(report: dict) -> list[int]:
    """The questions the loop kept, from the seed to the best: each was the best when the next was made."""
    kept, index = [], report["best"]
    while index is not None:
        kept.append(index)
        index = report["candidates"][index]["parent"]
    return kept[::-1]


def describe(candidate: dict) -> str:
    step = candidate["step"]
    if not step:
        return "seed"
    if step["kind"] == "examples":
        return f"+{step['added']} examples"
    return "LLM rewrote the rules" + (f" ({len(step['rejected'])} texts rejected)" if step["rejected"] else "")


def print_journal(report: dict) -> None:
    kept = set(kept_steps(report))
    for i, c in enumerate(report["candidates"]):
        print(f"question {i:>2}  step {c['step'].get('turn', 0):>2}  validation Brier {c['val_brier']:.4f}  "
              f"{describe(c):<42} {'kept' if i in kept else ''}".rstrip())


optimizer = TailTune()
tuned = optimizer.compile(ask, trainset=TRAIN, valset=VAL)
print_journal(optimizer.report)
print(f"\n{optimizer.report['llm_calls']} LLM calls")

# %% [markdown]
# The loop kept two changes: the four examples at step 1 and the rewrite at step 2. Step 3
# added more examples and step 4 rewrote the rules again, and neither lowered the
# validation Brier score. After those two steps in a row with no gain, the loop stopped,
# having made two LLM calls. The second rewrite scored 0.1674, against 0.0262 for the
# question it started from. A single LLM rewrite can make the question worse, and the
# validation check rejects it when it does.
#
# ## Fit the threshold
#
# The threshold is a cutoff: your code treats a Noul at or above it as yes. It starts at
# 0.5. The best value can change when the question changes, so fit it again after tuning.
# For example, a Noul of 0.70 means yes at a threshold of 0.5, but no at a threshold of
# 0.80. This threshold is separate from the cutoffs that pick out confident errors, and
# fitting it doesn't rerun the loop.
#
# DSPy's optimizer for fitting the threshold is
# [`ReAnchor`](https://dspy.ai/current/api/experimental/ReAnchor/). Where `TailTune`
# changes the text of a question, ReAnchor changes its number: the threshold of a `Noul`.
# It picks it by scoring labeled examples with a metric. Here the metric is whether the
# yes/no decision matches the label. ReAnchor keeps the default threshold of 0.5 unless
# another threshold improves accuracy and passes a cross-validation check. That check
# divides the validation rows into groups, fits a threshold on all but one group, and tests
# it on the group left out. ReAnchor changes only the threshold in `predict.fields`, so the
# Nouls and the Brier score stay the same.
#
# ReAnchor picks the threshold with the best accuracy. The right threshold for your app
# depends on what a mistake costs: raise it when acting on a wrong yes is expensive, and
# lower it when missing a real yes is expensive.


# %%
def decision_is_correct(gold, pred, trace=None) -> float:
    return float(bool(pred.is_refund.value) == bool(gold.is_refund))


with contextlib.redirect_stdout(io.StringIO()):  # ReAnchor prints a progress bar per group
    final = ReAnchor(
        # CachedJev caches every answer, which ReAnchor can't see
        metric=decision_is_correct, num_threads=THREADS, require_cache=False
    ).compile(tuned, trainset=VAL)
THRESHOLD = final.fields[FIELD].get("threshold", 0.5)
print(f"threshold: {THRESHOLD:.2f}")
if THRESHOLD != 0.5:  # the rows whose decision the fitted threshold changes
    tuned_val = answers(tuned, SPLITS["val"])
    between = [r["label"] for r, n in zip(SPLITS["val"], tuned_val) if 0.5 <= n < THRESHOLD]
    print(f"validation rows with a Noul from 0.5 up to {THRESHOLD:.2f}: {len(between) - sum(between)} no, {sum(between)} yes")

# %% [markdown]
# ReAnchor raised the threshold to 0.80. With the tuned question, 3 validation rows got a
# Noul from 0.5 up to 0.80, and all 3 are labeled no. At 0.5 they count as yes, which is
# wrong; at 0.80 they count as no, which is correct.
#
# ## Score the kept questions on the test rows
#
# The loop never saw the 419 test rows. We score each kept question on the test rows, to
# check that the gain on the validation rows holds up on rows that played no part in
# choosing the changes.
#
# In the chart, the orange points are the validation scores of the five questions the loop
# scored, the seed and one per step: filled if the loop kept the question, hollow if it
# rejected it. The blue line shows the test scores of the kept questions. Every step starts
# from the best question so far, so a higher point after the best one is a rejected change,
# not a step that undid the gain.


# %%
import matplotlib.pyplot as plt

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


def style(ax, p: dict) -> None:
    ax.set_facecolor(p["surface"])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(p["axis"])
    ax.tick_params(colors=p["muted"], labelcolor=p["ink2"], labelsize=9)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=p["grid"], linewidth=0.8)


def scores(question: dict) -> dict:
    """Brier, accuracy and confident errors of one question on the validation and the test rows."""
    out = {}
    for name in ("val", "test"):
        rows = SPLITS[name]
        nouls = answers(write_question(ask, question), rows)
        confident = [(r, n) for r, n in zip(rows, nouls) if n <= TAIL or n >= 1 - TAIL]
        out[name] = {"brier": brier(rows, nouls), "accuracy": accuracy(rows, nouls), "nouls": nouls,
                     "confident": len(confident), "confident_errors": sum(int(n >= 0.5) != r["label"] for r, n in confident)}
    return out


report = optimizer.report
candidates, kept_ids = report["candidates"], kept_steps(report)
kept = [(describe(candidates[i]), scores(candidates[i]["question"])) for i in kept_ids]
print(f"{'kept question':<28}{'validation Brier':>18}{'test Brier':>12}{'test acc.':>10}{'confident and wrong':>21}")
for edit, s in kept:
    wrong = f"{s['test']['confident_errors']} of {s['test']['confident']}"
    print(f"{edit:<28}{s['val']['brier']:>18.4f}{s['test']['brier']:>12.4f}{s['test']['accuracy']:>10.3f}{wrong:>21}")
at_threshold = accuracy(SPLITS["test"], kept[-1][1]["test"]["nouls"], THRESHOLD)
print(f"\ntest accuracy of the final question at the fitted threshold {THRESHOLD:.2f}: {at_threshold:.3f}")


def short(candidate: dict) -> str:
    step = candidate["step"]
    return "seed" if not step else f"+{step['added']} examples" if step["kind"] == "examples" else "rewrite"


def draw_chart(p: dict):
    """Every scored question's validation Brier, and the kept questions' test Brier."""
    fig, ax = plt.subplots(figsize=(6.5, 3.6), facecolor=p["surface"])
    style(ax, p)
    val_scores = [c["val_brier"] for c in candidates]
    ax.scatter(range(len(candidates)), val_scores, s=48, zorder=2, edgecolors=p["orange"], linewidths=2,
               facecolors=[p["orange"] if i in kept_ids else p["surface"] for i in range(len(candidates))],
               label="validation rows: every question scored (filled: kept)")
    ax.plot(kept_ids, [s["test"]["brier"] for _, s in kept], color=p["blue"], linewidth=2, marker="o",
            markersize=7, zorder=3, label="test rows: the kept questions")
    for i, (_, s) in zip(kept_ids, kept):
        ax.annotate(f"{s['test']['brier']:.3f}", (i, s["test"]["brier"]), xytext=(0, 9),
                    textcoords="offset points", color=p["ink2"], fontsize=8.5, ha="center")
    ax.set_xticks(range(len(candidates)), [f"{i}: {short(c)}" for i, c in enumerate(candidates)], fontsize=8.5)
    ax.set_xlabel("step", color=p["ink2"], fontsize=9)
    ax.set_ylim(0, max(val_scores) * 1.45)
    ax.set_ylabel("Brier score (lower is better)", color=p["ink2"], fontsize=9)
    best = candidates[report["best"]]
    ax.set_title(f"The {short(best)} at step {best['step']['turn']} cut the validation Brier score from "
                 f"{candidates[best['parent']]['val_brier']:.2f} to {best['val_brier']:.2f}; no later step beat it",
                 loc="left", color=p["ink"], fontsize=10.5)
    ax.legend(frameon=False, labelcolor=p["ink2"], fontsize=8.5, loc="upper left")
    fig.tight_layout()
    return fig


# The docs build sets COOKSAFE_RENDER and also draws a dark copy.
for theme in ("light", "dark") if os.environ.get("COOKSAFE_RENDER") else ("light",):
    fig = draw_chart(CHART_PALETTES[theme])
    display(fig, metadata={"theme": theme})
    plt.close(fig)

# %% [markdown]
# On the test rows, the two kept changes cut the Brier score from 0.1073 to 0.0256, raised
# accuracy at 0.5 from 0.862 to 0.976, and cut confident errors from 42 of 387 to 2 of 386.
# The examples alone moved the Brier score only to 0.1040; the rewrite made most of the
# gain. ReAnchor's threshold of 0.80 raised the final question's test accuracy from 0.976
# to 0.981.
#
# The final question's validation and test Brier scores are within 0.001 of each other, so
# the changes picked on the validation rows held up on rows the loop never saw. The two
# rejected questions have only validation scores, because only kept questions are scored
# on the test rows. The validation rows picked both the question and the threshold, so the
# test scores are the fair estimate of how the question does on new messages.
#
# ## Add side questions
#
# The tuned question holds several separate rules in one question. A question that weighs
# several factors can also be split: [ask each factor as its own
# question](/introduction#atomic-questions-composed-in-code) and combine the answers in
# code.
#
# [SideQuestions](https://github.com/cmpnd-ai/dspy-side-questions), a DSPy optimizer from
# Cmpnd, does that from the labels. It leaves the question as written and has an LLM write
# more yes/no questions about the same message, called side questions. Jev answers them all
# in one request, each as a separate judgment, and a regression fitted on the train rows
# combines the judgments into one probability.
#
# We run it on the seed question and on the tuned question, with the train and validation
# rows the loop used and the same LLM. `closeness` scores a row by its squared error, so
# SideQuestions works toward a lower Brier score, as the loop does. It holds back half the
# validation rows, and returns the side questions only if they score better on those rows
# than the question alone.


# %%
ask_llm = llm_proposer(dspy.LM(REFLECTION_LM, temperature=1.0, max_tokens=16000, cache=False))


def propose(original, current, weights, examples, max_questions, task_context=""):
    """Has the LLM write side questions, and saves its reply in CACHE."""

    @json_cache
    def side_questions(question: dict, so_far: list, shown: list, max_questions: int, model: str) -> list:
        return ask_llm(original, current, weights, examples, max_questions, task_context)

    # the fitted numbers stay out of the cache key: they can differ in the last digit between machines
    keep = ("item", "correct_answer", "reader_answer", "answers_to_your_questions")
    shown = [{k: example[k] for k in keep} for example in examples]
    return side_questions(asdict(original), [q.instructions for q in current], shown, max_questions,
                          model=REFLECTION_LM)


def closeness(gold, pred, trace=None) -> float:
    """1 minus the row's squared error, so a higher mean is a lower Brier score."""
    return 1 - (pred.is_refund.probability - float(gold.is_refund)) ** 2


def add_side_questions(student: dspy.Predict):
    """The student with side questions, or unchanged if they don't help, and the optimizer's report."""
    side = SideQuestions(closeness, questions_proposer=propose, num_threads=THREADS)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        program = side.compile(student, trainset=TRAIN, valset=VAL)
    return program, side.report


print(f"{'question':<26}{'side questions kept':>20}{'test Brier':>12}{'test acc.':>10}")
with_side = {}
for name, student in (("seed", ask), ("tuned", tuned)):
    with_side[name], side_report = add_side_questions(student)
    side = side_report["questions"]
    for label, predictor, count in ((name, student, ""), (f"{name} + side questions", with_side[name], len(side))):
        nouls = answers(predictor, SPLITS["test"])
        print(f"{label:<26}{count:>20}{brier(SPLITS['test'], nouls):>12.4f}{accuracy(SPLITS['test'], nouls):>10.3f}")
    for q in side:
        print(f"    {q['instructions']}")

# %% [markdown]
# On the seed question, SideQuestions kept seven side questions and reached about the tuned
# question's score: a test Brier score of 0.0237 against 0.0256, and accuracy of 0.974
# against 0.976. On the tuned question it kept none, because none scored better on the
# held-back rows. A check like it on the validation rows rejected the loop's second
# rewrite.
#
# Three test messages show how the judgments combine. For each one, the code prints Jev's
# answer to the seed question alone, every side question that Jev answered yes to, and the
# combined answer.


# %%
def side_answers(program, message: str) -> dict[str, float]:
    """Jev's answer to each side question for one message, before the regression combines them."""
    asked = dspy.Predict(program.expanded_signature())
    asked.fields = dict(program.fields)
    out = asked(message=message)
    return {q.instructions: getattr(out, q.name).probability for q in program.questions}


SHOWN = [
    "I asked for a refund last week but nothing has happened yet, can you help me please?",
    "Hello. I just noticed I was charged two times for a restaurant I visited this week. "
    "Can you reverse the additional charge?",
    "I am interested in cancelling a purchase",
]
labels = {row["text"]: row["label"] for row in SPLITS["test"]}
for message in SHOWN:
    print(f'"{message}"')
    print(f"    {ask(message=message).is_refund.probability:.2f}  seed question alone")
    said_yes = {q: p for q, p in side_answers(with_side["seed"], message).items() if p >= 0.5}
    for question, noul in said_yes.items():
        print(f"    {noul:.2f}  side question: {question}")
    if not said_yes:
        print("          no side question answered yes")
    print(f"    {with_side['seed'](message=message).is_refund.probability:.2f}  combined")
    print(f"          labeled {'yes' if labels[message] else 'no'}\n")

# %% [markdown]
# In the first two messages the seed question alone says yes, and a side question catches a
# case that the bank's labels count as no: a refund that hasn't arrived, and a duplicate
# charge. The second message does ask the bank for money back, and Jev says yes to that
# side question too, but the duplicate charge decides it. In the third message Jev says yes
# to no side question, and the combined answer is yes. The tuned question's rewritten rules
# name the same cases.
#
# The tuned question makes the whole decision in one answer, with every rule written into
# its criteria. With side questions, Jev makes eight separate judgments per message, one
# per question, and a regression combines them into the decision. The regression runs in
# the DSPy program with the fitted weights, so its `probability` is the regression's
# output, and the result can't be sent as a plain Jev request from another client.
#
# Each judgment can also be used on its own. A yes to the side question about an
# unauthorized charge could send the message to the fraud team. The tuned question only
# says that the message isn't a refund request.
#
# ## Save the tuned question
#
# The result is one System One question, with the rules the LLM wrote and the four examples
# from step 1. The examples stay in their own field so that your code controls them: it
# maintains the lists, caps their length, and can swap in different examples per customer.
#
# To keep it in DSPy, save it with `final.save("refund_detector.json")`. The file is a
# plain DSPy program, threshold included. Load it back with
# `dspy.Predict(RefundRequest).load(...)`, which needs none of this cookbook's optimizer
# code. Before the loaded predictor answers live, configure it with
# `dspy.LM(f"typesafe:{TYPESAFE_MODEL}")`.
#
# To use it outside DSPy, remove `threshold` from the JSON below and send the rest as the
# question of a `system_one` request. The threshold isn't an API field, so your code
# applies it: treat a returned `noul` at or above the saved value as yes.


# %%
TUNED = read_question(final)
print(json.dumps({"type": "noul", **to_request(TUNED), "threshold": THRESHOLD}, indent=2, ensure_ascii=False))

# %% [markdown]
# ## Open it in the playground
#
# The link opens the playground with one test message and the tuned question:
#
# - **State** has DSPy's task instructions, and the customer message under
#   `inputs.message`. Change that message to try your own.
# - **Questions** has `is_refund`: the tuned question and its yes/no criteria. Each side
#   holds its rule under `what` and the kept examples under `examples`.
# - **Response**, after you run the request, has `answers.is_refund.noul`.
#
# The playground returns the Noul with no threshold applied. ReAnchor's threshold from this
# run is 0.80, so read a Noul of 0.80 or more as yes.

# %%
engine.log = []
final(message=SPLITS["test"][0]["text"])
request = engine.log[0]
engine.log = None
playground_link = make_playground_link(request["state"], request["questions"])
display(Markdown(f"🔗 [Open in the TypeSafe playground]({playground_link})"))
