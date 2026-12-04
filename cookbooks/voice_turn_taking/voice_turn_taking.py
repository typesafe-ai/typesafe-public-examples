# /// script
# requires-python = ">=3.10"
# dependencies = ["deepgram-sdk>=7.19.0", "typesafe-sdk>=0.7.6,<0.8.0", "ipython", "matplotlib",
#                 "cooksafe>=0.3.0,<0.4.0"]
# ///

# %% [markdown]
# # Voice-agent turn-taking with Deepgram Flux
#
# [Deepgram Flux][flux] transcribes what a caller says to a voice agent and tells the agent
# when each turn ends, meaning the caller has stopped and expects a reply. It decides from
# what the caller said and how they said it.
#
# Flux doesn't see the agent's question, so it ends the turn whenever a sentence sounds
# finished. Asked for a full name, a caller says "Daniel", pauses, then says "Walker". Flux
# ends the turn after "Daniel", and the agent starts talking while the caller is still
# answering. A caller who says "Wait a second, hold on, let me go find it" gets cut off the
# same way.
#
# In this cookbook, we give Jev the agent's question along with the caller's words, and ask
# it three `Noul` questions in one request:
#
# - `complete`: has the caller given everything the agent asked for?
# - `asks_agent`: is the caller waiting for the agent to answer them?
# - `wants_time`: has the caller asked the agent to wait?
#
# We call the higher of the first two answers p(finished): the probability that the caller
# has finished. A caller who asks the agent a question counts as finished.
#
# Flux sends two end-of-turn signals, and the agent asks Jev only when one arrives. Flux
# sends `EagerEndOfTurn` when it's moderately sure the caller has finished. If Jev says they
# have, the agent replies right away. Flux sends `EndOfTurn` when it ends the turn. If Jev
# says the caller hasn't finished, the agent keeps listening, and for longer if the caller
# asked to wait.
#
# ```mermaid
#   %%{init: {"fontFamily": "Inter, sans-serif", "flowchart": {"rankSpacing": 35, "wrappingWidth": 300, "subGraphTitleMargin": {"top": 12, "bottom": 36}}}}%%
# flowchart LR
#     flux["Flux signals<br/>the end of a turn"]
#     ask["agent's question"]
#
#     subgraph jev["one Jev request: <b>Nouls</b>"]
#         direction TB
#         complete["complete?"]
#         asks["asks the agent?"]
#         time["wants time?"]
#         complete ~~~ asks ~~~ time
#     end
#
#     flux -- "caller's words" --> jev
#     ask --> jev
#     jev -- "three probabilities" --> check{"<b>which signal,<br/>what p(finished)?</b><br/>your code"}
#     check green_early@-->|"EagerEndOfTurn,<br/>high"| early["end the turn now<br/>and reply"]
#     check -->|"EagerEndOfTurn,<br/>low or middle"| wait["wait for<br/>EndOfTurn"]
#     check green_reply@-->|"EndOfTurn,<br/>middle or high"| reply["reply"]
#     check orange_hold@-->|"EndOfTurn,<br/>low"| hold["keep listening"]
#     %% Branch colours (styles.css): node classes and green_/blue_/purple_/orange_ edge ids.
#     class early,reply neonGreen
#     class hold neonOrange
# ```
#
# We replayed 18 spoken answers to the questions a bank asks to check who is calling.
# Flux alone cut off 9 callers, and Flux with Jev cut off none. On answers given without a
# pause, the agent with Jev replied a median of 1.03 s after the caller's last word,
# compared with 0.72 s with Flux alone.
#
# You end up with two functions to call from the code that reads Flux's messages:
# `end_turn_early()` at `EagerEndOfTurn` and `hold_for()` at `EndOfTurn`.
#
# [flux]: https://developers.deepgram.com/docs/flux/quickstart

# %% [markdown]
# ## Setup
#
# Requires Python 3.10 or later.
#
# ```bash wrap
# pip install 'deepgram-sdk>=7.19.0' 'typesafe-sdk>=0.7.6,<0.8.0' ipython matplotlib 'cooksafe>=0.3.0,<0.4.0'
# ```
#
# With uv, `uv run voice_turn_taking.py` installs the dependencies for you.
#
# The Deepgram SDK streams the audio clips to Flux in real time. Run the code in a Jupyter
# notebook to see the tables and the chart.
#
# The code downloads the saved Flux messages and Jev answers into
# `voice_turn_taking_cache.json`, so it runs as published without an API key; to run live,
# set `DOWNLOAD_CACHE = False` and delete that file. To change a request, set
# `TYPESAFE_API_KEY` for Jev and `DEEPGRAM_API_KEY` for Flux; in Colab, add them in the
# Secrets panel.
#
# The numbers on this page came from `jev-1.14.0` and Deepgram's `flux-general-en`, run on
# 2026-11-26.

# %%
import asyncio
import json
import os
import statistics
import urllib.request
import wave
import zipfile
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
from cooksafe import JsonCache, make_playground_link
from deepgram import AsyncDeepgramClient
from IPython.display import Markdown, display
from typesafe_sdk import Noul, NoulCriteria, TypeSafeClient, TypeSafeError

TYPESAFE_MODEL = "jev-1.14.0"  # the page's model; "jev-latest" runs the newest, live
FLUX_MODEL = "flux-general-en"  # Deepgram's English Flux model
EOT_THRESHOLD = 0.7  # Flux's default
EAGER_EOT_THRESHOLD = 0.5  # Flux sends no EagerEndOfTurn unless this is set
EOT_TIMEOUT_MS = 5_000  # Flux's default

END_EARLY_AT = 0.8  # at EagerEndOfTurn, p(finished) at or above this ends the turn now
HOLD_BELOW = 0.3  # at EndOfTurn, p(finished) below this holds instead of replying
WANTS_TIME_AT = 0.7  # wants_time at or above this: the caller asked to wait
WAIT_FOR_CALLER_S = 30  # longer than the longest "hold on" silence in the clips, 20 s
CUT_OFF_S = 0.15  # a reply this close before the last word is not a cut-off
FLUX_WORKERS = 4  # streams at once; each one runs in real time

EXAMPLES = (
    "https://raw.githubusercontent.com/typesafe-ai/typesafe-public-examples/pub-20261202-9f7233/"
    "cookbooks/voice_turn_taking"
)


def download(name: str) -> Path:
    """Fetch one of this cookbook's files from typesafe-public-examples unless it is on disk."""
    path = Path(name)
    if not path.exists():
        urllib.request.urlretrieve(f"{EXAMPLES}/{name}", path)
    return path


# The keys this cookbook uses. In Colab, keys saved in the Secrets panel are copied in here.
KEYS = ["TYPESAFE_API_KEY", "DEEPGRAM_API_KEY"]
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
CACHE = Path("voice_turn_taking_cache.json")
# True fills CACHE with the published answers, so the run makes no requests. To run
# live, set it to False and delete CACHE; a CACHE already on disk is never overwritten.
DOWNLOAD_CACHE = True
if DOWNLOAD_CACHE:
    download(CACHE.name)
json_cache = JsonCache(CACHE)

# %% [markdown]
# ## Load the spoken answers
#
# The agent asks a caller seven questions to check who they are: name, account number, date
# of birth, phone number, address, card number, and the reason for the call. Each of the 18
# clips is one answer, made with ElevenLabs text-to-speech in one British English voice.
#
# Ten answers are ordinary: nine complete answers, and one question back to the agent,
# "Sorry. Which account holder?", where the caller pauses for 1.2 s after "Sorry.". In five,
# the caller pauses partway, after words that could end the answer. In three, the caller asks
# the agent to wait, then is silent for 12 to 20 seconds while finding something. Each pause
# is silence of a set length, and the clips have no background noise, so the cut-offs below
# come from what the callers said and where they paused.
#
# For each clip, `calls.json` holds the agent's question, a plain description of a complete
# answer to it, and the time, in seconds, when the caller's last word ends.

# %%
CALLS = json.loads(download("calls.json").read_text())
with zipfile.ZipFile(download("clips.zip")) as archive:
    archive.extractall()
BY_ID = {c["id"]: c for c in CALLS}

for call in CALLS:
    print(f"{call['id']:<20}{call['kind']:<16}{call['script']}")

# %% [markdown]
# ## Stream each answer to Flux
#
# Flux sends a `TurnInfo` message with one of these events as it listens:
#
# - `StartOfTurn` when the caller starts speaking.
# - `Update` about every quarter of a second, with the transcript so far and an end-of-turn
#   confidence: how sure Flux is, from 0 to 1, that the caller has finished.
# - `EagerEndOfTurn` when the confidence passes `eager_eot_threshold`, meaning Flux is
#   moderately sure. If the caller keeps talking, `TurnResumed` follows.
# - `EndOfTurn` when the confidence passes `eot_threshold`, or after `eot_timeout_ms` of
#   silence.
#
# An agent built on Flux alone replies at `EndOfTurn`. We stream each clip to Flux at the
# pace it was spoken, as a caller's audio arrives on a live call. For each message Flux sends
# back, we record how many seconds of audio we had sent when it arrived.

# %%
SAMPLE_RATE = 16_000  # the clips are 16 kHz mono, 16-bit
CHUNK = 2_560  # 80 ms of audio, the chunk size Deepgram recommends for Flux


def read_audio(call: dict) -> bytes:
    with wave.open(f"clips/{call['id']}.wav") as clip:
        return clip.readframes(clip.getnframes())


@json_cache
def flux_events(
    audio_sha256: str,
    path: str,
    eot_threshold: float,
    eager_eot_threshold: float,
    eot_timeout_ms: int,
    model: str,
) -> list[dict]:
    """Stream one clip to Flux at real-time pace, then silence until Flux ends the turn, and
    keep every TurnInfo message with the second of audio sent when it arrived."""
    with wave.open(path) as clip:
        audio = clip.readframes(clip.getnframes())
    seconds = lambda sent: round(sent / (2 * SAMPLE_RATE), 3)  # noqa: E731
    give_up = seconds(len(audio)) + eot_timeout_ms / 1000 + 60

    def turn_open(events: list[dict]) -> bool:
        signals = [e["event"] for e in events if e["event"] != "Update"]
        return not signals or signals[-1] != "EndOfTurn"

    async def stream() -> list[dict]:
        client = AsyncDeepgramClient(api_key=os.environ.get("DEEPGRAM_API_KEY", "cache-only"))
        events, sent = [], 0
        async with client.listen.v2.connect(
            model=model,
            encoding="linear16",
            sample_rate=SAMPLE_RATE,
            eot_threshold=eot_threshold,
            eager_eot_threshold=eager_eot_threshold,
            eot_timeout_ms=eot_timeout_ms,
        ) as flux:

            async def listen():
                async for message in flux:
                    if getattr(message, "type", None) == "TurnInfo":
                        events.append({
                            "event": message.event,
                            "transcript": message.transcript or "",
                            "confidence": round(message.end_of_turn_confidence or 0, 3),
                            "heard_at": seconds(sent),
                        })

            listener = asyncio.create_task(listen())
            loop = asyncio.get_running_loop()
            start = loop.time()
            while sent < len(audio) or (turn_open(events) and seconds(sent) < give_up):
                chunk = audio[sent : sent + CHUNK] if sent < len(audio) else bytes(CHUNK)
                await flux.send_media(chunk)
                sent += CHUNK
                await asyncio.sleep(max(0, start + seconds(sent) - loop.time()))
            await flux.send_close_stream()
            await asyncio.wait([listener], timeout=5)
            listener.cancel()
        return events

    return asyncio.run(stream())


def stream_to_flux(call: dict, eot_threshold: float, eot_timeout_ms: int) -> list[dict]:
    path = f"clips/{call['id']}.wav"
    return flux_events(
        sha256(read_audio(call)).hexdigest(),
        path,
        eot_threshold,
        EAGER_EOT_THRESHOLD,
        eot_timeout_ms,
        model=FLUX_MODEL,
    )


def stream_all(eot_threshold: float, eot_timeout_ms: int) -> dict[str, list[dict]]:
    with ThreadPoolExecutor(max_workers=FLUX_WORKERS) as pool:
        streams = pool.map(lambda c: stream_to_flux(c, eot_threshold, eot_timeout_ms), CALLS)
        return dict(zip((c["id"] for c in CALLS), streams))


FLUX = stream_all(EOT_THRESHOLD, EOT_TIMEOUT_MS)


def show_events(call_id: str) -> None:
    for e in FLUX[call_id]:
        if e["event"] != "Update":
            print(f"{e['heard_at']:6.2f}s  {e['event']:<15}{e['confidence']:5.2f}  {e['transcript']}")


show_events("11-name-pause")

# %% [markdown]
# Flux sent `EndOfTurn` 1.52 s into the clip, with "Daniel." as the transcript. Its
# confidence was 0.78, above the default `eot_threshold` of 0.7. The caller started
# speaking again at 3.84 s, so an agent that replied at the first `EndOfTurn` cut them off.
#
# ## Ask Jev whether the answer is finished
#
# The state sent to Jev has three fields: the agent's question, a plain description of a
# complete answer, and what the caller has said so far. The description is how Jev knows
# that "Daniel" is only half of a full name, while "Yes." is a complete answer to a
# yes-or-no question.


# %%
def noul(instructions: str, yes: str, no: str) -> Noul:
    return Noul(instructions=instructions, criteria=NoulCriteria(true=yes, false=no))


QUESTIONS = {
    "complete": noul(
        "Has the caller finished giving everything described in `a_complete_answer_is` in "
        "`caller_said`?",
        yes="The caller has given everything described in `a_complete_answer_is` in full",
        no="The caller stopped part-way through, or said they would answer in a moment",
    ),
    "asks_agent": noul(
        "Is the caller waiting for the agent to answer them at the end of `caller_said`?",
        yes="The caller asks the agent a question, or asks it to repeat something",
        no="The caller gives details, or asks for a moment to find something",
    ),
    "wants_time": noul(
        "Has the caller asked the agent to wait in `caller_said`?",
        yes="The caller asks for a moment to find or check something",
        no="The caller gives details, or asks the agent a question",
    ),
}


def as_json(questions: dict) -> str:
    return json.dumps(
        {k: q.model_dump(mode="json", exclude_none=True) for k, q in questions.items()},
        sort_keys=True,
    )


def turn_state(call: dict, caller_said: str) -> dict:
    return {
        "agent_asked": call["agent_asked"],
        "a_complete_answer_is": call["complete_answer"],
        "caller_said": caller_said,
    }


JEV_SECONDS = []  # seconds each Jev request in the replay took


@json_cache
def jev_answers(state_json: str, questions_json: str, model: str) -> dict:
    client = TypeSafeClient(
        api_key=os.environ.get("TYPESAFE_API_KEY", "cache-only"),  # keyless runs replay the cache
        base_url=os.environ.get("TYPESAFE_ENDPOINT"),
        timeout=10.0,
    )
    started = perf_counter()
    response = client.system_one(json.loads(state_json), json.loads(questions_json), model=model)
    return {
        "nouls": {k: response.answers[k].noul for k in sorted(response.answers)},
        "seconds": round(perf_counter() - started, 3),
        "input_tokens": response.usage.input_tokens or 0,
        "output_tokens": response.usage.output_tokens or 0,
    }


def turn_finished(call: dict, caller_said: str) -> dict | None:
    """Jev's three answers, p(finished), and how long the request took; None if it fails."""
    try:
        state = json.dumps(turn_state(call, caller_said), sort_keys=True)
        result = jev_answers(state, as_json(QUESTIONS), model=TYPESAFE_MODEL)
    except TypeSafeError as error:
        print(f"TypeSafe request failed, so Flux decides: {error}")
        return None
    JEV_SECONDS.append(result["seconds"])
    nouls = result["nouls"]
    return {
        **nouls,
        "p_finished": max(nouls["complete"], nouls["asks_agent"]),
        "seconds": result["seconds"],
    }


def show_answer(call_id: str, caller_said: str) -> None:
    a = turn_finished(BY_ID[call_id], caller_said)
    print(f"{BY_ID[call_id]['agent_asked']}\n  caller: {caller_said}")
    print(
        f"  complete {a['complete']:.2f}  asks_agent {a['asks_agent']:.2f}  "
        f"wants_time {a['wants_time']:.2f}  ->  p(finished) {a['p_finished']:.2f}\n"
    )


show_answer("11-name-pause", "Daniel.")
show_answer("11-name-pause", "Daniel. Walker.")
show_answer("04-dob-question", "Sorry. Which account holder?")
show_answer("17-account-find-it", "Wait a second, hold on, let me go find it!")

# %% [markdown]
# "Daniel." gets a p(finished) of 0.06, and "Daniel. Walker." gets 0.97. "Sorry. Which
# account holder?" doesn't give a date of birth, so `complete` is 0.01. But `asks_agent` is
# 0.97: the caller is waiting for an answer, so the agent should reply. "Wait a second, hold
# on, let me go find it!" is a complete sentence, but it doesn't answer the agent's question.
# Its p(finished) is 0.03 and `wants_time` is 0.97.
#
# ## Decide what the agent does
#
# The agent uses Jev's answers only when Flux sends one of its two end-of-turn signals:
#
# | Flux sends | If | The agent |
# |---|---|---|
# | `EagerEndOfTurn` | p(finished) ≥ `END_EARLY_AT` | sends `ForceEndTurn`, so Flux ends the turn now, and replies |
# | `EagerEndOfTurn` | p(finished) < `END_EARLY_AT`, or the TypeSafe request failed | waits for `EndOfTurn` |
# | `EndOfTurn` | p(finished) < `HOLD_BELOW` | holds the turn (keeps listening): `WAIT_FOR_CALLER_S` if the caller asked to wait, or another `eot_timeout_ms` if not |
# | `EndOfTurn` | p(finished) ≥ `HOLD_BELOW`, or the TypeSafe request failed | replies |
#
# The agent ends a turn before Flux is sure only at a high p(finished), because ending it
# early risks cutting the caller off. It holds a turn that Flux has ended only at a low
# p(finished). With a
# p(finished) between `HOLD_BELOW` and `END_EARLY_AT`, the agent does what Flux's signal
# says.


# %%
def end_turn_early(answer: dict | None) -> bool:
    """At EagerEndOfTurn: send ForceEndTurn now?"""
    return answer is not None and answer["p_finished"] >= END_EARLY_AT


def hold_for(answer: dict | None, eot_timeout_s: float) -> float | None:
    """At EndOfTurn: seconds to keep listening, or None to reply."""
    if answer is None or answer["p_finished"] >= HOLD_BELOW:
        return None
    return WAIT_FOR_CALLER_S if answer["wants_time"] >= WANTS_TIME_AT else eot_timeout_s


# A failed request: don't end the turn early, and reply at Flux's EndOfTurn.
print(end_turn_early(None), hold_for(None, EOT_TIMEOUT_MS / 1000))


# %% [markdown]
# In a live agent, call the two functions from the loop that reads Flux's messages. In the
# sketch, `said` is the transcript so far, plus the words of any turn the agent held.
# `resumed` is true if Flux sent `TurnResumed` while Jev was answering:
#
# ```python title="Sketch"
# async for message in flux:
#     if getattr(message, "type", None) != "TurnInfo":  # e.g. Connected
#         continue
#     if message.event == "EagerEndOfTurn":
#         answer = await asyncio.to_thread(turn_finished, call, said)  # keep the loop free
#         if end_turn_early(answer) and not resumed:  # no TurnResumed while Jev answered
#             await flux.send_force_end_turn()  # Flux replies with EndOfTurn
#     elif message.event == "EndOfTurn":
#         answer = await asyncio.to_thread(turn_finished, call, said)
#         seconds = hold_for(answer, eot_timeout_s)
#         if seconds is None:
#             reply(said)
#         else:
#             start_hold_timer(seconds)  # StartOfTurn cancels it; if it runs out, reprompt
# ```
#
# - **Asking Jev at Flux's signal delays the reply by one request.** To avoid that wait, use
#   `AsyncTypeSafeClient` to send a request each time an `Update` brings new words. The
#   answer for the latest words might then be ready when the signal arrives. The
#   [Intelliprompter](/cookbooks/intelliprompter) cookbook re-asks Jev the same way as a
#   live transcript grows.
# - **A failed request is not a "no".** If the TypeSafe request fails, `turn_finished()`
#   returns `None`, and the agent does what Flux's signal says: `end_turn_early(None)` is
#   `False` and `hold_for(None, ...)` is `None`, as printed above.
# - **The hold is a timer in your code.** Flux limits `eot_timeout_ms` to 60 s, but your
#   timer can be any length. When it runs out, ask the
#   caller to go on, and keep what they've said so far.
# - **Join a held turn to the next one.** Flux starts a new transcript at each
#   `StartOfTurn`, so put the held words in front of it before you ask Jev again.
#
# ## Replay the 18 answers
#
# Both agents below read the same recorded Flux messages. The Flux-alone agent replies at
# the first `EndOfTurn`. The agent with Jev follows the table above, and before it acts, it
# waits as long as each Jev request took. A cut-off is a reply that starts more than
# `CUT_OFF_S` before the caller's last word ends. A wait is the time from the caller's last
# word to the reply.
#
# One more agent uses Flux alone with a stricter setting, to test whether Flux's settings
# alone stop the cut-offs. Flux accepts an `eot_threshold` from 0.5 to 1.0, and a higher
# value makes it wait until it's more sure. We streamed the clips again at 0.9.


# %%
def first_reply(call: dict, events: list[dict], with_jev: bool) -> float:
    """Seconds into the clip when the agent first speaks. The agent asks Jev when Flux's
    signal arrives, and acts when Jev's answer comes back."""
    held, hold_until = "", None
    for i, e in enumerate(events):
        if hold_until is not None and e["heard_at"] >= hold_until:
            return hold_until  # the hold ran out: the agent asks the caller to go on
        if not with_jev:
            if e["event"] == "EndOfTurn":
                return e["heard_at"]
            continue
        said = f"{held} {e['transcript']}".strip()
        if e["event"] == "StartOfTurn":
            hold_until = None  # the caller carried on, so keep listening
        elif e["event"] == "EagerEndOfTurn":
            answer = turn_finished(call, said)
            ready = e["heard_at"] + (answer["seconds"] if answer else 0)
            resumed = any(
                n["event"] == "TurnResumed" and n["heard_at"] <= ready for n in events[i + 1 :]
            )
            if end_turn_early(answer) and not resumed:
                return ready  # ForceEndTurn
        elif e["event"] == "EndOfTurn":
            answer = turn_finished(call, said)
            ready = e["heard_at"] + (answer["seconds"] if answer else 0)
            hold = hold_for(answer, EOT_TIMEOUT_MS / 1000)
            if hold is None:
                return ready
            held, hold_until = said, ready + hold
    return hold_until


def replay(streams: dict[str, list[dict]], with_jev: bool) -> dict[str, float]:
    """Each call's reply time minus the caller's last word; negative means a cut-off."""
    return {
        c["id"]: round(first_reply(c, streams[c["id"]], with_jev) - c["last_word_s"], 2)
        for c in CALLS
    }


JEV_SECONDS.clear()  # count only the requests the replay makes
ARMS = {"Flux alone": replay(FLUX, with_jev=False), "Flux + Jev": replay(FLUX, with_jev=True)}
TUNED = {
    "Flux at 0.9": replay(stream_all(0.9, EOT_TIMEOUT_MS), with_jev=False),
}
KINDS = ["ordinary", "pauses partway", "asks to wait"]


def summary(arms: dict[str, dict[str, float]]) -> None:
    clean = [
        c["id"] for c in CALLS
        if c["kind"] == "ordinary" and all(r[c["id"]] >= -CUT_OFF_S for r in arms.values())
    ]
    rows = [
        f"| agent | callers cut off (of {len(CALLS)}) | median wait | slowest wait |",
        "|---|---:|---:|---:|",
    ]
    for name, result in arms.items():
        cut_off = sum(result[c["id"]] < -CUT_OFF_S for c in CALLS)
        waits = [result[i] for i in clean]
        rows.append(
            f"| {name} | {cut_off} | {statistics.median(waits):.2f} s | {max(waits):.2f} s |"
        )
    display(Markdown("\n".join(rows)))


summary({"Flux alone": ARMS["Flux alone"], **TUNED, "Flux + Jev": ARMS["Flux + Jev"]})
print(
    f"{len(JEV_SECONDS)} Jev requests, median {statistics.median(JEV_SECONDS):.2f} s, "
    f"slowest {max(JEV_SECONDS):.2f} s"
)

# %% [markdown]
# The median and slowest waits cover only the ordinary answers that no agent cut off.
#
# At an `eot_threshold` of 0.9, Flux no longer cut off three of the five callers who paused
# partway, but it replied later to ordinary answers: a median of 1.60 s, compared with
# 0.72 s at its default of 0.7. It still cut off the caller who said "Sorry." and all three
# callers who asked to wait. "Wait a second, hold on, let me go find it!" is a complete
# sentence, so Flux was sure the turn was over. At 1.0, a turn ends only after
# `eot_timeout_ms` of silence, so a timeout long enough for a caller who asked to wait
# would delay the reply to every caller by that much.

# %%
# The docs page shows the chart matching its light or dark theme; a notebook shows the light one.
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
X_MIN, X_MAX = -4, 6  # seconds; anything further out is drawn at the edge with its value
ROWS = sorted(CALLS, key=lambda c: KINDS.index(c["kind"]))  # grouped by kind of answer


def short(text: str, limit: int = 40) -> str:
    return text if len(text) <= limit else text[: text.rfind(" ", 0, limit)] + " …"


def draw_replies(p: dict) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8, 6.4), facecolor=p["surface"])
    ax.set_facecolor(p["surface"])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(p["axis"])
    ax.tick_params(colors=p["muted"], labelcolor=p["ink2"], labelsize=9)
    ax.grid(axis="x", color=p["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    ax.axvspan(X_MIN - 1, -CUT_OFF_S, color=p["orange"], alpha=0.08, linewidth=0)
    ax.text(X_MIN + 0.1, -0.9, "cut the caller off", color=p["ink2"], fontsize=9)
    ax.text(0.15, -0.9, "replied after the last word", color=p["ink2"], fontsize=9)
    for (name, result), color, dy in zip(ARMS.items(), (p["orange"], p["blue"]), (-0.15, 0.15)):
        for y, c in enumerate(ROWS):
            x = result[c["id"]]
            shown = min(max(x, X_MIN), X_MAX)
            ax.plot(shown, y + dy, "o", color=color, markersize=6,
                    label=name if y == 0 else None)
            if shown != x:
                label = f"{-x:.1f} s early" if x < 0 else f"{x:.1f} s"
                ax.text(shown + (0.15 if x < X_MIN else -0.15), y + dy, label,
                        color=color, fontsize=8, va="center",
                        ha="left" if x < X_MIN else "right")
    for y, c in enumerate(ROWS):
        if y == 0 or c["kind"] != ROWS[y - 1]["kind"]:
            if y:
                ax.axhline(y - 0.5, color=p["grid"], linewidth=0.8)
            ax.text(X_MAX, y - 0.45, c["kind"], ha="right", va="top", color=p["muted"],
                    fontsize=8)
    ax.set_yticks(range(len(ROWS)), [short(c["script"]) for c in ROWS], fontsize=8)
    ax.set_ylim(len(ROWS) - 0.5, -1.4)
    ax.set_xlim(X_MIN, X_MAX)
    ax.set_xlabel("agent's first reply, in seconds before (−) or after the caller's last word",
                  color=p["ink2"], fontsize=9)
    ax.legend(frameon=False, labelcolor=p["ink2"], fontsize=9, loc="lower right")
    ax.set_title("When each agent first replied, per spoken answer", loc="left",
                 color=p["ink"], fontsize=11)
    fig.tight_layout()
    return fig


for theme in ("light", "dark") if os.environ.get("COOKSAFE_RENDER") else ("light",):
    fig = draw_replies(CHART_PALETTES[theme])
    display(fig, metadata={"theme": theme})
    plt.close(fig)

# %% [markdown]
# Flux alone cut off all eight callers who paused partway or asked the agent to wait, and
# the caller who paused after "Sorry." before asking which account holder. To the three
# callers who asked to wait, it replied 14.5 to 22.3 seconds before they finished. The agent
# with Jev replied after the caller's last word on all 18 answers.
#
# On ordinary answers, the median wait rose from 0.72 s to 1.03 s, because the agent waits
# for Jev's answer before it acts on Flux's signal. The 43 Jev requests took a median of
# 0.37 s. The slowest wait fell from 1.36 s to 1.13 s, both on the phone number
# "0 7 7 0 0, 9 0 0, 1 2 3.". On that answer and one other, Jev agreed at `EagerEndOfTurn`
# that the caller had finished, so the agent ended the turn early.
#
# ## Open it in the playground
#
# The link opens the "Daniel." turn with its three questions. Edit `caller_said`, for
# example to "Daniel. Walker.", and watch `complete` and `asks_agent` change, and
# p(finished) with them.

# %%
playground_link = make_playground_link(turn_state(BY_ID["11-name-pause"], "Daniel."), QUESTIONS)
display(Markdown(f"🔗 [Open in the TypeSafe playground]({playground_link})"))
