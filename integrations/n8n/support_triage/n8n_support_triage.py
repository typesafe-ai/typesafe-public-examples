# /// script
# requires-python = ">=3.10"
# dependencies = ["typesafe-sdk>=0.7.0", "matplotlib", "ipython", "cooksafe>=0.4.0,<0.5.0"]
# ///

# %% [markdown]
# # Support inbox triage
#
# Suppose an [n8n](https://n8n.io/) workflow sends each support message to a team. An If or
# Switch node can match keywords, and a rule that matches "order" would send this message
# to the orders team: "I ordered the wrong size by mistake. Can I swap it for the right
# one?" It's a returns question that never says "return".
#
# The [TypeSafe AI node](https://github.com/typesafe-ai/n8n-nodes-typesafe-ai) asks Jev to
# pick one of the paths you set up, and returns how confident Jev is in the pick. The
# workflow routes a message with a confident pick to that team automatically, and holds the
# rest for a person to check.
#
# Here we build that workflow for an online store's support inbox. The store has five
# teams, which handle orders, returns, shipping, accounts, and products. A second TypeSafe
# AI node checks each held message for risk to the customer's money or account, and sends
# the risky ones to an urgent review.
#
# Then we test the workflow from outside n8n. A Python script posts 50 labeled messages to
# the workflow's webhook and compares each reply with the label. Its tables show how many
# messages reach the right team at each confidence threshold, which is how you choose the
# threshold for your own messages.
#
# On those 50 messages, the workflow routed 44 to the team Jev picked, and 43 of those
# picks were right. It held the other six, and three of those would otherwise have gone to
# the wrong team.
#
# ![The workflow, with a webhook, a TypeSafe AI node with five team outputs and a Fallback
# output, five team endings, a second TypeSafe AI node on the Fallback path with At risk,
# Not at risk, and Uncertain outputs, two review endings, and a Respond to Webhook
# node](triage-canvas.png)

# %% [markdown]
# ## Set up the workflow
#
# You need n8n Cloud or a self-hosted n8n instance, version 2.40 or later, including 3.x,
# with the TypeSafe AI node installed and a **TypeSafe AI API** credential. The [n8n
# quickstart](/cookbooks/n8n_quickstart#setup) covers both. The steps use the labels in n8n
# 3.x. On 2.x, **Import JSON** is **Import from File**, and **Execute** is **Execute
# workflow**.
#
# To import the workflow, download
# [`support_triage.json`](https://github.com/typesafe-ai/typesafe-public-examples/blob/pub-20261228-3d2bec/integrations/n8n/support_triage/support_triage.json)
# from the TypeSafe public examples. In n8n, open a new workflow, open its **...** menu,
# choose **Import JSON**, and select the file. Then open each of the two TypeSafe AI nodes
# and select your credential.
#
# Select **Execute** to run it. The **Message received** node has a pinned sample message,
# in which a customer asks to change the quantity on an order, so the workflow runs on the
# canvas without waiting for a request. The message leaves the Pick a team node from its
# `orders` output. n8n ignores pinned data once the workflow is published.
#
# ![The workflow after a run on the pinned message. One item leaves Pick a team from the
# orders output, passes through Orders team, and reaches Return
# result](triage-execution.png)
#
# Then select **Publish**, keep the version name n8n suggests, and select **Publish** again
# in the dialog. The webhook now has a production URL, one that accepts requests at any
# time. Open **Message received**, select **Production URL**, and copy the URL. It ends in
# `/webhook/support-triage`. The test script posts to this URL.

# %% [markdown]
# ## Pick a team
#
# **Message received** is a Webhook node, so the workflow starts when an HTTP request
# reaches its URL. Its method is `POST`, its path is `support-triage`, and **Respond** is
# set to **Using 'Respond to Webhook' Node**, so the reply is built at the end of the
# workflow. Each request carries one message as `{"message": "..."}`.
#
# **Pick a team** is the TypeSafe AI node set to the **Route** operation:
#
# | Setting | Value |
# |---|---|
# | Operation | Route |
# | Model | By ID: `jev-1.14.0` |
# | State Format | Text |
# | State | `{{ $json.body.message }}` |
# | Question Type | Choice |
# | Instructions | Which team should handle this message from a customer of an online store? |
# | Confidence Handling | Route to Separate Fallback Output |
# | Confidence Threshold | 0.8 |
# | Options, Simplify | Off |
#
# Each route has a **Name** and a **Description**. The name is one of the options Jev picks
# from, and the label on that route's output. The description tells Jev when to pick it:
#
# | Route | Description |
# |---|---|
# | `orders` | Placing, changing, or cancelling an order, a missing confirmation, or a charge for an order. |
# | `returns` | Sending an item back, exchanging it, or a refund for a return. |
# | `shipping` | Delivery times, tracking, a parcel that is late, lost, or damaged in transit, or the delivery address. |
# | `account` | Logging in, passwords, personal details, saved cards, marketing emails, loyalty points, or closing the account. |
# | `product` | A question about a product itself: sizes, materials, compatibility, stock, or how to use it. |
#
# The node has one output per route, in that order. The Confidence Handling setting adds a
# **Fallback** output. Each pick comes with a confidence from 0 to 1, worked out from how
# Jev's probabilities spread across the five teams. It's 1 when all the probability is on
# one team. When the confidence is 0.8 or more, the message goes to the team Jev picked.
# Below that, it goes to Fallback and is held for a person. This is the
# [routing by confidence](/patterns/confidence-routing) pattern. The node's default
# threshold is 0.5.
#
# With **Simplify** off, the `route` field the node adds to each message has the probability
# of every route as well as the pick and its confidence.
#
# Each team output leads to an Edit Fields node that sets `queue` to the team's name. These
# nodes are the workflow's endings. In your own workflow they would be the nodes that create
# a ticket or post to the team's channel.
#
# ![The Pick a team node's panel, showing the product route, the Fallback setting and its
# 0.8 threshold, and a message that left from the Fallback output with a confidence below
# the threshold](triage-route-node.png)

# %% [markdown]
# ## Check the held messages for risk
#
# The Fallback output leads to a second TypeSafe AI node, also set to the Route operation,
# that asks a Noul question:
#
# | Setting | Value |
# |---|---|
# | Question Type | Noul (Yes/No) |
# | Instructions | Is the customer's money or access to their account at risk until someone acts? For example a charge they did not make, a payment taken twice, or someone else in their account. |
# | True Means | At risk |
# | True Probability Threshold | 0.7 |
# | False Means | Not at risk |
# | False Probability Threshold | 0.3 |
#
# A Noul answer has no separate confidence, so the node compares the probability of yes
# against the two thresholds. A message goes to the **At risk** output at 0.7 or more, to
# **Not at risk** at 0.3 or less, and to **Uncertain** in between. This is the
# [routing by probability](/patterns/probability-routing) pattern. With both thresholds at
# the default of 0.5, there would be no Uncertain output.
#
# We ask about two risks, money and account access, in one question, because the workflow
# sends either one to the same urgent review. If your workflow handles them differently,
# ask one Noul question per risk, so each answer covers one risk.
#
# At risk leads to an **Urgent review** ending. Not at risk and Uncertain both lead to a
# **Review** ending. Each of these endings sets `queue` and copies the probability into
# `risk`, so the reply includes it.
#
# Every ending connects to one **Respond to Webhook** node, **Return result**. It answers
# the HTTP request with a JSON object that holds the queue the message reached, the Pick a
# team node's `route` answer, and `risk`. The node is there for the test script, which
# reads the reply to learn what the workflow decided. It sends nothing to the customer or
# the teams. Its reply is this expression:
#
# ```text
# {{ JSON.stringify({ queue: $json.queue, route: $('Pick a team').item.json.route, risk: $json.risk ?? null }) }}
# ```
#
# ![The Money or access at risk? node's panel, showing the Noul thresholds and a message
# that left from the Not at risk output with a probability below the False
# threshold](triage-risk-node.png)

# %% [markdown]
# ## Test the workflow with 50 labeled messages
#
# The rest of this page is a Python script. It posts each message in
# [`messages.json`](https://github.com/typesafe-ai/typesafe-public-examples/blob/pub-20261228-3d2bec/integrations/n8n/support_triage/messages.json)
# to the workflow's webhook, reads the reply, and compares the queue the message reached
# with its label. None of it runs inside n8n.
#
# The 50 messages are hand-written messages to an online store. Each one has a `team`
# label, the team a person would send it to, and a `risk` label, which is true for the five
# where the customer's money or account is at risk. Each team has between nine and eleven
# messages. We wrote some of them to fit more than one team:
#
# - A missing item from a set, which is part returns and part shipping.
# - A customer who can't log in to check on a delivery.
# - A charge for an order the customer canceled.
#
# ### Setup
#
# ```bash
# pip install 'typesafe-sdk>=0.7.0' matplotlib ipython 'cooksafe>=0.4.0,<0.5.0'
# ```
#
# With uv, `uv run n8n_support_triage.py` installs the dependencies for you.
#
# As published, the script and the notebook replay the replies saved in
# `n8n_support_triage_cache.json`. They need no keys, call neither your workflow nor the
# API, and reproduce the tables on this page.
#
# To test your own workflow, set `DOWNLOAD_CACHE = False` in the script, delete
# `n8n_support_triage_cache.json`, and set the webhook URL and your TypeSafe API key:
#
# ```bash
# export N8N_WEBHOOK_URL="https://your-instance.app.n8n.cloud/webhook/support-triage"
# export TYPESAFE_API_KEY="your-key"
# python n8n_support_triage.py
# ```
#
# The script uses the API key once, in the risk check near the end, where it asks Jev a
# question directly.
#
# The replies below came from `jev-1.14.0` on 2026-10-30. Jev's probabilities can shift by
# a few hundredths from one run to the next, so a pick near the threshold may land on the
# other side of it when you run the messages yourself. The screenshots above come from a
# separate run, so their numbers differ slightly from the tables.

# %%
import json
import os
import urllib.request
from pathlib import Path

from cooksafe import JsonCache
from IPython.display import Markdown, display
from typesafe_sdk import Noul, TypeSafeClient

HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
RUNNING_AS_SCRIPT = __name__ == "__main__" and "__file__" in globals()
TYPESAFE_MODEL = "jev-1.14.0"  # the direct risk check's model; "jev-latest" needs a live run

EXAMPLES = (
    "https://raw.githubusercontent.com/typesafe-ai/typesafe-public-examples/pub-20261228-3d2bec/"
    "integrations/n8n/support_triage"
)


def download(name: str) -> Path:
    """Fetch one of this cookbook's files from typesafe-public-examples unless it is on disk."""
    path = HERE / name
    if not path.exists():
        url = f"{EXAMPLES}/{name}"
        try:
            urllib.request.urlretrieve(url, path)
        except OSError as error:
            raise OSError(f"{url}: {error}") from error
    return path


def show_markdown(text: str) -> None:
    if RUNNING_AS_SCRIPT:
        print(text)
    else:
        display(Markdown(text))


WEBHOOK_URL = os.environ.get("N8N_WEBHOOK_URL", "http://localhost:5678/webhook/support-triage")

MESSAGES = json.loads(download("messages.json").read_text())
print(len(MESSAGES), "messages;", "first:", MESSAGES[0]["message"])

# %%
CACHE = HERE / "n8n_support_triage_cache.json"
# True fills CACHE with the published replies and answers, so the run calls neither the workflow
# nor the API. To run live, set it to False and delete CACHE. A CACHE already on disk is never
# overwritten.
DOWNLOAD_CACHE = True
if DOWNLOAD_CACHE:
    download(CACHE.name)
json_cache = JsonCache(CACHE)

# %% [markdown]
# ### Send the messages
#
# `triage` posts one message to the webhook and returns the workflow's reply. The cache
# saves each reply under its message text, so a second run doesn't call the workflow again.

# %%
@json_cache
def triage(message: str) -> dict:
    """Post one message to the workflow and return its reply as plain JSON."""
    body = json.dumps({"message": message}).encode()
    request = urllib.request.Request(
        WEBHOOK_URL, data=body, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read())


reply = triage(MESSAGES[0]["message"])
print(json.dumps(reply, indent=2))

# %% [markdown]
# The first message asks to change the quantity on an order placed an hour ago. Jev picked
# `orders` with a probability of 1 and a confidence of 1, so the message left from the
# `orders` output and `queue` reads `orders`. It never reached the risk check, so `risk` is
# `null`.
#
# Send all 50, and keep the label, the pick, its confidence, and the queue for each:

# %%
results = []
for sample in MESSAGES:
    reply = triage(sample["message"])
    route = reply["route"]
    results.append(
        {
            **sample,
            "queue": reply["queue"],
            "pick": route["choice"],
            "confidence": route["confidence"],
            "probabilities": route["probabilities"],
            "risk_probability": reply["risk"],
        }
    )

TEAMS = ["orders", "returns", "shipping", "account", "product"]
automatic = [r for r in results if r["queue"] in TEAMS]
held = [r for r in results if r["queue"] not in TEAMS]
correct = [r for r in automatic if r["queue"] == r["team"]]
wrong_held = sum(r["pick"] != r["team"] for r in held)
print(f"{len(automatic)} of {len(results)} routed to a team, {len(correct)} correctly")
print(f"{len(held)} held for a person; Jev's pick was wrong for {wrong_held} of them")

# %% [markdown]
# The six held messages, from the least confident pick to the most:

# %%
rows = ["| Message | Jev's pick | Confidence | Label | Queue |", "|---|---|---|---|---|"]
for r in sorted(held, key=lambda r: r["confidence"]):
    text = r["message"] if len(r["message"]) <= 70 else r["message"][:67] + "..."
    rows.append(
        f"| {text} | {r['pick']} | {r['confidence']:.2f} | {r['team']} | {r['queue']} |"
    )
show_markdown("\n".join(rows))

# %% [markdown]
# Three of the six picks are wrong. Jev picked `shipping` for the glass missing from a set
# and for the order still processing after four days, and `orders` for the TV order the
# customer never placed. The other three picks are right but have a confidence below 0.8,
# so a person only has to confirm them.

# %% [markdown]
# ## Try a route description in the playground
#
# Of the 44 messages routed automatically, 43 went to the team on their label. In the one
# that didn't, the customer reports a charge on their card while their account shows no
# orders. It is labeled `account`, because someone else may be using the account. Jev
# picked `orders` with a confidence of 0.99, and the `orders` description includes "a
# charge for an order", so the pick matches that description. No threshold would hold this
# message. To send charges the customer doesn't recognize elsewhere, change the
# descriptions.
#
# The link below opens that message and the route question in the TypeSafe playground.
# There you can reword the `orders` and `account` descriptions and see how Jev's pick
# changes, without publishing the workflow. Copy the wording you settle on into the Pick a
# team node.

# %%
from cooksafe import make_playground_link

workflow = json.loads(download("support_triage.json").read_text())
route_node = next(n for n in workflow["nodes"] if n["name"] == "Pick a team")
question = {
    "type": "choice",
    "instructions": route_node["parameters"]["routeInstructions"],
    "criteria": {
        r["name"]: r["description"] for r in route_node["parameters"]["routes"]["route"]
    },
}
wrong_pick = next(r for r in automatic if r["queue"] != r["team"])
link = make_playground_link(wrong_pick["message"], {"team": question})
show_markdown(f"🔗 [Open in the TypeSafe playground]({link})")

# %% [markdown]
# ## Choose the confidence threshold
#
# When you raise the **Confidence Threshold**, a person checks more messages and fewer
# wrong picks get through. The replies include every pick's confidence, so we can work out
# what each threshold would have done to this sample without running the workflow again:

# %%
rows = ["| Threshold | Routed automatically | Correct of those | Held |", "|---|---|---|---|"]
for threshold in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
    auto = [r for r in results if r["confidence"] >= threshold]
    right = sum(r["pick"] == r["team"] for r in auto)
    share = 100 * right / max(len(auto), 1)
    rows.append(
        f"| {threshold:.1f} | {len(auto)} of {len(results)} | "
        f"{right} of {len(auto)} ({share:.0f}%) | {len(results) - len(auto)} |"
    )
show_markdown("\n".join(rows))

# %% [markdown]
# At the node's default of 0.5, two messages are held and two wrong picks go through. At
# 0.8, six are held and one wrong pick goes through. That pick is the charge on an account
# with no orders, and its confidence is 0.99. At 0.9, a seventh message is held. Jev's pick
# for it was right, and the same wrong pick still goes through.
#
# No threshold in the table holds every wrong pick. Confidence measures how much of Jev's
# probability is on one team, not whether the pick is right, so a pick can be confident and
# wrong. Check any threshold against labeled messages, as this table does. This workflow
# uses 0.8, where a person checks about one message in eight.
#
# A threshold helps because, in this sample, picks with a higher confidence were right more
# often. Each row of the table above counts every pick at or above its threshold. Each bar
# in the chart below counts only the picks inside its own confidence range:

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
    ax.tick_params(colors=p["muted"], labelcolor=p["ink2"])
    ax.grid(axis="y", color=p["grid"], linewidth=0.8)
    ax.set_axisbelow(True)


bins = [(0.0, 0.5), (0.5, 0.9), (0.9, 1.01)]
labels = ["below 0.5", "0.5 to 0.9", "0.9 and up"]
counts, right, accuracy = [], [], []
for low, high in bins:
    group = [r for r in results if low <= r["confidence"] < high]
    counts.append(len(group))
    right.append(sum(r["pick"] == r["team"] for r in group))
    accuracy.append(100 * right[-1] / len(group) if group else 0)


def draw_chart(p: dict):
    fig, ax = plt.subplots(figsize=(7, 3.6), facecolor=p["surface"])
    style(ax, p)
    bars = ax.bar(labels, accuracy, color=p["blue"])
    for bar, n, k in zip(bars, counts, right):
        x, y = bar.get_x() + bar.get_width() / 2, bar.get_height()
        ax.annotate(f"{k} of {n}", (x, y), ha="center", va="bottom", fontsize=9, color=p["ink2"])
    ax.set_xlabel("Confidence of Jev's pick", color=p["ink2"])
    ax.set_ylabel("Picks that match the label (%)", color=p["ink2"])
    ax.set_ylim(0, 110)
    ax.set_title(
        f"Picks at 0.9 or above match the label {right[2]} times in {counts[2]}",
        color=p["ink"], loc="left", pad=12,
    )
    fig.tight_layout()
    return fig


if RUNNING_AS_SCRIPT:
    fig = draw_chart(CHART_PALETTES["light"])
    chart_path = HERE / "confidence_accuracy.png"
    fig.savefig(chart_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Chart saved to {chart_path}")
else:
    # The docs build sets COOKSAFE_RENDER and also draws a dark copy.
    for theme in ("light", "dark") if os.environ.get("COOKSAFE_RENDER") else ("light",):
        fig = draw_chart(CHART_PALETTES[theme])
        display(fig, metadata={"theme": theme})
        plt.close(fig)

# %% [markdown]
# Below 0.5, neither of the two picks is right. From 0.9 up, 42 of 43 are. Only five
# messages fall between 0.5 and 0.9 here, too few to draw a conclusion from. With more
# messages in that range, you could see where picks start to go wrong and set the threshold
# there. Keep a labeled sample of your own messages. Each time you change a route
# description, publish the workflow again, delete `n8n_support_triage_cache.json`, and
# rerun the script with `DOWNLOAD_CACHE = False` so it sends the messages again. Then move
# the threshold if the new table shows a better one.

# %% [markdown]
# ## Read the risk check's answers
#
# The risk check only sees the held messages:

# %%
rows = ["| Message | Probability of risk | Queue |", "|---|---|---|"]
for r in sorted(held, key=lambda r: -r["risk_probability"]):
    text = r["message"] if len(r["message"]) <= 70 else r["message"][:67] + "..."
    rows.append(f"| {text} | {r['risk_probability']:.2f} | {r['queue']} |")
show_markdown("\n".join(rows))

# %% [markdown]
# Of the held messages, only the TV order the customer never placed is labeled as a risk.
# Its probability is 0.95, above the 0.7 True threshold, so it went to the `urgent-review`
# queue. The other five are not labeled as risks. Each has a probability below the 0.3
# False threshold, so all five went to the `review` queue. The other four messages labeled
# as risks (a double charge, a changed password, a charge on an account with no orders, and
# a charge for a canceled order) were routed automatically with a confidence of 0.99 or
# more, so they never reached the risk check.
#
# To see whether the risk question would have flagged them, the script asks Jev directly.
# It reads the risk node's question from the workflow file and sends it through the
# TypeSafe SDK, with no n8n involved, for all five messages labeled as risks:

# %%
risk_node = next(n for n in workflow["nodes"] if n["name"] == "Money or access at risk?")
settings = risk_node["parameters"]
RISK_QUESTION = Noul(
    instructions=settings["routeInstructions"],
    criteria={"true": settings["routeTrueMeans"], "false": settings["routeFalseMeans"]},
)
client = TypeSafeClient(api_key=os.environ.get("TYPESAFE_API_KEY", "cache-only"))


@json_cache
def risk_check(message: str, question: Noul, model: str) -> float:
    """Ask the risk question outside the workflow and return the probability of yes."""
    response = client.system_one(message, {"risk": question}, model=model)
    return response.answers["risk"].noul


queue_of = {r["message"]: r["queue"] for r in results}
rows = ["| Message | Probability of risk | Queue |", "|---|---|---|"]
for sample in MESSAGES:
    if sample["risk"]:
        text = sample["message"] if len(sample["message"]) <= 70 else sample["message"][:67] + "..."
        risk = risk_check(sample["message"], RISK_QUESTION, model=TYPESAFE_MODEL)
        rows.append(f"| {text} | {risk:.2f} | {queue_of[sample['message']]} |")
show_markdown("\n".join(rows))

# %% [markdown]
# All five came back at or above the 0.7 True threshold, so each would have left from the
# At risk output if it had been held. The charge for a canceled order only just reaches it.
# The TV order reads 0.94 here and 0.95 in the workflow because this is a separate request.
#
# In this workflow, the risk check only sorts the held messages, and the teams handle the
# messages routed automatically. It's there for a message that's both hard to route and
# urgent, like the TV order. To flag every risky message, whichever team it goes to, put a
# TypeSafe AI node set to **Evaluate** before Pick a team, ask the Noul question there, and
# read `answers.risk.noul` on every path.

# %% [markdown]
# ## Next steps
#
# - Swap the Webhook trigger for a Gmail or IMAP trigger to read an inbox, and send the
#   email's subject and body as the state. Use **State Format: JSON** to send both as named
#   fields. The [State](/concepts/state) page covers how to structure it.
# - The node's [README](https://github.com/typesafe-ai/n8n-nodes-typesafe-ai#readme) covers
#   Route with a Score question, which gets one output per level, and the **On Error**
#   settings that decide where a failed item goes.
# - The node waits five seconds for the API to respond. In the node's **Settings**, turn on
#   **Retry On Fail** so a request that times out is sent again.
#
