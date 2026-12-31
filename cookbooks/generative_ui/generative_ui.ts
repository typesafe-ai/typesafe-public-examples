// %% [markdown]
// # Generative UI coffee ordering with Jev
//
// <Frame>
//   <iframe src="https://player.vimeo.com/video/1258713249"
//     title="Generative UI coffee ordering demo"
//     className="w-full aspect-video"
//     allow="fullscreen; picture-in-picture"></iframe>
// </Frame>
//
// A customer orders coffee out loud, and a speech-to-text service passes you their words a
// few at a time. If you wait for the customer to finish the sentence, the screen stays empty
// while they talk. If you act after every few words, you can catch the customer in the
// middle of a phrase. After "can I get a", the customer hasn't named a drink.
//
// In this cookbook we build the app in the video. It shows each drink updating live while
// the customer is still speaking:
//
// ```mermaid
//   %%{init: {"fontFamily": "Inter, sans-serif", "flowchart": {"rankSpacing": 35, "wrappingWidth": 300, "subGraphTitleMargin": {"top": 12, "bottom": 36}}}}%%
// flowchart LR
//     sentence["<b>The sentence so far</b><br/>can I get a matcha<br/>let's make it iced"]
//
//     subgraph req["One request to Jev:<br/>both questions in parallel"]
//         q1["<b>Question 1</b><br/>Has the customer said<br/>enough to act on?"]
//         q2["<b>Question 2</b><br/>Which drink, with<br/>which changes?"]
//     end
//
//     code{"<b>enough to act on?</b><br/>your code"}
//     card["<b>The drink appears,</b><br/>mid-sentence:<br/>iced matcha latte"]
//
//     sentence -- "every few<br/>words" --> q1
//     %% Invisible link puts Question 2 beside Question 1: they are answered in parallel.
//     sentence ~~~ q2
//     req -- "answers" --> code
//     code -- "not yet" --> sentence
//     code -- "yes: add, edit<br/>or remove a drink" --> card
//     card -- "next words" --> sentence
// ```
//
// After every few words, the app sends Jev one request. Question 1 and Question 2 in the
// diagram are each several Noul and Choice questions, 11 to 19 in all, depending on how many
// drinks are on the order. We add or change a drink only when Jev answers yes to Question 1,
// so the screen is built from Jev's answers as the words arrive. On the spoken order below,
// the median request took 300 ms. Of the 84 orders in our checks, 81 give the expected
// order.
//
// The app has four parts: the questions, the rules that turn Jev's answers into a change to
// the order, the loop that asks again after every few words, and the page that draws the
// order.
//
// If you already have the customer's whole order as one sentence, the [Shopping
// cart](/cookbooks/cart_from_primitives) cookbook finds every item in it.

// %% [markdown]
// ## Setup
//
// ```bash
// mkdir generative_ui && cd generative_ui
// curl -fsSLO https://raw.githubusercontent.com/typesafe-ai/typesafe-public-examples/pub-20261231-5636ed/cookbooks/generative_ui/generative_ui.ts
// curl -fsSLO https://raw.githubusercontent.com/typesafe-ai/typesafe-public-examples/pub-20261231-5636ed/cookbooks/generative_ui/package.json
// npm install
// node generative_ui.ts
// ```
//
// `npm install` installs the dependencies `package.json` names, and Node 22.18 or later runs
// the `.ts` file as it is.
//
// The last command replays the answers saved in the cache, so it needs no API key. It prints
// one example request, a spoken order and the checks. It also writes `replay.html`, which
// steps through the spoken order in a browser.
//
// To order a coffee yourself, run the app with a [TypeSafe API
// key](https://console.typesafe.ai/keys):
//
// ```bash
// TYPESAFE_API_KEY=... node generative_ui.ts --live
// ```
//
// Then open `http://localhost:8787` and say or type an order.
//
// <Note>
// **Speak** uses the browser's own speech recognition, which works in Chrome. It is less
// accurate than a speech-to-text service, and Jev reads only the words the browser hears, so
// a misheard word can give the wrong drink.
// </Note>
//
// Numbers below came from `jev-1.14.0` on 2026-12-07.

// %%
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import { basename, dirname, join } from "node:path";

import { createJsonCache, display, makePlaygroundLink, markdown } from "@typesafe-ai/cooksafe";
import { choice, noul, TypeSafeClient, type Questions } from "@typesafe-ai/sdk";

const TYPESAFE_MODEL = "jev-1.14.0"; // the model that filled the cache. A run with an API key can use "jev-latest".
const THRESHOLD = 0.7; // a Noul above this counts as yes
const CLEAR_NO = 0.3; // a Noul below this counts as no
const STEP = 3; // "every few words": how many new words go to Jev at a time

const client = new TypeSafeClient({
  apiKey: process.env.TYPESAFE_API_KEY ?? "cache-only",
  baseURL: process.env.TYPESAFE_ENDPOINT,
  timeout: 120_000,
});

// %%
const EXAMPLES_URL =
  "https://raw.githubusercontent.com/typesafe-ai/typesafe-public-examples/pub-20261231-5636ed/" +
  "cookbooks/generative_ui";

/** Fetch one of this cookbook's files from typesafe-public-examples unless it is on disk. */
async function download(name: string): Promise<string> {
  const path = join(import.meta.dirname, name);
  if (!existsSync(path)) {
    const url = `${EXAMPLES_URL}/${name}`;
    let body: ArrayBuffer;
    try {
      const response = await fetch(url);
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      body = await response.arrayBuffer();
    } catch (cause) {
      throw new Error(`${url}: ${(cause as Error).message}`, { cause });
    }
    mkdirSync(dirname(path), { recursive: true });
    writeFileSync(path, Buffer.from(body));
  }
  return path;
}

const CACHE = join(import.meta.dirname, "generative_ui_cache.json");
// true fills CACHE with the published answers, so the run makes no requests. To fill the
// cache with your own requests, set it to false and delete CACHE. The download never
// overwrites a CACHE already on disk.
const DOWNLOAD_CACHE = true;
if (DOWNLOAD_CACHE) await download(basename(CACHE));
const jsonCache = createJsonCache(CACHE);

// %% [markdown]
// ## Define the menu
//
// We build every question from two lists. `MENU` holds the drinks. `PROPS` holds the
// properties a customer can choose for a drink: size, milk, temperature and syrup. A drink
// or option you add to either list is one Jev can pick, and the app draws its cards and its
// menu from the same lists. Each property has four fields:
//
// - `ask` is the question about which value the customer wants.
// - `options` are the values Jev picks from. Jev reads the option names, so use words a
//   customer would say.
// - `fallback` is the value a new drink gets when the customer doesn't choose one.
// - `said` lists example words for the property. We put them in the question that asks
//   whether the customer chose a value for that property.
//
// To take orders for your own menu, change `MENU` and `PROPS`.

// %%
const MENU = {
  latte: "latte",
  cappuccino: "cappuccino",
  flat_white: "flat white",
  americano: "americano",
  mocha: "mocha",
  matcha_latte: "matcha latte",
} as const;
type DrinkId = keyof typeof MENU;
// The name customers use for a drink when they don't use its menu name. Jev can't know that
// name unless a question gives it.
const SHORT_NAME: Partial<Record<DrinkId, string>> = { matcha_latte: "matcha" };

const PROPS = {
  size: {
    ask: "Which size does the customer ask for in `heard_now`?",
    options: { small: null, medium: "Medium or regular.", large: null },
    fallback: "medium",
    said: "small, regular or large",
  },
  milk: {
    ask: "Which milk does the customer ask for in `heard_now`?",
    options: {
      "whole milk": "Whole, full-fat or regular dairy milk.",
      "oat milk": null,
      "almond milk": null,
      "skim milk": "Skimmed, skinny or non-fat dairy milk.",
    },
    fallback: "whole milk",
    said: "oat, almond, skinny or whole",
  },
  temperature: {
    ask: "Does the customer ask for a hot or an iced drink in `heard_now`?",
    options: { hot: null, iced: "Served cold, over ice." },
    fallback: "hot",
    said: "hot or iced",
  },
  syrup: {
    ask: "Which syrup does the customer ask for in `heard_now`?",
    options: {
      "no syrup": "The customer asks for no syrup, or to take the syrup out.",
      vanilla: null,
      caramel: null,
      hazelnut: null,
    },
    fallback: "no syrup",
    said: `vanilla, caramel or hazelnut, or "no syrup"`,
  },
} as const;
type PropId = keyof typeof PROPS;
const PROP_IDS = Object.keys(PROPS) as PropId[];

interface Drink {
  id: string; // "drink_1", "drink_2", ... in the order they were added
  drink: DrinkId;
  size: string;
  milk: string;
  temperature: string;
  syrup: string;
}

const describe = (d: Drink) =>
  `${d.size} ${d.temperature} ${MENU[d.drink]} with ${d.milk}` +
  (d.syrup === "no syrup" ? "" : ` and ${d.syrup} syrup`);

// %% [markdown]
// ## Build the state
//
// The state that Jev reads has three fields:
//
// - `order`: the drinks on the order, each with the name a person would use for it, such as
//   "the cappuccino", or "the 2nd latte" when there is more than one latte.
// - `said_earlier`: the words the loop has already acted on.
// - `heard_now`: the words the loop hasn't acted on yet. Every question asks about these.
//
// Together, `said_earlier` and `heard_now` are the sentence so far. When the loop changes
// the order, it moves the words it acted on from `heard_now` to `said_earlier`, and the next
// words start a new `heard_now`. So the loop never acts on the same words twice.

// %%
const ORDINALS = ["1st", "2nd", "3rd", "4th", "5th", "6th", "7th", "8th"];

/** What a person would call each drink: "the cappuccino", or "the 2nd latte" of several. */
function names(order: Drink[]): string[] {
  const seen: Record<string, number> = {};
  return order.map((d) => {
    const total = order.filter((other) => other.drink === d.drink).length;
    seen[d.drink] = (seen[d.drink] ?? 0) + 1;
    return total === 1 ? `the ${MENU[d.drink]}` : `the ${ORDINALS[seen[d.drink] - 1]} ${MENU[d.drink]}`;
  });
}

function buildState(order: Drink[], saidEarlier: string, heardNow: string) {
  const name = names(order);
  return {
    order: Object.fromEntries(
      order.map((d, i) => [
        d.id,
        { name: name[i], size: d.size, milk: d.milk, temperature: d.temperature, syrup: d.syrup },
      ]),
    ),
    said_earlier: saidEarlier,
    heard_now: heardNow,
  };
}

// %% [markdown]
// ## Question 1: has the customer said enough to act on?
//
// The customer has said enough to act on when they have named a drink to add, a change to a
// drink, or a drink to remove. Those are three actions, so we ask three Noul questions, one
// for each: `add`, `about` and `remove`. For `add` and `remove`, the `true` criteria also
// require the customer to say which drink.
//
// We count a Noul as a yes above 0.7. When none of the three is a yes, the answer is "not
// yet" and the loop waits for more words. After "can I get a" or "and two iced", the
// customer hasn't named a drink. For an edit, the customer also has to say what to change.
// We check that in Question 2, with a yes on a property's `named` question, on `swap` or on
// `more`. After "can the flat white be", the customer has picked a drink on the order but
// hasn't said what to change.

// %%
const DRINK_OPTIONS = Object.fromEntries(
  Object.entries(MENU).map(([id, label]) => {
    const short = SHORT_NAME[id as DrinkId];
    return [label, short ? `Often called just a ${short}.` : null];
  }),
);
const DRINK_ID = Object.fromEntries(
  Object.entries(MENU).map(([id, label]) => [label, id]),
) as Record<string, DrinkId>;
// "a latte, a cappuccino, ... or a matcha latte (often called just a matcha)"
const menuSaid = Object.entries(MENU).map(([id, label]) => {
  const short = SHORT_NAME[id as DrinkId];
  return `${/^[aeiou]/.test(label) ? "an" : "a"} ${label}` + (short ? ` (often called just a ${short})` : "");
});
const MENU_SAID = `${menuSaid.slice(0, -1).join(", ")} or ${menuSaid.at(-1)}`;

/** Question 1: has the customer said enough to act on? */
function askEnoughToAct(order: Drink[]): Questions {
  const q: Questions = {};
  q.add = noul("Does the customer order a new drink in `heard_now`?", {
    true: `The customer asks for a drink to be added to the order, and \`heard_now\` says which: ${MENU_SAID}. Another one of a drink in \`order\` counts.`,
    false: "`heard_now` orders no new drink. It stops before the drink's name, asks a question about a drink, names something that is not on the menu, or changes or removes a drink in `order`.",
  });
  if (!order.length) return q; // nothing to edit or remove yet
  q.about = noul("Is `heard_now` about a drink that is already in `order`?", {
    true: "The customer talks about a drink in `order`. They name it, or they carry on about the one they talked about last.",
    false: "`heard_now` is about a new drink or starts to order one, asks a question, or is not about a drink.",
  });
  q.remove = noul("Does the customer ask in `heard_now` to take one or more drinks off the order?", {
    true: "The customer cancels or removes drinks that are in `order`, and it is clear which.",
    false: "`heard_now` removes no drink, or it stops before it is clear which drink.",
  });
  return q;
}

// %% [markdown]
// ## Question 2: which drink, with which changes?
//
// **Which drink.** For a new drink, `drink` is a Choice question whose options are the
// drinks on the menu. For a drink on the order, `which` is a Choice question whose options
// are the names in `order`, plus "all the lattes" when there are two or more of a kind, plus
// "every drink". Jev always picks an option for a Choice question, even when the customer
// says only "make it iced". So a [companion Noul question](/patterns/companion-noul),
// `which.named`, asks whether the customer said which drink. When they didn't, we use the
// drink the customer talked about last, which the loop keeps track of between requests.
//
// **Which changes.** We ask the same pair of questions for each property in `PROPS`: a Noul
// question that asks whether the customer chose a value for it, such as `size.named`, and a
// Choice question for the value, such as `size`. The loop acts on one drink or one group of
// drinks per request, so we ask one set of pairs. For a new drink we read its properties
// from them, and for a drink on the order we read the changes. The remaining questions cover
// numbers and swaps:
//
// - `count`, a Choice question, is how many of the new drink the customer wants, as in "two
//   iced lattes".
// - `more`, a Noul question, asks whether the customer gives a new number for a drink on the
//   order, as in "make it two". The number is the answer to `total`, a Choice question.
// - `swap`, a Noul question, asks whether the customer wants another drink in its place, as
//   in "make that a mocha". The new drink is the answer to `swap.to`, a Choice question.
//
// We send Question 1 and Question 2 in one request. This is the [speculative
// fan-out](/patterns/fan-out) pattern. You ask the follow-up questions in the same request,
// before you know whether you need their answers, so the screen changes after one round trip
// instead of two.

// %%
/** The options of `which`: each drink, each kind there is more than one of, and every drink. */
function targets(order: Drink[]): Record<string, { cards: string[]; says: string }> {
  const out: Record<string, { cards: string[]; says: string }> = {};
  const name = names(order);
  order.forEach((d, i) => (out[name[i]] = { cards: [d.id], says: `A ${describe(d)}.` }));
  for (const kind of new Set(order.map((d) => d.drink))) {
    const cards = order.filter((d) => d.drink === kind).map((d) => d.id);
    if (cards.length > 1 && cards.length < order.length)
      out[`all the ${MENU[kind]}s`] = { cards, says: `Every ${MENU[kind]} in the order, or both of them.` };
  }
  if (order.length > 1)
    out["every drink"] = {
      cards: order.map((d) => d.id),
      says: "The whole order: all of the drinks, both of them, everything.",
    };
  return out;
}

/** Question 2: which drink, with which changes? */
function askWhichDrink(order: Drink[]): Questions {
  const q: Questions = {};
  // Which drink.
  q.drink = choice("Which drink from the menu does the customer order in `heard_now`?", DRINK_OPTIONS);
  if (order.length > 1) {
    // Jev always picks an option for a Choice, so a Noul asks first whether the customer says which drink.
    q["which.named"] = noul("Does `heard_now` say which drink in `order` the customer means?", {
      true: `\`heard_now\` picks out a drink in \`order\`: by its name ("the latte"), its place ("the second one"), what it is like ("the small one"), or against the others ("the other one", "one of the lattes", "both").`,
      false: `\`heard_now\` picks out no drink. It has no drink in it, or only "it", "that" or "that one", so the customer means the drink they talked about last.`,
    });
    q.which = choice(
      "Which drink in `order` does the customer mean in `heard_now`?",
      Object.fromEntries(Object.entries(targets(order)).map(([name, t]) => [name, t.says])),
    );
  }
  // Which changes.
  for (const p of PROP_IDS) {
    // Jev always picks an option for a Choice, so a Noul asks first whether the customer names a value.
    q[`${p}.named`] = noul(`Does the customer name a ${p} in \`heard_now\`?`, {
      true: `\`heard_now\` has a ${p} in it, such as ${PROPS[p].said}.`,
      false: `\`heard_now\` has no ${p} in it.`,
    });
    q[p] = choice(PROPS[p].ask, PROPS[p].options);
  }
  q.count = choice("Which number does the customer say for the new drink in `heard_now`?", {
    one: `"A", "an", "one", or no number.`,
    two: null,
    three: null,
  });
  if (!order.length) return q;
  q.more = noul("Does the customer give a new number in `heard_now` for a drink that is in `order`?", {
    true: `The customer says in \`heard_now\` how many of a drink in \`order\` they want now, such as "make it two" or "we need three of them".`,
    false: `\`heard_now\` gives no new number for a drink in \`order\`. Ordering one more drink by name is not a new number, and a number that starts the order of a new drink, such as "and two", is not a new number either.`,
  });
  q.total = choice("How many of the drink in `order` does the customer want in total after `heard_now`?", {
    one: null,
    two: null,
    three: null,
  });
  q.swap = noul("Does the customer ask in `heard_now` to turn a drink in `order` into a different drink from the menu?", {
    true: `The customer swaps a drink in \`order\` for another menu drink, such as "make that a mocha".`,
    false: "`heard_now` swaps no drink. Ordering a new drink as well, or changing a size, milk, temperature or syrup, is not a swap.",
  });
  q["swap.to"] = choice("Which drink from the menu does the customer want the drink in `order` to become in `heard_now`?", DRINK_OPTIONS);
  return q;
}

/** Question 1 and Question 2, for one request. */
const buildQuestions = (order: Drink[]): Questions => ({ ...askEnoughToAct(order), ...askWhichDrink(order) });

// %% [markdown]
// ## Send one request
//
// We send the state and the questions in one request, and keep the answers and how long the
// request took. The cache stores each response under the model, the state and the questions.
// In the example, three drinks are on the order when the customer says "make the first latte
// small with vanilla".

// %%
type Answer =
  | { type: "noul"; noul: number }
  | { type: "choice"; choice: string; probabilities: Record<string, number> };
type Answers = Record<string, Answer>;
interface Asked {
  answers: Answers;
  ms: number;
}

type State = ReturnType<typeof buildState>;

/** One live request. */
type AskArgs = { state: State; questions: Questions; model: string };

async function request({ state, questions, model }: AskArgs): Promise<Asked> {
  const started = performance.now();
  const response = await client.systemOne({ model, state, questions });
  const ms = Math.round(performance.now() - started);
  const answers: Answers = {};
  for (const [id, a] of Object.entries(response.answers)) {
    if (a.type === "noul") answers[id] = { type: "noul", noul: a.noul };
    if (a.type === "choice") answers[id] = { type: "choice", choice: a.choice, probabilities: a.probabilities };
  }
  return { answers, ms };
}
const ask = jsonCache("ask", request);

const drink = (id: number, kind: DrinkId, props: Partial<Drink> = {}): Drink => ({
  id: `drink_${id}`,
  drink: kind,
  size: "medium",
  milk: "whole milk",
  temperature: "hot",
  syrup: "no syrup",
  ...props,
});

const exampleOrder = [drink(1, "cappuccino"), drink(2, "latte"), drink(3, "latte")];
const exampleState = buildState(
  exampleOrder,
  "a cappuccino and two lattes please",
  "make the first latte small with vanilla",
);
const exampleQuestions = buildQuestions(exampleOrder);
const example = await ask({ state: exampleState, questions: exampleQuestions, model: TYPESAFE_MODEL });

/** One answer as text: a Noul's probability, or a Choice's top option and its probability. */
function show(a: Answers, id: string): string {
  const answer = a[id];
  if (answer.type === "noul") return answer.noul.toFixed(2);
  return `${answer.choice} (${answer.probabilities[answer.choice].toFixed(2)})`;
}

console.log(JSON.stringify(exampleState, null, 2));
console.log(`\n${Object.keys(exampleQuestions).length} questions, answered in ${example.ms} ms\n`);
console.log("Question 1: has the customer said enough to act on?");
for (const id of Object.keys(askEnoughToAct(exampleOrder))) console.log(`  ${id.padEnd(18)} ${show(example.answers, id)}`);
console.log("Question 2: which drink, with which changes?");
for (const id of Object.keys(askWhichDrink(exampleOrder))) console.log(`  ${id.padEnd(18)} ${show(example.answers, id)}`);

// %% [markdown]
// ## Turn the answers into an action
//
// In that request, `about` is 0.98, Jev picks the 1st latte for `which`, and of the
// properties only `size.named` and `syrup.named` are a yes. So the first latte becomes small
// with vanilla, and its other properties stay as they are. We make that decision, and every
// other one, in `applyAnswers()`. First, we take the first row of this table that applies:
//
// | Question 1 | Action |
// |---|---|
// | `remove` is a yes | Remove a drink |
// | `add` is a yes | Add a drink |
// | `about` is a yes, and Question 2 names a change | Edit a drink |
// | none of these | Not yet. Keep the words and wait for more |
//
// For each action, we then read these answers from Question 2:
//
// | Action | What we read |
// |---|---|
// | Add | `count` drinks of the kind Jev picks for `drink`. Each property whose `named` is a yes takes the value Jev picked for it, and the others take their fallback |
// | Edit | Each property whose `named` is a yes takes the value Jev picked for it. A yes on `swap` sets the drink to `swap.to`. A yes on `more` adds copies of the drink until there are `total` of it |
// | Remove | Nothing more. The drink comes off the order |
//
// We edit or remove this drink:
//
// | When | Drink |
// |---|---|
// | one drink on the order | that drink |
// | `which.named` is a yes | the top option of `which`: one drink, all of a kind, or every drink |
// | `which.named` is not a yes | the drink the customer talked about last, or the top option of `which` when that drink is no longer on the order |
//
// Three more rules cover answers that disagree and customers who haven't finished saying the
// change:
//
// - When `add` and `more` are both a yes, we don't add a drink. A customer who says "we need
//   two of them" is giving a new number for a drink on the order, and Jev can also take
//   those words for a new drink.
// - The loop waits to remove a drink when `which.named` is between 0.3 and 0.7, because the
//   customer hasn't made clear which drink. Taking the wrong drink off costs more than
//   waiting.
// - The loop also waits when the customer has picked a drink but Jev's answers would change
//   nothing on it. After "the large one", we know which drink, and the customer says the
//   change in the next words.
//
// We also return what changed, so the app can highlight it.

// %%
const noulOf = (a: Answers, id: string) => (a[id] as { noul: number }).noul;
const pick = (a: Answers, id: string) => (a[id] as { choice: string }).choice;
const COUNT: Record<string, number> = { one: 1, two: 2, three: 3 };

type Action = "add" | "edit" | "remove";
interface Applied {
  action: Action | null; // null means "not yet"
  order: Drink[];
  changed: string[]; // "drink_2.size" for a changed property, "drink_5" for a new card
  nextId: number;
  last: string[]; // the drinks the customer talked about last
}

function applyAnswers(order: Drink[], a: Answers, nextId: number, last: string[]): Applied {
  const yes = (id: string) => id in a && noulOf(a, id) > THRESHOLD;
  const notYet: Applied = { action: null, order, changed: [], nextId, last };
  // Question 1: has the customer said enough to act on?
  const named = PROP_IDS.filter((p) => yes(`${p}.named`));
  const change = named.length > 0 || yes("swap") || yes("more");
  const action: Action | null = yes("remove")
    ? "remove"
    : yes("add") && !yes("more")
      ? "add"
      : yes("about") && change
        ? "edit"
        : null;
  if (!action) return notYet;

  if (action === "add") {
    const added: Drink[] = [];
    for (let n = 0; n < COUNT[pick(a, "count")]; n++) {
      const d = { id: `drink_${nextId++}`, drink: DRINK_ID[pick(a, "drink")] } as Drink;
      for (const p of PROP_IDS) d[p] = named.includes(p) ? pick(a, p) : PROPS[p].fallback;
      added.push(d);
    }
    const ids = added.map((d) => d.id);
    return { action, order: [...order, ...added], changed: ids, nextId, last: ids };
  }

  // Question 2, which drink: the only one, the one the customer names, or the last one.
  const picked = order.length > 1 ? noulOf(a, "which.named") : 0;
  if (action === "remove" && order.length > 1 && picked >= CLEAR_NO && picked <= THRESHOLD) return notYet;
  const lastHere = last.filter((id) => order.some((d) => d.id === id));
  const meant =
    order.length === 1
      ? [order[0].id]
      : picked > THRESHOLD || !lastHere.length
        ? targets(order)[pick(a, "which")].cards
        : lastHere;
  if (action === "remove") {
    return { action, order: order.filter((d) => !meant.includes(d.id)), changed: [], nextId, last: [] };
  }

  // Question 2, which changes.
  const changed: string[] = [];
  const next = order.map((d) => ({ ...d }));
  for (const d of next.filter((d) => meant.includes(d.id))) {
    if (yes("swap") && DRINK_ID[pick(a, "swap.to")] !== d.drink) {
      d.drink = DRINK_ID[pick(a, "swap.to")];
      changed.push(`${d.id}.drink`);
    }
    for (const p of named) {
      if (pick(a, p) !== d[p]) {
        d[p] = pick(a, p);
        changed.push(`${d.id}.${p}`);
      }
    }
  }
  const touched = [...meant];
  if (yes("more")) {
    // "Make it two": we add copies of the drink, with the properties it has after this step.
    const first = next.find((d) => meant.includes(d.id))!;
    for (let n = meant.length; n < COUNT[pick(a, "total")]; n++) {
      const copy = { ...first, id: `drink_${nextId++}` };
      next.splice(next.indexOf(first) + 1, 0, copy);
      changed.push(copy.id);
      touched.push(copy.id);
    }
  }
  if (!changed.length && picked > THRESHOLD) return notYet;
  return { action, order: next, changed, nextId, last: touched };
}

const applied = applyAnswers(exampleOrder, example.answers, 4, []);
console.log(`action: ${applied.action}`);
for (const d of applied.order) console.log(`${d.id}  ${describe(d)}`);
console.log("changed:", applied.changed.join(", "));

// %% [markdown]
// ## Ask Jev again after every few words
//
// The loop is `hear()`. It adds the next few words to `heard_now` and sends one request with
// Question 1 and Question 2. When the answer is "not yet", it keeps the words and waits for
// more. When the customer has said enough to act on, it changes the order and moves the
// words it acted on into `said_earlier`.
//
// When the loop adds a drink, it moves only the words up to the end of the drink's name into
// `said_earlier`, and the words after the name stay in `heard_now`. After "two mochas one",
// the customer has started on something new with "one". We find where the name ends by
// matching the menu's names, in `usedBy()`. If three or more words are left over, we send
// another request for them straight away, without waiting for new words.
//
// A session keeps one customer's order between calls to `hear()`: the drinks,
// `said_earlier`, `heard_now`, and the drinks the customer talked about last.

// %%
interface Session {
  order: Drink[];
  nextId: number;
  last: string[]; // the drinks the customer talked about last
  saidEarlier: string;
  heardNow: string[];
  skip: string[]; // the rest of a drink's name, if only its start has arrived ("a matcha")
}
const newSession = (order: Drink[] = [], saidEarlier = ""): Session => ({
  order,
  nextId: order.reduce((most, d) => Math.max(most, Number(d.id.split("_")[1])), 0) + 1,
  last: order.slice(-1).map((d) => d.id),
  saidEarlier,
  heardNow: [],
  skip: [],
});

/** How many of `words` a new drink uses: up to the end of its name. The rest stay. */
function usedBy(words: string[], kind: DrinkId): { used: number; rest: string[] } {
  const name = MENU[kind].split(" ");
  // The whole name, where it comes first. "lattes" counts as "latte".
  for (let i = 0; i + name.length <= words.length; i++) {
    if (name.every((w, k) => words[i + k].startsWith(w))) return { used: i + name.length, rest: [] };
  }
  // Only the start of the name, at the end of the words: "a matcha", "a flat".
  for (let k = name.length - 1; k > 0; k--) {
    if (name.slice(0, k).every((w, j) => words[words.length - k + j] === w)) {
      return { used: words.length, rest: name.slice(k) };
    }
  }
  return { used: words.length, rest: [] };
}

interface Heard {
  earlier: string;
  heard: string;
  applied: Applied;
  asked: Asked;
  questions: number;
  state: State;
}

/** One step of the loop. It returns a result for each request it made: almost always one. */
async function hear(session: Session, words: string[], asker: typeof ask = ask): Promise<Heard[]> {
  session.heardNow.push(...words);
  const steps: Heard[] = [];
  for (;;) {
    // "A matcha" added a matcha latte. A "latte" straight after it ends the same name.
    if (session.skip.length && session.heardNow[0]?.startsWith(session.skip[0])) {
      session.saidEarlier += ` ${session.heardNow.shift()}`;
    }
    session.skip = [];
    if (!session.heardNow.length) break;
    const heard = session.heardNow.join(" ");
    const state = buildState(session.order, session.saidEarlier, heard);
    const questions = buildQuestions(session.order);
    const asked = await asker({ state, questions, model: TYPESAFE_MODEL });
    const applied = applyAnswers(session.order, asked.answers, session.nextId, session.last);
    steps.push({ earlier: session.saidEarlier, heard, applied, asked, questions: Object.keys(questions).length, state });
    if (!applied.action) break; // not yet: keep the words and wait for more
    let used = session.heardNow.length;
    if (applied.action === "add") {
      ({ used, rest: session.skip } = usedBy(session.heardNow, applied.order[applied.order.length - 1].drink));
    }
    session.saidEarlier = `${session.saidEarlier} ${session.heardNow.slice(0, used).join(" ")}`.trim();
    session.heardNow = session.heardNow.slice(used);
    session.order = applied.order;
    session.nextId = applied.nextId;
    session.last = applied.last;
    // Enough words stayed behind the drink's name for a step of their own.
    if (session.heardNow.length < STEP) break;
  }
  return steps;
}

// %% [markdown]
// ## Draw the order
//
// The app shows the order as one card per drink. We draw the cards in `renderCards()`, each
// with an SVG cup built from the drink's properties, and highlight a card or property that
// just changed. We build the menu beside the order in `renderMenu()` from `MENU` and
// `PROPS`, so the menu lists only the drinks and options the questions cover. The rest of
// the page (its styles, the input and the browser code) is in `generative_ui_page.html`.

// %%
const LIQUID: Record<DrinkId, string> = {
  latte: "#C9A27E",
  cappuccino: "#B88A5F",
  flat_white: "#A87850",
  americano: "#4B2E1E",
  mocha: "#6F4530",
  matcha_latte: "#9CC56B",
};
const CUP_HEIGHT: Record<string, number> = { small: 46, medium: 58, large: 70 };

function cup(d: Drink): string {
  const h = CUP_HEIGHT[d.size];
  const top = 92 - h;
  const iced = d.temperature === "iced";
  const body = `M22 ${top} L26 92 Q26 96 30 96 L50 96 Q54 96 54 92 L58 ${top} Z`;
  const foam = d.drink === "americano" || iced ? "" : `<ellipse cx="40" cy="${top + 7}" rx="16" ry="4" fill="#FFF8EE"/>`;
  const ice = iced
    ? [0, 1, 2].map((i) => `<rect x="${29 + i * 8}" y="${top + 10 + (i % 2) * 9}" width="9" height="9" rx="2" fill="#fff" opacity=".55" transform="rotate(${i * 14 - 10} ${33 + i * 8} ${top + 14})"/>`).join("") +
      `<line x1="47" y1="${top - 12}" x2="42" y2="90" stroke="#E551BA" stroke-width="3" stroke-linecap="round"/>`
    : [0, 1].map((i) => `<path d="M${34 + i * 12} ${top - 4} q-4 -6 0 -11 q4 -5 0 -10" fill="none" stroke="#B9B2AC" stroke-width="2" stroke-linecap="round"/>`).join("");
  return `<svg viewBox="0 0 80 100" width="80" height="100" aria-hidden="true">
    <path d="${body}" fill="${iced ? "#F4FAFC" : "#fff"}" stroke="${iced ? "#9FC6D3" : "#D8D2CC"}" stroke-width="2"/>
    <path d="M24 ${top + 5} L27.4 91 Q27.4 94 30 94 L50 94 Q52.6 94 52.6 91 L56 ${top + 5} Z" fill="${LIQUID[d.drink]}"/>
    ${foam}${ice}</svg>`;
}

const cap = (text: string) => text[0].toUpperCase() + text.slice(1);

function renderCards(order: Drink[], changed: string[] = []): string {
  if (!order.length) return `<li class="card empty" style="view-transition-name: empty">Your drinks appear here as you order.</li>`;
  const hot = (id: string) => (changed.includes(id) ? " changed" : "");
  return order
    .map((d) => {
      const title = `${d.temperature === "iced" ? "Iced " : ""}${MENU[d.drink]}`;
      const chips = (["size", "milk", "syrup"] as const)
        .filter((p) => p !== "syrup" || d.syrup !== "no syrup" || changed.includes(`${d.id}.syrup`))
        .map((p) => `<li class="chip${hot(`${d.id}.${p}`)}">${p === "syrup" && d.syrup !== "no syrup" ? `${d.syrup} syrup` : d[p]}</li>`)
        .join("");
      const titleChanged = hot(`${d.id}.drink`) || hot(`${d.id}.temperature`);
      // The card's id names its view transition, so a card that stays on the order keeps its
      // place and only a new or removed card animates.
      return (
        `<li class="card${hot(d.id)}" style="view-transition-name: ${d.id}">${cup(d)}` +
        `<h3 class="${titleChanged.trim()}">${cap(title)}</h3><ul>${chips}</ul></li>`
      );
    })
    .join("\n");
}

function renderMenu(): string {
  const drinks = Object.entries(MENU).map(([id, name]) => `<li><span class="dot" style="background: ${LIQUID[id as DrinkId]}"></span>${cap(name)}</li>`);
  const extras = ([["Size", "size"], ["Milk", "milk"], ["Syrup", "syrup"], ["Served", "temperature"]] as const).map(([label, p]) => {
    const values = Object.keys(PROPS[p].options).filter((option) => option !== PROPS.syrup.fallback);
    return `<div><dt>${label}</dt><dd>${cap(values.join(" · ").replaceAll(" milk", ""))}</dd></div>`;
  });
  return `<ul class="drinks" role="list">${drinks.join("")}</ul><dl class="extras">${extras.join("")}</dl>`;
}

// The page around the menu and the cards (styles, the input, the browser code) is a file
// beside this script. Nothing in it depends on Jev.
const PAGE = readFileSync(await download("generative_ui_page.html"), "utf8")
  .replace("<!--MENU-->", renderMenu())
  .replace("<!--CARDS-->", renderCards([]));

console.log(renderCards(applied.order, applied.changed).slice(0, 300) + " ...");

// %% [markdown]
// ## Run a spoken order through the loop
//
// The sentence below is what a speech-to-text service could produce for one long order with
// no pauses. We pass it to `hear()` three words at a time and print each request with its
// action.

// %%
const SENTENCE =
  "can I get a matcha let's make it iced with oat milk and can we add one cappuccino " +
  "and one latte actually can we add one more latte for one of the lattes can we make it " +
  "large and then the other one small and then for the small one can we do caramel syrup " +
  "with oat milk and let's make that one iced actually awesome actually let's get rid of " +
  "the cappuccino";

/** Split text into groups of `STEP` words. */
function everyFewWords(text: string): string[][] {
  const words = text.split(" ");
  const out: string[][] = [];
  for (let i = 0; i < words.length; i += STEP) out.push(words.slice(i, i + STEP));
  return out;
}

/** What changed on the screen between two orders, as short lines. */
function diff(before: Drink[], after: Drink[]): string[] {
  const lines: string[] = [];
  for (const d of before) {
    const now = after.find((other) => other.id === d.id);
    if (!now) lines.push(`- ${describe(d)}`);
    else if (describe(now) !== describe(d)) lines.push(`${describe(d)} -> ${describe(now)}`);
  }
  for (const d of after) if (!before.some((other) => other.id === d.id)) lines.push(`+ ${describe(d)}`);
  return lines;
}

interface Frame {
  earlier: string;
  heard: string;
  action: Action | null;
  html: string;
  ms: number;
  questions: number;
}
const frames: Frame[] = [];
const session = newSession();

for (const words of everyFewWords(SENTENCE)) {
  const before = session.order;
  for (const step of await hear(session, words)) {
    const action = step.applied.action ?? "not yet";
    console.log(`${String(step.asked.ms).padStart(4)} ms  ${action.padEnd(8)} ${step.heard}`);
    for (const line of diff(before, step.applied.order)) console.log(`                   ${line}`);
    frames.push({
      earlier: step.earlier,
      heard: step.heard,
      action: step.applied.action,
      html: renderCards(step.applied.order, step.applied.changed),
      ms: step.asked.ms,
      questions: step.questions,
    });
  }
}

console.log("\nThe order:");
for (const d of session.order) console.log(`  ${describe(d)}`);

// %% [markdown]
// The final order is what the customer asked for: an iced matcha latte with oat milk, a
// large latte, and a small iced latte with oat milk and caramel. The loop adds each drink in
// the first request that includes the drink's name. When the answer is "not yet", the loop
// keeps the words. It holds "for one of the lattes can we make" in `heard_now` until the
// customer says what to change.
//
// ## Open the replay and the app
//
// The questions, the rules, the loop and the page are all in place. The next cell writes
// `replay.html` next to the script. Open it in a browser to step through the spoken order
// one request at a time, with each action and how long its request took. The cell also
// prints how many questions the requests held and how long they took.

// %%
const steps = frames.map((f) => ({
  html: f.html,
  earlier: f.earlier,
  heard: f.heard,
  meta: `${f.action ?? "not yet"} · ${f.questions} questions · ${f.ms} ms`,
}));
// "<" is escaped so that no card's HTML can end the page's script early.
writeFileSync(join(import.meta.dirname, "replay.html"), PAGE.replace("/*FRAMES*/null", () => JSON.stringify(steps).replaceAll("<", "\\u003c")));

const times = frames.map((f) => f.ms).sort((x, y) => x - y);
const acted = frames.filter((f) => f.action).length;
console.log(`${frames.length} requests: ${acted} changed the order, ${frames.length - acted} "not yet"`);
console.log(`questions per request: ${Math.min(...frames.map((f) => f.questions))} to ${Math.max(...frames.map((f) => f.questions))}`);
console.log(`time per request: median ${times[Math.floor(times.length / 2)]} ms, slowest ${times[times.length - 1]} ms`);
console.log("wrote replay.html");

// %% [markdown]
// With `--live`, the script serves the app at `http://localhost:8787`:
//
// ```bash
// TYPESAFE_API_KEY=... node generative_ui.ts --live
// ```
//
// The page posts the words you say or type to `/hear`, which runs `hear()` with live
// requests in place of the cache.
//
// - If you type, press Enter when you finish. Enter sends the last words and clears the
//   input for the next order.
// - When the order has two or more of a drink and you change one, say which one, for example
//   "make the second mocha large".
// - When a card is wrong, follow the link at the foot of the page to `/last`. It returns the
//   newest request and its answers.

// %%
// `--live` starts the app, which is the same page with your own words sent to Jev.
if (process.argv.includes("--live")) {
  // /last serves the newest request and its answers. Read it first when a card is wrong.
  let lastRequest: unknown = { note: "No request yet. Type an order first." };
  const server = createServer(async (req, res) => {
    if (req.method === "GET" && req.url === "/last") {
      res.writeHead(200, { "content-type": "application/json" }).end(JSON.stringify(lastRequest, null, 2));
      return;
    }
    if (req.method !== "POST" || req.url !== "/hear") {
      res.writeHead(200, { "content-type": "text/html; charset=utf-8" }).end(PAGE);
      return;
    }
    try {
      let body = "";
      for await (const chunk of req) body += chunk;
      // The browser keeps the session between requests and sends it back with the new words.
      const { session: live, words } = JSON.parse(body) as { session: Session; words: string[] };
      // Cutting the words short could cut the part a question needs, so long input is an error.
      if (live.heardNow.length + words.length > 60) throw new Error("Jev has over 60 words to read. Press Start over");
      // We wrote the questions for plain words, in lower case with no punctuation.
      const plain = words.map((word) => word.toLowerCase().replace(/[.,!?]/g, "")).filter(Boolean);
      const heard = await hear(live, plain, request); // live, not cached
      const newest = heard[heard.length - 1];
      if (newest) {
        lastRequest = { model: TYPESAFE_MODEL, state: newest.state, action: newest.applied.action ?? "not yet", answers: newest.asked.answers };
      }
      const changed = heard.flatMap((step) => step.applied.changed);
      res.writeHead(200, { "content-type": "application/json" }).end(
        JSON.stringify({
          session: live,
          html: renderCards(live.order, changed),
          summary: live.order.length ? `The order: ${live.order.map(describe).join(", ")}.` : "The order is empty.",
          meta: newest ? `${newest.applied.action ?? "not yet"} · ${newest.questions} questions · ${newest.asked.ms} ms` : "",
        }),
      );
    } catch (error) {
      // A failed request is an error on the screen, never an empty answer.
      res.writeHead(502, { "content-type": "application/json" }).end(JSON.stringify({ error: error instanceof Error ? error.message : String(error) }));
    }
  });
  server.listen(8787, "127.0.0.1", () => console.log("Open http://localhost:8787 and order a coffee"));
} else {
  console.log("Run `node generative_ui.ts --live` with TYPESAFE_API_KEY set to try your own order.");
}

// %% [markdown]
// ## Check more spoken orders
//
// We wrote the 84 checks in `generative_ui_checks.json` by hand. Each has the order so far,
// which can be empty, the words the customer says next, and the order that should result.
// Most are one short phrase, such as "make that a large with oat milk", and two are long
// sentences like the one above. We pass each check's words to `hear()` three at a time.
// The cell prints the checks that miss, and two checks that pass with `which.named` close to
// 0.7.

// %%
interface Case {
  name: string;
  order: Drink[];
  earlier: string;
  heard: string;
  expect: string[];
}
const CASES: Case[] = JSON.parse(readFileSync(await download("generative_ui_checks.json"), "utf8"));

// Two checks that pass with `which.named` close to the threshold.
const NEAR = ["one_breath_10", "remove_which_mocha"];

let passed = 0;
let requests = 0;
for (const c of CASES) {
  const check = newSession(c.order, c.earlier);
  const trail: string[] = [];
  for (const words of everyFewWords(c.heard)) {
    for (const step of await hear(check, words)) {
      requests++;
      trail.push(`${(step.applied.action ?? "not yet").padEnd(8)} ${step.heard}`);
      // A request asks `which.named` only when the order has two or more drinks.
      if (NEAR.includes(c.name) && "which.named" in step.asked.answers) {
        console.log(`NEAR  ${step.heard}: which.named ${show(step.asked.answers, "which.named")}`);
      }
    }
  }
  const got = check.order.map(describe);
  // We sort both lists, because a check compares which drinks are on the order, not their places.
  const ok = JSON.stringify([...got].sort()) === JSON.stringify([...c.expect].sort());
  if (ok) passed++;
  if (!ok) {
    console.log(`MISS  ${c.heard}`);
    console.log(`      on the order: ${c.order.map(describe).join(" | ") || "nothing"}`);
    for (const line of trail) console.log(`        ${line}`);
    console.log(`      expected:     ${c.expect.join(" | ") || "nothing"}`);
    console.log(`      got:          ${got.join(" | ") || "nothing"}`);
  }
}
console.log(`\n${passed} of ${CASES.length} checks give the expected order (${requests} requests)`);

// %% [markdown]
// ### Why some checks miss
//
// 81 of the 84 checks give the expected order. Some of the 81 pass with an answer close to
// 0.7, and the `NEAR` lines show two of those checks. In "two mochas one of them with almond
// milk please", `which.named` is 0.76, so only one mocha gets almond milk. Jev's answers
// vary a little from run to run, so a check like this one can miss in the next run.
//
// The three misses come from acting before the customer finishes the sentence. In each, Jev
// takes part of a phrase for a whole phrase.
//
// - **The customer gives a number before the drink.** With a latte on the order, Jev reads
//   "I'd like three" as "make it three", and the loop adds two more lattes. The customer
//   says "cappuccinos" in the next three words.
// - **The customer removes two drinks in one sentence.** In "take off the flat white and the
//   americano", the loop removes the flat white at "and". From "the americano" alone, Jev
//   can't tell that the customer wants it removed.
// - **The customer asks a question.** The customer asks "is oat milk extra", and after "is
//   oat milk" the loop puts oat milk in the cappuccino.
//
// The loop acts on the first drink, change or removal it hears. That is what puts drinks on
// the screen mid-sentence, and the loop never goes back to change it when later words
// arrive.
//
// Each fix below makes the loop act a little later, so some drinks reach the screen later:
//
// - **Hold a change until the next words.** Show a new card or change as unconfirmed, ask
//   again when the next few words arrive, and undo it if Jev's answers no longer support it.
//   The card still appears mid-sentence, but the order is settled one request later.
// - **Wait after "and" or a number.** A customer who stops on either hasn't finished the
//   phrase. Those phrases take one more request.
// - **Send more words at a time.** A larger `STEP` gives Jev fewer half phrases, but every
//   drink appears later.
//
// ## Known limits
//
// The loop doesn't handle three cases:
//
// - **More than three of a drink.** The `count` and `total` questions offer one, two or
//   three. For bigger orders, add options to both questions and to `COUNT`.
// - **Fewer of a drink.** The loop uses `total` only to add copies, so "make it one" leaves
//   two lattes on the order. To handle it, remove the extra copies in `applyAnswers()` when
//   `total` is lower than the number on the order.
// - **Two changes in one request.** In one request, the loop acts on one drink, on all of
//   one kind, or on every drink. When three words hold two new drinks, we add the one Jev
//   picks for `drink`, we keep the words after its name for the next request, and we lose a
//   drink the customer named before it.
//
// ## Test it on your own orders
//
// Before you put the loop in front of customers:
//
// - **Collect checks from your own customers.** Record what they say, write down the order
//   each one should give, and run them the way the checks above run. Add each miss as a new
//   check.
// - **Test the thresholds on those checks.** 0.7 and 0.3 are starting points. Read the
//   answers to your own checks before you move a threshold, and don't pick a value that only
//   fixes one or two checks.
// - **Decide what to do with a borderline answer.** An answer between 0.3 and 0.7 means Jev
//   can't tell from the words. Here the loop waits to remove a drink when `which.named` is
//   borderline, and counts other borderline answers as no.
//
// With two mochas on the order, a customer who says "remove mocha" hasn't said which one.
// `which.named` is 0.68 in the `NEAR` lines above, so the loop waits for more words. If the
// customer stops there, the order doesn't change. Your screen could ask "Which mocha, or
// both?" instead. The [Generative UI demo](/demos/generative-ui) shows a borderline answer
// as a suggestion the user can click.

// %% [markdown]
// ## Open the example request in the playground
//
// The link below opens the example request from above, with all 19 questions. Edit
// `heard_now` there to see how the answers change.

// %%
const playgroundLink = makePlaygroundLink({ state: exampleState, questions: exampleQuestions });
display(markdown(`🔗 [Open in the TypeSafe playground](${playgroundLink})`));
