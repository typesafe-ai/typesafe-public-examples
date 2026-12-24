// %% [markdown]
// # Double-checking citations
//
// An LLM answers a question and attaches citations: for each claim, a section of a source
// document and the quote it rests on. Some of those citations are wrong or hallucinated:
// the quote can be missing from the document altogether, or sit in it word for word while
// its context says the opposite of the claim.
//
// Checking one by hand is slow: find the document, find the quote inside it, then read
// enough of its context to tell whether it backs the claim up.
//
// To automate that check, we first look for missing quotes with an ordinary string match,
// and then we use a `Choice` question to read each surviving quote's context and decide
// whether it supports the claim.
//
// ```mermaid
//   %%{init: {"flowchart": {"wrappingWidth": 330}}}%%
// flowchart LR
//     cite["source document + citation"]
//
//     match{"is the quote<br/>in the source?"}
//     fab["mark <b>fabricated</b>"]
//
//     subgraph request[" "]
//         q["Choice &mdash; how does the<br/>section relate to the claim?<br/>supports &rarr; mark <b>verified</b><br/>contradicts &rarr; mark <b>contradicted</b><br/>says nothing &rarr; mark <b>unsupported</b>"]
//     end
//
//     check{"confidence<br/>&ge; 0.8?"}
//     stand["let the verdict stand"]
//     review["a human confirms it"]
//
//     cite --> match
//     %% the two edges that reach the call come first, so they stay adjacent; the
//     %% string match's own verdict is declared last and lands below them
//     match -- "found" --> request
//     match -- "no quote" --> request
//     match -- "not found" --> fab
//     request --> check
//     check --> stand
//     check --> review
// ```
//
// Below, eight citations from an LLM's answer about RFC 7519 (JSON Web Token) go through the
// check. The four accurate ones came back `verified` at confidence 0.98 or higher. All four
// planted failures were caught: a fabricated quote, a contradicted claim, and two
// unsupported citations, one of them sent to a human.
//
// `checkCitation()`, the function you build here, takes a source document and one citation
// and returns one of four verdicts: `verified`, `unsupported`, `contradicted`, or
// `fabricated`. It also returns a confidence that flags the ones a human should look at.

// %% [markdown]
// ## Setup
//
// ```bash
// mkdir citation_check && cd citation_check
// curl -fsSLO https://raw.githubusercontent.com/typesafe-ai/typesafe-public-examples/pub-20261215-356542/cookbooks/citation_check/citation_check.ts
// curl -fsSLO https://raw.githubusercontent.com/typesafe-ai/typesafe-public-examples/pub-20261215-356542/cookbooks/citation_check/package.json
// npm install
// node citation_check.ts
// ```
//
// `npm install` installs the dependencies `package.json` names, and Node 22.18 or later runs
// the `.ts` file as it is.
//
// The code replays saved answers, so it runs as published without an API key. To change a
// request, set `TYPESAFE_API_KEY`.
//
// Numbers below came from `jev-1.14.0` on 2026-11-03.

// %%
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { basename, dirname, join } from "node:path";

import { createJsonCache, display, makePlaygroundLink, markdown } from "@typesafe-ai/cooksafe";
import { choice, TypeSafeClient } from "@typesafe-ai/sdk";

const TYPESAFE_MODEL = "jev-1.14.0"; // the page's model; "jev-latest" runs the newest, live
const AUTO_ACCEPT = 0.8; // start high for more human review as you build trust in the model

const client = new TypeSafeClient({
  apiKey: process.env.TYPESAFE_API_KEY ?? "cache-only",
  baseURL: process.env.TYPESAFE_ENDPOINT,
  timeout: 120_000,
});

const EXAMPLES =
  "https://raw.githubusercontent.com/typesafe-ai/typesafe-public-examples/pub-20261215-356542/cookbooks/citation_check";

/** Fetch one of this cookbook's files from typesafe-public-examples unless it is on disk. */
async function download(name: string): Promise<string> {
  const path = join(import.meta.dirname, name);
  if (!existsSync(path)) {
    const url = `${EXAMPLES}/${name}`;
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

const CACHE = join(import.meta.dirname, "citation_check_cache.json");
// true fills CACHE with the published answers, so the run makes no requests. To run
// live, set it to false and delete CACHE; a CACHE already on disk is never overwritten.
const DOWNLOAD_CACHE = true;
if (DOWNLOAD_CACHE) {
  await download(basename(CACHE));
}
const jsonCache = createJsonCache(CACHE);

// %% [markdown]
// ## Load the source and the citations
//
// The source is [RFC 7519](https://www.rfc-editor.org/rfc/rfc7519.html) (JSON Web Token),
// fetched from rfc-editor.org and committed next to this cookbook as `rfc7519.txt`. The code
// below strips the page headers and footers, then splits the text into numbered sections.
//
// The eight citations in `citations.json` were written by an LLM against the RFC. Four are
// accurate; we edited the other four to fail the check.

// %%
type Citation = { id: string; claim: string; quote: string | null; section: string };

/** RFC 7519 verbatim, minus the page headers and footers that interrupt its paragraphs. */
async function loadSource(): Promise<string> {
  const lines: string[] = [];
  // a line ends at \n, \r\n, or a lone \r
  for (const line of readFileSync(await download("rfc7519.txt"), "utf8").split(/\r\n?|\n/)) {
    const bare = line.replace(/^\f+/, "");
    if (/^Jones, et al\.\s.*\[Page \d+\]$/.test(bare)) {
      continue;
    }
    if (/^RFC 7519\s+JSON Web Token \(JWT\)\s+May 2015$/.test(bare)) {
      continue;
    }
    lines.push(bare);
  }
  return lines.join("\n").replace(/\n{3,}/g, "\n\n");
}

/** Map each numbered section ("4.1.3") to its text, split on the RFC's header lines. */
function splitSections(source: string): Map<string, string> {
  const boundary = /^(?:(\d+(?:\.\d+)*)\.  .+|Appendix [A-Z]\..*)$/gm;
  const marks = [...source.matchAll(boundary)];
  const sections = new Map<string, string>();
  for (const [i, mark] of marks.entries()) {
    if (mark[1] === undefined) {
      continue; // an appendix header only terminates the section before it
    }
    const end = i + 1 < marks.length ? marks[i + 1].index : source.length;
    sections.set(mark[1], source.slice(mark.index, end).trim());
  }
  return sections;
}

const SOURCE = await loadSource();
const SECTIONS = splitSections(SOURCE);
const CITATIONS: Citation[] = JSON.parse(readFileSync(await download("citations.json"), "utf8"));

console.log(
  `${SOURCE.length.toLocaleString("en-US")} characters, ${SECTIONS.size} numbered sections, ${CITATIONS.length} citations`,
);
console.log("\nA citation with a quote:");
console.log(JSON.stringify(CITATIONS[1], null, 2));
console.log("\nA claim-only citation:");
console.log(JSON.stringify(CITATIONS.find((c) => c.quote === null), null, 2));

// %% [markdown]
// ## Find each quote in the source
//
// A quote that is not in the source is fabricated, and no model is needed to find that out.
// Normalize whitespace and curly quotes so a quote still matches across the RFC's line
// wraps, then look for it as a substring. A match also says which section the quote came
// from, and that section is the text the model reads in the next step.
//
// A citation can name a section without quoting anything from it. There is nothing to match
// in that case, so take the section the citation names and go straight to the model.

// %%
/** Collapse whitespace and fold curly quotes, so a quote matches across line wraps. */
function normalize(text: string): string {
  const folded = text.replace(/[“”]/g, '"').replace(/[‘’]/g, "'");
  return folded.replace(/\s+/g, " ").trim();
}

/** Section numbers in reading order: "4.1.3" after "4.1", "10" after "9". */
function bySectionNumber(a: string, b: string): number {
  const x = a.split(".").map(Number);
  const y = b.split(".").map(Number);
  for (let i = 0; i < Math.min(x.length, y.length); i++) {
    if (x[i] !== y[i]) return x[i] - y[i];
  }
  return x.length - y.length;
}

/** The number of the section that contains the quote verbatim, or null. */
function findQuote(sections: Map<string, string>, quote: string): string | null {
  const needle = normalize(quote);
  for (const number of [...sections.keys()].sort(bySectionNumber)) {
    if (normalize(sections.get(number)!).includes(needle)) {
      return number;
    }
  }
  return null;
}

/** Step 1 for one citation: a status, plus the section step 2 will read. */
function locate(sections: Map<string, string>, citation: Citation): [string, string | null] {
  if (citation.quote === null) {
    const section = sections.get(citation.section);
    if (section === undefined) throw new Error(`no section ${citation.section} in the source`);
    return ["section-only", section];
  }
  const number = findQuote(sections, citation.quote);
  if (number === null) {
    return ["missing", null];
  }
  return ["found", sections.get(number)!];
}

for (const citation of CITATIONS) {
  const [status, section] = locate(SECTIONS, citation);
  const where = section ? `section of ${section.length.toLocaleString("en-US")} chars` : "not in the source";
  console.log(`${citation.id.padEnd(18)}${status.padEnd(14)}${where}`);
}

// %% [markdown]
// ## Verify whether the source supports the claim
//
// A citation that still has a quote at this point matches the source word for word. That is
// not enough: the quote can be accurate and the claim built on top of it still wrong.
// Deciding that takes the quote's context, the section step 1 found.
//
// One `Choice` question per surviving citation covers the three ways a section can relate
// to a claim.
// The option with the highest probability is the verdict, and `AUTO_ACCEPT` (0.8 in the
// code above) decides what happens to it:
//
// - confidence at or above 0.8: the verdict stands on its own;
// - below 0.8: a human confirms the verdict before anything acts on it.
//
// This is the [routing by confidence](/patterns/confidence-routing) pattern.
// Start high, and lower the threshold as you see how the model does on your own documents.

// %%
const QUESTIONS = {
  relation: choice("How does the section relate to the claim?", {
    supports: "The section states the claim or directly implies that it is true",
    contradicts: "The section states the opposite of the claim or implies it is false",
    says_nothing: "The section does not address what the claim asserts, either way",
  }),
};

type Relation = keyof typeof QUESTIONS.relation.criteria;

const RELATION_TO_VERDICT: Record<Relation, string> = {
  supports: "verified",
  contradicts: "contradicted",
  says_nothing: "unsupported",
};

type AskArgs = { claim: string; section: string; relation: typeof QUESTIONS.relation; model: string };
type Answer = {
  choice: Relation;
  probabilities: Record<Relation, number>;
  confidence: number;
  seconds: number;
  input_tokens: number;
  output_tokens: number;
};

const ask = jsonCache("ask", async ({ claim, section, relation, model }: AskArgs): Promise<Answer> => {
  const started = performance.now();
  const response = await client.systemOne({
    state: { claim, section },
    questions: { relation },
    model,
  });
  const answer = response.answers.relation;
  return {
    choice: answer.choice,
    probabilities: answer.probabilities,
    confidence: answer.confidence,
    seconds: Math.round((performance.now() - started) / 10) / 100,
    input_tokens: response.usage.input_tokens ?? 0,
    output_tokens: response.usage.output_tokens ?? 0,
  };
});

type Verdict = { verdict: string; confidence: number | null; auto: boolean };

/** Fold step 1 and step 2 into one of the four labels, plus an auto-or-review flag. */
function verdict(status: string, answer: Answer | null): Verdict {
  if (status === "missing") {
    // confidence null: no model was called, so there is no model confidence to report
    return { verdict: "fabricated", confidence: null, auto: true };
  }
  return {
    verdict: RELATION_TO_VERDICT[answer!.choice],
    confidence: answer!.confidence,
    auto: answer!.confidence >= AUTO_ACCEPT,
  };
}

async function checkCitation(sections: Map<string, string>, citation: Citation) {
  const [status, section] = locate(sections, citation);
  const answer =
    section !== null
      ? await ask({ claim: citation.claim, section, relation: QUESTIONS.relation, model: TYPESAFE_MODEL })
      : null;
  return { id: citation.id, status, answer, ...verdict(status, answer) };
}

// %% [markdown]
// ## Check every citation
//
// All eight citations through the same check:

// %%
console.log(
  `${"citation".padEnd(18)}${"quote".padEnd(14)}${"relation".padEnd(14)}${"conf".padStart(6)}  ${"verdict".padEnd(13)}${"action".padStart(7)}`,
);
for (const citation of CITATIONS) {
  const result = await checkCitation(SECTIONS, citation);
  const answer = result.answer;
  const relation = answer ? answer.choice : "-";
  const conf = answer ? answer.confidence.toFixed(2) : "-";
  const action = result.auto ? "auto" : "review";
  console.log(
    `${result.id.padEnd(18)}${result.status.padEnd(14)}${relation.padEnd(14)}${conf.padStart(6)}` +
      `  ${result.verdict.padEnd(13)}${action.padStart(7)}`,
  );
}

// %% [markdown]
// Four citations came back `verified`, one `fabricated`, one `contradicted`, and two
// `unsupported`.
//
// - `epoch_seconds`, `aud_reject`, `clock_skew`, and `duplicate_names` are the accurate
//   four. All of them came back `verified` at confidence 0.98 or higher, well above
//   `AUTO_ACCEPT`.
// - `sig_reporting` never reached the model. Its quote is not in the RFC, so the string
//   match alone marks it `fabricated`.
// - `exp_required` quotes section 4.1.4 word for word, and the same section says "Use of
//   this claim is OPTIONAL", so it is `contradicted`, at confidence 1.00.
// - `pii_encryption` and `iat_future` came back `unsupported`. `iat_future` scored 0.97,
//   above the threshold, so it was settled without a human. `pii_encryption` scored 0.56,
//   under the threshold, so it went to a human. It shows why the string match is not enough
//   on its own: its quote is in the source word for word, and the section it came from says
//   nothing about the claim.
//
// To point this at your own data, replace `rfc7519.txt` and `citations.json`.
// `loadSource()` and `splitSections()` are written for an RFC's layout, so a document of
// another shape needs its own parsing.
//
// The string match is exact after normalization: a quote that is truncated or lightly
// reworded comes back as `fabricated`. A production system that tolerates sloppy quoting
// would need fuzzy matching instead.
//
// ## Open it in the playground
//
// The link holds one citation's claim and section, plus the question. Open it to run the
// same call live in the browser.

// %%
const example = CITATIONS.find((c) => c.id === "exp_required")!;
const [, exampleSection] = locate(SECTIONS, example);
const playgroundLink = makePlaygroundLink({
  state: { claim: example.claim, section: exampleSection },
  questions: QUESTIONS,
});
display(markdown(`🔗 [Open in the TypeSafe playground](${playgroundLink})`));
