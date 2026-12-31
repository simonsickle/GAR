"use strict";

const $ = id => document.getElementById(id);
const esc = value => String(value).replace(/[&<>"']/g, c => ({
  "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
})[c]);
const fmt = n => n.toLocaleString("en-US");
const pct = v => (v * 100).toFixed(1) + "%";
const seconds = n => n.toFixed(2) + " s";
const delta = v => (v > 0 ? "+" : v < 0 ? "−" : "") + Math.abs(v * 100).toFixed(1);
const sign = v => v > 0 ? "positive" : v < 0 ? "negative" : "";
const interval = values => values.map(delta).join(" to ");
const oneOf = (keys, key, fallback) => keys.includes(key) ? key : fallback;
const tag = (text, tone = "") => `<span class="result ${tone}">${esc(text)}</span>`;
const choose = (id, items, selected) => {
  $(id).innerHTML = items.map(([key, text]) =>
    `<option value="${esc(key)}">${esc(text)}</option>`).join("");
  $(id).value = selected;
};
const table = (headers, rows) => `<div class="scroll"><table><thead><tr>${
  headers.map(h => `<th scope="col">${esc(h)}</th>`).join("")
}</tr></thead><tbody>${rows.map(row =>
  `<tr><th scope="row">${esc(row[0])}</th>${row.slice(1).map(v => `<td>${esc(v)}</td>`).join("")}</tr>`
).join("")}</tbody></table></div>`;

const studies = {
  hotpot: ["Two sources", "HotpotQA", "Fresh bridge and comparison questions"],
  musique: ["Longer chains", "MuSiQue-Ans", "Equal numbers of two-, three- and four-hop questions"],
  squad: ["One source", "SQuAD 1.1", "Fresh single-passage questions"],
  small: ["Compact model", "HotpotQA · 4B", "A subset of the two-source questions with the compact model"],
  withheld: ["Source removed", "Missing evidence", "The labeled SQuAD source was removed"]
};
const labels = {
  rag: "One-pass RAG", gar: "One-pass GAR", iterative: "Iterative RAG",
  "refine-rag": "RAG + follow-up", "matched-rag": "Matched RAG", igar: "Iterative GAR",
  once: "GAR · new reader", early: "GAR · early stop"
};
const measures = {
  em: ["Exact answer", "Answers are normalized for case, punctuation, articles and whitespace. An empty answer counts as a miss."],
  grounded_em: ["Exact + citations", "Both the answer and the entire cited passage set must match. Missing or extra citations count as a miss."],
  all_retrieved: ["All sources found", "The final five passages must include every labeled source, regardless of what was cited or answered."],
  f1: ["Answer F1", "Mean of each answer’s token F1 against its best reference. Partial word overlap earns credit."],
  abstain: ["Abstention", "A blank answer is the target here. Another passage might still contain a valid answer."]
};
const transitions = {
  advanced: "The search added at least one new passage.",
  exhausted: "No new passage made the shortlist.",
  repeated: "The proposed queries repeated earlier search terms.",
  limit: "The reader requested more evidence at the round limit.",
  answered: "The reader gave an answer with citations.",
  insufficient: "The evidence was insufficient for a cited answer.",
  empty: "Search returned no passages."
};

let data, key, exp, control, metric, filters, visible, position;
let filter = "all";
const removed = () => key === "withheld";
const eventName = () => removed() ? "Abstention" : "Exact answer";
const outcome = () => removed() ? "abstain" : "em";
const doc = id => data.sources[exp.dataset][id];
const name = id => doc(id)[0] || id;
const initials = () => exp.keys.filter(k => k !== "igar");

function switchExperiment(selected, against = "gar", id) {
  key = oneOf(Object.keys(data.experiments), selected, "hotpot");
  exp = data.experiments[key];
  control = oneOf(initials(), against, "gar");
  metric = oneOf(removed() ? ["abstain"] : Object.keys(measures).slice(0,4), metric, outcome());
  const options = Object.keys(data.experiments).map(k => [k, studies[k][0]]);
  $("model").textContent = exp.model.split("-Q4")[0].replace("Qwen4-35B-A3B","Qwen4");
  $("tabs").innerHTML = options.map(([k, title]) =>
    `<button type="button" data-trial="${k}" aria-pressed="${k === key}">${title}</button>`
  ).join("");
  choose("dataset", options, key);
  $("title").textContent = studies[key][1];
  $("scope").textContent = `${fmt(exp.n)} questions · ${fmt(exp.docs)} passages. ${studies[key][2]}.`;
  const activeMetrics = removed() ? ["abstain"] : Object.keys(measures).slice(0,4);
  choose("measure", activeMetrics.map(k => [k, measures[k][0]]), metric);
  $("measure").disabled = activeMetrics.length === 1;
  const controls = initials().map(k => [k, labels[k]]);
  choose("control", controls, control);
  choose("compare", controls, control);
  const groups = [...new Set(exp.cases.map(item => item.group))].sort();
  choose("group", [["", "All groups"], ...groups.map(g => [g,g])], "");
  $("group-label").hidden = groups.length < 2;
  $("search").value = "";
  filter = "all";
  drawSummary();
  drawDetails();
  drawBudget(2);
  filterCases(id, false);
}

function changeControl(value) {
  control = oneOf(initials(), value, "gar");
  $("control").value = control;
  $("compare").value = control;
  const id = visible[position]?.id;
  drawSummary();
  drawGroups();
  filterCases(id);
}

function headline(label, value, caption, style = "") {
  return `<div class="${style}"><span class="muted">${esc(label)}</span><strong>${esc(value)}</strong><small>${esc(caption)}</small></div>`;
}

function drawSummary() {
  const a = exp.scores.igar, b = exp.scores[control];
  const effect = exp.comparisons[control][metric];
  const count = cell => metric === "f1" ? "Mean token F1" :
    `${fmt(Math.round(cell[metric]*exp.n))} of ${fmt(exp.n)} questions`;
  const cost = removed() ? headline("Same outcome", fmt(effect.ties), "Both answered or both abstained") :
    headline("Mean time", seconds(a.seconds), `vs ${seconds(b.seconds)} for ${labels[control]}`);
  $("headline").innerHTML = [
    headline(labels.igar, pct(a[metric]), count(a), "decision"),
    headline(labels[control], pct(b[metric]), count(b)),
    headline("Difference in points", delta(effect.difference), `95% interval from ${interval(effect.ci95)}`, sign(effect.difference)),
    cost
  ].join("");
  const extra = !removed();
  const title = metric === "f1" ? "F1" : "Rate";
  const head = extra ? '<th>Time</th><th class="extra">Calls</th><th class="extra">Tokens out</th>' : "<th>Count</th>";
  const rows = exp.keys.filter(k => !["once","early"].includes(k) || k === control);
  const board = rows.map(k => {
    const stat = exp.scores[k];
    const value = stat[metric];
    const role = k === "igar" ? "main" : k === control ? "selected" : "";
    const label = k === "igar" ? labels[k] : `<button type="button" title="Compare against ${labels[k]}" data-control="${k}">${labels[k]}</button>`;
    const stats = extra ? `<td>${seconds(stat.seconds)}</td><td class="extra">${stat.calls.toFixed(2)}</td><td class="extra">${stat.output_tokens.toFixed(0)}</td>` :
      `<td>${fmt(stat.blank)}</td>`;
    return `<tr class="${role}"><th scope="row">${label}</th>
      <td class="scale"><div class="track"><span class="bar" style="width:${pct(value)}"></span></div></td>
      <td>${pct(value)}</td>${stats}</tr>`;
  });
  $("methods").innerHTML = `<thead><tr><th>Method</th><th class="scale" aria-label="Scale from zero to one hundred percent"></th><th>${title}</th>${head}</tr></thead><tbody>${board.join("")}</tbody>`;
  const units = removed() ? "RAG, GAR and iterative RAG come from the original study." : "Time, calls and generated tokens are means per question.";
  const extraNote = exp.supplemental ? " RAG + follow-up was tested separately after the two-source result." : "";
  $("explain").textContent = `${measures[metric][1]} ${units}${extraNote}`;
  const who = measures[metric][0];
  $("instruction").textContent = `${who} · Iterative GAR scored higher on ${fmt(effect.wins)} of ${fmt(exp.n)} questions, lower on ${fmt(effect.losses)}, and tied on ${fmt(effect.ties)}.`;
}

function drawGroups() {
  drawCoverage();
  const entries = Object.entries(exp.groups);
  const pair = entries[0]?.[1][control] ? control : "gar";
  $("slices").innerHTML = entries.length < 2 ? "" : `
    <details class="block"><summary>Breakdown by question type</summary><div>
    ${table(["Group","Questions",labels.igar,labels[pair],"Difference"],entries.map(([g,r]) =>
      [g,fmt(r.igar.n),pct(r.igar[metric]),pct(r[pair][metric]),delta(r.igar[metric]-r[pair][metric])+" pts"]
    ))}
    <p>${measures[metric][0]} by question type. These smaller comparisons are exploratory.</p></div></details>`;
}

function drawCoverage() {
  $("coverage").hidden = removed();
  if (removed()) return;
  const rows = exp.coverage[control];
  const groups = [
    ["gained", "Only iterative GAR"], ["lost", "Only " + labels[control]], ["both", "Both"], ["neither", "Neither"]
  ];
  const signed = n => (n > 0 ? "+" : "") + fmt(n);
  const [a, b] = [exp.scores.igar, exp.scores[control]];
  const attempts = (label, s) => {
    const exact = Math.round(exp.n * s.em);
    const blank = Math.round(exp.n * s.abstain);
    const answers = exp.n - blank;
    return [label, fmt(exact), fmt(answers - exact), fmt(blank), answers ? pct(exact / answers) : "—"];
  };
  $("coverage-body").innerHTML = `
    <p>Compare iterative GAR with ${labels[control]}. A complete set contains every reference passage in the final five. Wins and losses count changes in exact answers.</p>
    ${table(["Complete set", "Questions", "Wins", "Losses", "Net"], groups.map(([key, label]) => {
      const g = rows[key];
      return [label, fmt(g.n), fmt(g.wins), fmt(g.losses), signed(g.wins - g.losses)];
    }))}
    <p>The systems can also interpret passages differently. The counts describe where scores changed. They cannot isolate the cause.</p>
    ${table(["Method", "Exact", "Other answer", "Blank", "Exact if answered"], [
      attempts(labels.igar, a), attempts(labels[control], b)
    ])}
    <p>Other answers include partial matches and different wordings. A system that abstains less can give more exact answers and more nonmatching answers.</p>`;
}

function drawDetails() {
  drawGroups();
  $("attribution").hidden = key !== "hotpot";
  if (key === "hotpot") {
    const {scores:s, contrasts:c} = data.analysis.attribution;
    const methods = [
      ["Question search","question_once","question_loop"],
      ["Three guesses first","draft_once","draft_loop"]
    ];
    $("factor").innerHTML = `<p>Use the same new reader with and without the initial guesses. Either stop after it sees one set of sources, or plan a follow-up before trying to answer.</p>
    ${table(["Starting point","One pass","With refinement","Change","Time per question"],methods.map(([label,x,y]) =>
      [label,pct(s[x].em),pct(s[y].em),delta(s[y].em-s[x].em)+" pts",seconds(s[x].seconds)+" → "+seconds(s[y].seconds)]
    ))}
    <p>Drafting changed exact answers by ${delta(c.draft_once_minus_question_once.em.difference)} points in one pass and ${delta(c.draft_loop_minus_question_loop.em.difference)} points with refinement. The latter comparison has a paired 95% interval from ${interval(c.draft_loop_minus_question_loop.em.ci95)} points.</p>
    <p>GAR · new reader pairs the original GAR search with the new reader and stops after one pass. Letting GAR answer immediately and ask for more evidence only if needed reached ${pct(s.draft_early.em)} in ${seconds(s.draft_early.seconds)} on average. Choose GAR · early stop above to compare individual decisions.</p>`;
  }
  const special = key === "small" ? `<p>The larger Qwen4 model scored ${pct(data.analysis.model_transfer.qwen4.igar.em)} exact with iterative GAR on these same ${fmt(exp.n)} questions.</p>` : "";
  $("notes").innerHTML = `<p>One-pass RAG searches the question and answers. One-pass GAR proposes three answers before search, then checks them explicitly. Iterative RAG lets that drafter see five passages first.</p>
    <p>Iterative GAR uses its guesses to find evidence, then refines the search. The reader sees numbered source text without the guesses. Matched RAG follows the same steps but shows the drafter an initial search. RAG + follow-up skips the drafting call and starts with the question matches.</p>
    <p>The same pooled corpus, BM25 search and five final slots are used within each trial. Model calls, distinct passages seen across rounds and generated tokens can differ. The timer excludes model loading and indexing. The server ran locally with greedy decoding and prompt reuse off.</p>
    <p>Intervals use 5,000 paired bootstrap resamples of questions. The prespecified test compares iterative GAR with one-pass GAR on exact answers for the two-source set. Other comparisons are exploratory. The same question may appear in the compact model or early-stop checks. These custom tests use public validation questions, which the model could have encountered during training.</p>
    <p>Source labels are passage-level. A matching citation does not prove the answer. Corroborating text may also exist in an unlabeled passage. Inspect the source text below.</p>${special}`;
}

function drawBudget(selected) {
  const base = outcome();
  const caps = Object.keys(exp.depth).map(Number);
  if (key === "hotpot") caps.unshift(1);
  const pick = oneOf(caps, selected, 2);
  const values = n => n === 1 ? exp.scores.once : exp.depth[n].scores;
  $("cap-intro").textContent = `${eventName()} for iterative GAR with different round limits. Choose a limit to compare it with the full run.`;
  $("caps").innerHTML = caps.map(n => `
    <button data-cap="${n}" type="button" aria-pressed="${n === pick}">
      <span class="small-cap">${n} ${n === 1 ? "round" : "rounds"}</span>
      <strong>${pct(values(n)[base])}</strong>
      <small>${seconds(values(n).seconds)}</small>
    </button>`).join("");
  const last = caps.at(-1);
  const effect = pick === 1 ? exp.comparisons.once[base] : exp.depth[pick].full_minus_cap;
  const qualifier = pick === 1 ? "One round uses the immediate reader from the separate early-stop run." :
    `${fmt(exp.depth[pick].reached)} of ${fmt(exp.n)} questions reached round ${pick}.`;
  const extra = values(last).seconds - values(pick).seconds;
  const result = pick === last ?
    "This is the full run. Each question stopped when it had a cited answer, could make no progress or reached the limit." :
    `Allowing up to ${last} rounds changed ${eventName().toLowerCase()} rate by ${delta(effect.difference)} points. Mean time changed by ${Math.abs(extra) < .005 ? "less than 0.01 s" : seconds(extra)} per question.`;
  $("effect").textContent = `${qualifier} ${result}`;
}

function filterCases(id, update = true) {
  const comparable = item => item.runs.igar[metric] - item.runs[control][metric];
  filters = [
    ["all", "All", () => true],
    ["wins", "Loop higher", item => comparable(item) > 0],
    ["losses", "Loop lower", item => comparable(item) < 0],
    ["deep", "3+ rounds", item => item.runs.igar.rounds.length >= 3]
  ];
  if (removed()) {
    filters.push(["answered","Answered anyway", item => !item.runs.igar.abstain]);
  } else {
    filters.push(
      ["new","All guesses missed, answer exact", item => item.runs.igar.outside === 1],
      ["gained","Only loop found all sources", item => item.runs.igar.all_retrieved && !item.runs[control].all_retrieved],
      ["lost","Only control found all sources", item => !item.runs.igar.all_retrieved && item.runs[control].all_retrieved],
      ["citation","Exact with citation mismatch", item => item.runs.igar.em && !item.runs.igar.grounded_em],
      ["blank","Abstained", item => item.runs.igar.abstain]
    );
  }
  const query = $("search").value.trim().toLowerCase();
  const group = $("group").value;
  const matches = exp.cases.filter(item => (!group || item.group === group)
    && (!query || [item.id, item.question, ...item.answers, ...(item.removed?.answers || [])].join(" ").toLowerCase().includes(query)));
  filter = oneOf(filters.map(([k]) => k), filter, "all");
  $("filters").innerHTML = filters.map(([key,label,fn]) => {
    const n = matches.filter(fn).length;
    return `<button type="button" data-filter="${key}" aria-pressed="${filter === key}" ${n || key === "all" ? "" : "disabled"}>${label}<span>${fmt(n)}</span></button>`;
  }).join("");
  const fn = filters.find(([k]) => k === filter)[2];
  visible = matches.filter(fn);
  position = Math.max(0, visible.findIndex(item => item.id === id));
  drawCase(update);
}

function sourceText(text, facts) {
  const parts = [];
  for (const {quote} of facts) {
    const index = text.indexOf(quote);
    if (index >= 0) parts.push([index,index+quote.length]);
  }
  let rendered = "", start = 0;
  for (const [i, end] of parts.sort((a,b) => a[0]-b[0])) {
    if (i < start) continue;
    rendered += esc(text.slice(start, i)) + `<mark>${esc(text.slice(i,end))}</mark>`;
    start = end;
  }
  return rendered + esc(text.slice(start));
}

function sources(ids, item, label, {cited=[], facts=[], prior=[]} = {}) {
  if (!ids.length) return "";
  const contents = ids.map(id => {
    const [title,text] = doc(id);
    const badges = [
      cited.includes(id) ? "Cited" : "",
      item.gold.includes(id) ? "Reference" : "",
      prior.length && !prior.includes(id) ? "New" : ""
    ].filter(Boolean);
    return `<details><summary>${esc(title || id)} <small>${badges.join(" · ")}</small></summary>
        <p>${sourceText(text, facts.filter(f => f.document === id))}</p>
        <p class="muted">Source ID · ${esc(id)}</p></details>`;
  }).join("");
  return `<details class="sources"><summary>${esc(label)} (${ids.length})</summary>${contents}</details>`;
}

function evidence(facts) {
  return facts.map(fact =>
    `<blockquote class="fact"><b>${esc(name(fact.document))}</b><p>${esc(fact.quote)}</p></blockquote>`
  ).join("");
}

function guesses(items) {
  if (!items.length) return "";
  return `<div class="proposals">${items.map((item,i) => {
    const verification = item.label ? `<small>Model verdict · ${esc(item.label)}</small>` : "";
    const actual = item.queries ? `<details><summary class="muted">Search terms</summary>
      <div class="query">Support · ${esc(item.queries[0] || "No terms")}</div>
      <div class="query">Check · ${esc(item.queries[1] || "No terms")}</div></details>` : "<small>Proposed only</small>";
    return `<div class="proposal"><b>${i+1}. ${esc(item.answer || item.subject)}</b>
        <small>Subject · ${esc(item.subject)}</small><small>Test · ${esc(item.check)}</small>${verification}${actual}</div>`;
  }).join("")}</div>`;
}

function answerSummary(item, method) {
  const response = item.runs[method];
  const isGood = Boolean(response[outcome()]);
  let result = removed() ? (isGood ? "Abstained" : "Answered") :
    (isGood ? "Exact" : response.abstain ? "Abstained" : "Different answer");
  const joint = removed() ? "" : response.grounded_em ? "Exact citation set" :
    response.citations.length ? (item.gold.length === response.citations.length && item.gold.every(k => response.citations.includes(k)) ?
      "Exact citation set" : "Citation mismatch") : "No citations";
  const n = item.gold.filter(k => response.retrieved.includes(k)).length;
  const f1 = removed() ? "" : `F1 ${pct(response.f1)} · Found ${n}/${item.gold.length} · `;
  return `<div class="answer">
    <div class="line"><b>${labels[method]}</b>${tag(result, isGood ? "positive" : response.abstain ? "" : "negative")}</div>
    <p>${esc(response.answer || "Insufficient evidence")}</p>
    <small>${f1}${joint ? joint + " · " : ""}${seconds(response.seconds)} · ${fmt(response.tokens)} tokens</small>
  </div>`;
}

function step(label, meta, text) {
  return `<section class="step"><div class="round-head"><b>${esc(label)}</b><span>${esc(meta)}</span></div>${text}</section>`;
}

function trace(item, method) {
  const run = item.runs[method];
  let html = "";
  if (run.initial.length) {
    html += step("Question search", "Before drafting", sources(run.initial, item, "Initial passages"));
  }
  if (run.drafts.length) {
    html += step(run.initial.length ? "Three guesses with evidence" : "Three guesses before search",
      run.drafts[0].label ? "Verdicts assigned later" : "Search only", guesses(run.drafts));
  }
  if (run.rounds) {
    let prior = [];
    for (const [i,round] of run.rounds.entries()) {
      const title = `Round ${i+1} · ${round.stage === "refine" ? "Refine the search" : round.transition === "answered" ? "Answer" : "Review evidence"}`;
      const added = round.retrieved.filter(id => !prior.includes(id)).length;
      const gold = round.retrieved.filter(id => item.gold.includes(id)).length;
      const cover = item.gold.length ? ` · ${gold}/${item.gold.length} reference passages` : "";
      let text = `<p class="muted">${i ? added + " new" : round.retrieved.length + " retrieved"}${cover}</p>`;
      if (round.stage === "refine" && round.retained.length) {
        text += `<p>Selected to keep · ${round.retained.map(k => esc(name(k))).join(", ")}</p>`;
      }
      text += evidence(round.facts);
      text += sources(round.retrieved,item,"Passages in this round",{
        cited: round.transition === "answered" ? run.citations : [],facts: round.facts,prior
      });
      if (round.lookups.length) text += guesses(round.lookups);
      if (round.bridges.length) text += `<p class="muted">Earlier connection · ${esc(name(round.bridges[0]))}</p>`;
      text += `<p class="muted">${esc(transitions[round.transition])}</p>`;
      html += step(title, seconds(round.elapsed) + " elapsed", text);
      prior = [...new Set([...prior,...round.retrieved])];
    }
    if (!run.rounds.length) html += step("End of search", "", esc(transitions[run.stop]));
  } else {
    const decision = run.answer ? `Cited · ${run.citations.map(k => esc(name(k))).join(", ")}` : "No answer returned.";
    html += step("Read the retrieved passages", seconds(run.seconds), `<p>${decision}</p>` +
      sources(run.retrieved, item, "Final passages", {cited:run.citations}));
  }
  return `<div class="steps">${html}</div>`;
}


function route(item) {
  return "#" + [key,item.id,control,metric].map(encodeURIComponent).join("/");
}

function drawCase(update = true) {
  const n = visible.length;
  $("position").textContent = `${n ? fmt(position+1) : 0} of ${fmt(n)}`;
  $("previous").disabled = $("next").disabled = n < 2;
  if (!n) {
    $("case").innerHTML = '<p>No matching questions. Clear the search or choose a different filter.</p>';
    return;
  }
  const item = visible[position];
  const url = route(item);
  if (update) history.replaceState(null, "", url);
  let reference;
  if (removed()) {
    const [title,text] = data.sources.squad[item.removed.id];
    reference = `<div class="references">Original answer · <b>${esc(item.removed.answers.join(" / "))}</b>
      <details class="sources"><summary>Removed passage · ${esc(title)}</summary><p>${esc(text)}</p></details></div>`;
  } else {
    reference = `<div class="references">Reference · <b>${esc(item.answers.join(" / "))}</b>
      ${sources(item.gold,item,"Reference passages")}</div>`;
  }
  $("case").innerHTML = `
    <div class="line case-meta"><div class="eyebrow">${esc(item.group)} <span class="slash">/</span> ${esc(item.id)}</div>
    <a id="permalink" href="${esc(url)}">Link to question</a></div>
    <h3>${esc(item.question)}</h3>${reference}
    <div class="answers">${answerSummary(item, "igar")}${answerSummary(item, control)}</div>
    <section class="trail"><h4>Iterative GAR’s evidence</h4>
      <p class="muted">The reader sees the current passages without the guesses. Highlighted excerpts are copied from the selected sentences.</p>
      ${trace(item,"igar")}</section>
    <details class="compare-trace"><summary>Inspect ${labels[control]}</summary>${trace(item,control)}</details>`;
}

function navigate() {
  if (location.hash === "#explore") return;
  let parts = [];
  try {
    parts = location.hash.slice(1).split("/").map(decodeURIComponent);
  } catch { /* Fall back to the start for a malformed bookmark. */ }
  const [trial,id,against,measure] = parts;
  metric = measure;
  switchExperiment(trial,against,id);
  if (id && visible[position]?.id === id) $("explore").scrollIntoView();
}

function stepCase(direction) {
  if (visible.length < 2) return;
  position = (position + direction + visible.length) % visible.length;
  drawCase();
}

function bind() {
  function action(id, field, handler) {
    $(id).addEventListener("click", e => {
      const button = e.target.closest("button");
      if (button && !button.disabled && field in button.dataset) handler(button.dataset[field]);
    });
  }
  function trial(value) {
    switchExperiment(value, control);
    history.replaceState(null, "", "#" + key);
  }
  action("tabs","trial",trial);
  $("dataset").addEventListener("change", e => trial(e.target.value));
  action("methods","control",changeControl);
  for (const id of ["control","compare"]) $(id).addEventListener("change", e => changeControl(e.target.value));
  $("measure").addEventListener("change", e => {
    metric = e.target.value;
    drawSummary();
    drawGroups();
    filterCases(visible[position]?.id);
  });
  action("caps","cap",n => drawBudget(Number(n)));
  action("filters","filter",value => { filter = value; filterCases(); });
  $("search").addEventListener("input",() => filterCases());
  $("group").addEventListener("change",() => filterCases());
  $("previous").addEventListener("click",() => stepCase(-1));
  $("next").addEventListener("click",() => stepCase(1));
  $("skip").addEventListener("click",e => {
    e.preventDefault();
    $("explore").scrollIntoView();
    $("compare").focus({preventScroll:true});
  });
  $("case").addEventListener("click",e => {
    if (e.target.id === "permalink") {
      e.preventDefault();
      history.replaceState(null, "", e.target.getAttribute("href"));
      e.target.textContent = "Link in address bar";
    }
  });
  window.addEventListener("hashchange",navigate);
}

async function start() {
  if (!("DecompressionStream" in window)) throw new Error("Open this report in a current browser with gzip support.");
  const bytes = Uint8Array.from(atob($("data").textContent.trim()),char => char.charCodeAt(0));
  $("data").remove();
  const source = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
  data = await new Response(source).json();
  bind();
  $("app").hidden = $("skip").hidden = false;
  $("loading").hidden = true;
  navigate();
}
start().catch(error => {
  $("app").hidden = $("skip").hidden = true;
  $("loading").hidden = false;
  $("loading").textContent = "Unable to open the saved experiment. " + error.message;
  console.error(error);
});
