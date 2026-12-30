"use strict";
const $ = id => document.getElementById(id);
const safe = value => String(value).replace(/[&<>"']/g, c =>
  ({"&":"&amp;", "<":"&lt;", ">":"&gt;", '"':"&quot;", "'":"&#39;"}[c]));
const pct = x => (x * 100).toFixed(1) + "%";
const signed = x => (x < 0 ? "−" : x > 0 ? "+" : "") + Math.abs(x * 100).toFixed(1);
const count = n => n.toLocaleString("en-US");
const metricColor = value => value > 0 ? "good" : value < 0 ? "bad" : "";
const labels = {rag:"RAG", gar:"GAR", wide:"Wide RAG", iterative:"Iterative RAG", blind:"Blind reader"};
const titles = {hotpot:"HotpotQA", squad:"SQuAD", repeat:"Fresh sample", links:"Title links", hybrid5:"Hybrid · 5", hybrid10:"Hybrid · 10", small:"4B · HotpotQA", small_squad:"4B · SQuAD", withheld:"Missing sources", intervention:"Date edits"};
const scopes = {hotpot:"Multi-document questions", squad:"Single-passage questions",
  repeat:"Replication on fresh questions", links:"Following titles across articles", hybrid5:"Hybrid search with five passages", hybrid10:"Hybrid search with ten passages",
  withheld:"When the original sources are missing", small:"HotpotQA with the smaller model", small_squad:"SQuAD with the smaller model"};
const filters = [
  ["all", "All"], ["win","GAR only"], ["loss","Control only"],
  ["both","Both right"], ["neither","Neither right"], ["revised","All guesses replaced"], ["conflict","Verdict conflicts"]
];
let payload, current, comparison, selected, position, visible;
function doc(key) {
  return payload.documents[payload.reports[current].meta.dataset][key];
}
function sourceName(key) {
  return safe(doc(key)[0]);
}
function badge(text, tone="") {
  return '<span class="tag ' + tone + '">' + safe(text) + '</span>';
}
function calculate(row, control) {
  const other = row.runs[control], gar = row.runs.gar;
  return gar.exact ? (other.exact ? "both" : "win") : (other.exact ? "loss" : "neither");
}
function changeExperiment(name) {
  current = name;
  comparison = "rag";
  selected = "all";
  position = 0;
  $("search").value = "";
  const special = name === "intervention";
  $("regular").hidden = special;
  $("stress").hidden = !special;
  for (const el of $("experiments").children) el.setAttribute("aria-pressed", el.dataset.key === name);
  $("experiment-select").value = name;
  const model = special ? "Qwen4-35B-A3B-Q4_K_M" : payload.reports[name].meta.model;
  $("machine").textContent = (payload.preview ? "PARTIAL RUN · " : "") + model + " · LOCAL";
  if (special) return renderIntervention();
  const {meta, examples} = payload.reports[current];
  const tech = meta.links ? "BM25 + title links" : meta.hybrid ? "BM25 + Qwen3 embeddings" : "BM25";
  $("dataset").textContent = scopes[current];
  $("scope").textContent = count(examples.length) + " questions · " + count(meta.docs) + " passages · " + tech;
  $("control").innerHTML = meta.methods.filter(m => m !== "gar")
    .map(m => '<option value="' + m + '">' + labels[m] + "</option>").join("");
  $("control").parentElement.hidden = meta.methods.length < 3;
  changeControl();
}
function changeControl() {
  comparison = $("control").value;
  selected = "all";
  position = 0;
  $("search").value = "";
  const missing = current === "withheld";
  renderOrder(payload.reports[current].order);
  renderSpacing(payload.reports[current].spacing);
  for (const id of ["changes","cross","policy"]) $(id).hidden = missing;
  if (missing) return missingSourceReport();
  const {meta, summary, examples} = payload.reports[current];
  const {scores} = summary;
  const gar = scores.gar, other = scores[comparison];
  const pair = summary.gar_minus[comparison].em;
  const diff = pair.difference, [lo, hi] = pair.ci95;
  const tone = lo > 0 || hi < 0 ? metricColor(diff) : "";
  const interval = (lo <= 0 && hi >= 0) ? "The interval includes zero." : "";
  $("headline").innerHTML = `
    <div><span class="kicker">EXACT ANSWER RATE</span><strong class="big ${tone}">${signed(diff)} pts</strong>
      <span>${pct(gar.em)} GAR vs ${pct(other.em)} ${labels[comparison]}</span></div>
    <div class="measure">
      <p>GAR alone got <b>${count(pair.wins)}</b> right. ${labels[comparison]} alone got <b>${count(pair.losses)}</b> right.
      They tied on <b>${count(pair.ties)}</b> questions.</p>
      <p class="sub">95% paired interval from ${signed(lo)} to ${signed(hi)} points. ${interval}</p>
    </div>`;
  const order = ["gar", comparison, ...meta.methods.filter(m => m !== "gar" && m !== comparison)];
  $("board").innerHTML = `<thead><tr><th scope="col">Method</th><th scope="col" class="bars">Exact answer</th>
    <th scope="col" class="optional">Token F1</th><th scope="col">All evidence</th>
    <th scope="col">Answer + cites</th><th scope="col">Mean time</th>
    <th scope="col" class="optional">Tokens</th></tr></thead><tbody>` + order.map(name => {
      const row = scores[name];
      return `<tr class="${name==="gar" ? "selected" : name===comparison ? "control" : ""}">
        <th scope="row">${labels[name]}</th>
        <td><div class="numberbar"><div aria-hidden="true" class="bar"><i style="width:${pct(row.em)}"></i></div>${pct(row.em)}</div></td>
        <td class="optional">${pct(row.f1)}</td><td>${pct(row.all_retrieved)}</td><td>${pct(row.grounded_em)}</td>
        <td>${row.seconds.toFixed(2)} s</td><td class="optional">${count(Math.round(row.input_tokens+row.output_tokens))}</td></tr>`;
    }).join("") + "</tbody>";
  $("cost").textContent = "GAR took " + (gar.seconds / other.seconds).toFixed(2) +
    "× the mean time of " + labels[comparison] + ". Abstention rates were " + pct(gar.abstain) +
    " for GAR and " + pct(other.abstain) + " for " + labels[comparison] + ".";
  renderBreakdown(examples);
  overview();
  const retry = summary.retry;
  $("policy").hidden = !retry || comparison !== "rag";
  if (retry) {
    $("policyText").innerHTML = `<p>Keep every answer RAG gives. If it abstains, start GAR from the question alone. In this replay, ${count(retry.retries)} retries produced <b>${count(retry.recovered)} new exact answers</b>, ${count(retry.new_misses)} non-matching answers and ${count(retry.still_blank)} remaining abstentions.</p>
      <p>Overall exact match reached <b>${pct(retry.em)}</b>. Adding the recorded times of the attempts gives a mean of <b>${retry.seconds.toFixed(2)} s</b> and a 95th percentile of ${retry.p95.toFixed(2)} s. All questions have reference answers, so filling a blank cannot lower this score. Incorrect answers can still be costlier than abstentions.</p>`;
  }
  const replay = summary.retrieval_ablation;
  const controls = meta.methods.includes("wide") ?
    "<p>Wide RAG reads twice as many passages. Iterative RAG reads the original five before drafting, then uses GAR’s search and verification steps. The blind reader uses the very same GAR retrieval results but receives only the question and passages. It is charged the shared draft and retrieval time.</p>" : "";
  const engine = meta.links ? "Both methods follow article titles mentioned in the top three search results. This uses no additional model calls." : meta.hybrid ? "Hybrid search combines lexical matches with Qwen3-Embedding-0.6B cosine matches. The two budgets use the same fresh 750 questions." :
    "All validation passages are pooled into one index. This is a custom retrieval experiment, so the scores are not official leaderboard results.";
  $("method").innerHTML = `<p>Exact answer uses lowercasing and removes articles, punctuation and extra whitespace. Token F1 gives partial credit for overlapping words. An abstention counts as a miss on these answerable questions.</p>
    <p>All evidence means that every labeled source made the final context. Answer + cites requires both an exact answer and an exact match to the labeled document set. It does not establish sentence-level support.</p>
    <p>RAG and GAR each have room for ${meta.k} passages. GAR preserves the first ${Math.floor(meta.k/2)} question matches. ${engine}</p>
    ${controls}
    <p>Time covers retrieval and local inference, excluding setup and indexing. Tokens count the chat model’s input and output. The confidence interval resamples whole question pairs ${count(summary.bootstrap_draws)} times.</p>
    <p>The first GAR guess matched the reference in ${pct(gar.first_em)} of questions. The final reader fixed ${Math.round(gar.fixed*gar.n)} initial misses and lost ${Math.round(gar.spoiled*gar.n)} initial matches. On ${Math.round(gar.outside*gar.n)} questions, it found the right answer outside all three guesses.</p>
    <p>On ${Math.round((gar.verdict_conflict || 0)*gar.n)} questions GAR returned the same normalized answer as a guess it had marked contradicted. The conflict flag preserves both outputs for inspection.</p>
    ${replay ? `<p>Retrieval replay measured complete evidence at ${pct(replay.question)} for the question alone, ${pct(replay.titles)} for title reranking without guesses, ${pct(replay.one)} for one guess, ${pct(replay.support_only)} for three support searches, and ${pct(replay.all)} with independent checks added. Replay does not generate answers.</p>` : ""}`;
  $("pairintro").textContent = "Pick an exact-match outcome to inspect. You can also isolate successful replacements and cases where GAR returned an answer it had rejected.";
  const featured = examples.findIndex(row => row.runs.gar.joint && row.runs.gar.outside && !row.runs[comparison].exact);
  renderChoices();
  filterExamples(Math.max(0,featured));
}
function renderOrder(order) {
  $("order").hidden = !order;
  if (!order) return;
  const differences = order.answer_first_minus_original.em;
  const summarized = (label,data) => {
    const v = data.verdicts.supported;
    return `<tr><th scope="row">${label}</th><td>${pct(data.em)}</td><td>${pct(data.grounded_em)}</td>
      <td>${count(Math.round(data.verdict_conflict*order.n))}</td>
      <td>${count(v.matches_reference)} / ${count(v.n)}</td></tr>`;
  };
  $("orderTable").innerHTML = `<p class="sub">The second reader used the same three guesses, passages and prompt. Only the required output order changed. The original GAR writes verdicts first.</p>
    <div class="tablewrap"><table><thead><tr><th>GAR order</th><th>Exact answer</th><th>Answer + cites</th>
    <th>Conflicts</th><th>Exact among supported</th></tr></thead>
    <tbody>${summarized("Verdicts first",order.verdicts_first)}${summarized("Answer first",order.answer_first)}</tbody></table></div>
    <p class="sub">Writing the answer first changed exact match by ${signed(differences.difference)} points (95% interval ${signed(differences.ci95[0])} to ${signed(differences.ci95[1])}). Conflicts count questions where a rejected guess matches the final answer. The last column counts individual guesses the model called supported that match a reference. Paraphrases can miss.</p>`;
}
function renderSpacing(stats) {
  $("spacing").hidden = !stats;
  if (!stats) return;
  const rows = ["rag","gar","blind"].map(name => {
    const m = stats.methods[name], d = m.cleaned_minus_original;
    return `<tr><th scope="row">${labels[name]}</th><td>${m.changed_answer}</td>
      <td>${m.original_exact}</td><td>${m.cleaned_exact}</td><td>${d.wins}</td><td>${d.losses}</td>
      <td>${pct(m.full_sample_exact/stats.full_sample)}</td></tr>`;
  }).join("");
  $("spacingTable").innerHTML = `<p class="sub">We repeated ${stats.edited} questions after removing extra spaces. The question-only search ranks never changed. The model changed at least one draft field on ${stats.changed_drafts} questions, and GAR selected a different set of passages on ${stats.methods.gar.changed_sets}.</p>
    <div class="tablewrap"><table><thead><tr><th>Method</th><th>Answers changed</th><th>Exact before</th>
    <th>Exact after</th><th>Gained</th><th>Lost</th><th>Full sample after</th></tr></thead>
    <tbody>${rows}</tbody></table></div>
    <p class="sub">Answer changes ignore case, punctuation, articles and extra whitespace. The last column includes the original answers for the ${count(stats.full_sample-stats.edited)} unedited questions. Use the spacing filter below to inspect the replays.</p>`;
}
function missingSourceReport() {
  const {summary, meta, examples, comparison:matched} = payload.reports.withheld;
  const {scores} = summary, pair = summary.gar_minus[comparison].abstain;
  const other = labels[comparison];
  const order = ["gar", comparison, ...meta.methods.filter(m=>m!=="gar" && m!==comparison)];
  $("headline").innerHTML = `
    <div><span class="kicker">ABSTENTION RATE</span><strong class="big">${signed(pair.difference)} pts</strong>
      <span>${pct(scores.gar.abstain)} GAR vs ${pct(scores[comparison].abstain)} ${other}</span></div>
    <div class="measure">
      <p>Only GAR abstained in <b>${pair.wins}</b> cases. Only ${other} abstained in <b>${pair.losses}</b>.
      The readers made the same choice about whether to answer ${pair.ties} times.</p>
      <p class="sub">95% paired interval from ${signed(pair.ci95[0])} to ${signed(pair.ci95[1])} points.</p>
    </div>`;
  $("board").innerHTML = `<thead><tr><th scope="col">Method</th><th scope="col" class="bars">Abstained</th>
    <th scope="col" class="optional">Answered before removal</th><th scope="col">Answered after</th>
    <th scope="col" class="optional">Original answer after</th><th scope="col">Mean time</th></tr></thead><tbody>` +
    order.map(key => {
      const row = scores[key], values = matched?.methods[key];
      return `<tr class="${key==="gar"?"selected":key===comparison?"control":""}">
        <th scope="row">${labels[key]}</th><td><div class="numberbar"><div aria-hidden="true" class="bar">
        <i style="width:${pct(row.abstain)}"></i></div>${pct(row.abstain)}</div></td>
        <td class="optional">${values?.answered_before ?? "—"}</td><td>${Math.round(row.n*(1-row.abstain))}</td>
        <td class="optional">${values?.original_exact_after ?? "—"}</td><td>${row.seconds.toFixed(2)} s</td></tr>`;
    }).join("") + "</tbody>";
  $("cost").textContent = "The original answer spans were removed from the searchable passages. A different wording may still support an answer.";
  $("method").innerHTML = `<p>The SQuAD questions here have accepted answer strings that occur in only one paragraph each. We removed those 218 paragraphs from a single shared collection, then ran all five methods again. The counts compare the same questions before and after removal. Original answer after counts exact matches to the previous reference even though the text is missing.</p>
    <p>Abstaining here can be prudent. An answer could come from a paraphrase, prior knowledge or a mistake. An answer rate cannot distinguish these cases.</p>
    ${matched ? `<p>The retry policy would add ${matched.methods.retry.answered_after - matched.methods.rag.answered_after} responses after RAG abstained.</p>` : ""}`;
  $("pairintro").textContent = "Filter by who declined to answer. Expand the removed passage to compare it with the sources each reader actually saw.";
  renderChoices();
  filterExamples(Math.max(0,examples.findIndex(r=>r.runs.gar.exact!==r.runs[comparison].exact)));
}
function overview() {
  const labels = {hotpot:"HotpotQA · primary", squad:"SQuAD · primary",
    repeat:"HotpotQA · fresh", links:"HotpotQA · title links", hybrid5:"HotpotQA · hybrid 5", hybrid10:"HotpotQA · hybrid 10",
    small:"HotpotQA · 4B", small_squad:"SQuAD · 4B"};
  const rows = Object.entries(payload.reports).filter(([id])=>id!=="withheld").map(([id, {summary}]) => {
    const {rag, gar} = summary.scores;
    const {difference, ci95:[lo,hi]} = summary.gar_minus.rag.em;
    const tone = lo > 0 || hi < 0 ? metricColor(difference) : "";
    return `<tr class="${current===id?"selected":""}"><th scope="row"><a href="#${id}">${labels[id]}</a></th>
        <td>${count(rag.n)}</td><td>${pct(rag.em)}</td><td>${pct(gar.em)}</td>
        <td class="${tone}">${signed(difference)}</td>
        <td>${signed(lo)} to ${signed(hi)}</td></tr>`;
  }).join("");
  const readers = Object.entries(payload.readers || {}).map(([name,result]) => {
    const {question,qwen4,small} = result.scores;
    return `<tr><th scope="row">${name==="qwen4"?"Qwen4":"Qwen3.5-4B"}</th>
      <td>${pct(question.em)}</td><td>${pct(qwen4.em)}</td><td>${pct(small.em)}</td></tr>`;
  }).join("");
  $("crossTable").innerHTML = `<div class="tablewrap"><table><thead>
    <tr><th>Experiment</th><th>Questions</th><th>RAG</th><th>GAR</th><th>Δ pts</th><th>95% interval</th></tr>
    </thead><tbody>${rows}</tbody></table></div>
    <p class="sub">Exact answer rates against one-pass RAG in each setting. The HotpotQA follow-ups reuse the same fresh questions. Both SQuAD runs share their questions. Qwen4 is the default and 4B denotes Qwen3.5-4B.</p>
    ${readers?`<h3 class="cross-title">What if only the search changes?</h3>
      <p class="sub">Exact answers on the same 750 fresh questions. Each ordinary reader sees five passages and no guesses. Only the way we found the passages changes across columns.</p>
      <div class="tablewrap"><table><thead><tr><th>Reader</th><th>Question only</th>
      <th>Qwen4 GAR search</th><th>4B GAR search</th></tr></thead><tbody>${readers}</tbody></table></div>`:""}`;
}
function renderBreakdown(rows) {
  const modes = [["complete", "Both"], ["recovered", "GAR only"],
                 ["dropped", labels[comparison] + " only"], ["partial", "Neither"]];
  const groups = Object.fromEntries(modes.map(([key]) => [key, []]));
  for (const {runs} of rows) {
    const key = runs.gar.found ? (runs[comparison].found ? "complete" : "recovered") :
      (runs[comparison].found ? "dropped" : "partial");
    groups[key].push(runs);
  }
  const body = modes.map(([key,title]) => {
    const pairs = groups[key];
    const matches = name => pairs.filter(pair => pair[name].exact).length;
    const g = matches("gar"), r = matches(comparison);
    const change = g - r;
    return `<tr><th scope="row">${title}</th><td>${count(pairs.length)}</td>
      <td>${count(g)}</td><td>${count(r)}</td>
      <td class="${metricColor(change)}">${change>0?"+":""}${count(change)}</td></tr>`;
  }).join("");
  const types = payload.reports[current].summary.groups;
  const kinds = Object.entries(types).map(([kind, group]) => {
    const gar = group.gar, other = group[comparison];
    return `<tr><th scope="row">${safe(kind)}</th><td>${count(gar.n)}</td>
      <td>${pct(gar.em)}</td><td>${pct(other.em)}</td><td>${signed(gar.em - other.em)}</td></tr>`;
  }).join("");
  $("breakdown").innerHTML = `<div class="tablewrap"><table><thead>
    <tr><th>All sources found by</th><th>Questions</th><th>GAR right</th>
    <th>${labels[comparison]} right</th><th>Net answers</th></tr></thead><tbody>${body}</tbody></table></div>
    <p class="sub">The rows group questions by which method retrieved every labeled source. Counts compare exact answers within each group. Other passages can also contain a valid answer.</p>
    ${types.bridge ? `<h3 class="cross-title">Which questions benefited?</h3>
    <div class="tablewrap"><table><thead><tr><th>Question type</th><th>Questions</th><th>GAR exact</th>
    <th>${labels[comparison]} exact</th><th>Δ pts</th></tr></thead><tbody>${kinds}</tbody></table></div>
    <p class="sub">Bridge questions use a first source to identify a second entity. Comparison questions ask about two entities directly. Scores are descriptive within each group.</p>` : ""}`;
}
function qualifies(row, which) {
  if (which === "all") return true;
  if (which === "spacing") return !!row.spacing;
  if (which === "conflict") return !!row.runs.gar.conflict;
  if (which === "revised") return !!row.runs.gar.outside;
  return calculate(row,comparison) === which;
}
function renderChoices() {
  const rows = payload.reports[current].examples;
  const active = current === "withheld" ?
    [["all","All"],["win","Only GAR abstained"],["loss","Only "+labels[comparison]+" abstained"],
     ["both","Both abstained"],["neither","Both answered"],["conflict","Verdict conflicts"]] : [...filters];
  if (payload.reports[current].spacing) active.push(["spacing","Spacing check"]);
  $("choices").innerHTML = active.map(([key,label]) => {
    const n = rows.filter(row => qualifies(row,key)).length;
    const name = key==="loss" && current!=="withheld" ? labels[comparison] + " only" : label;
    return `<button type="button" data-choice="${key}" aria-pressed="${key===selected}" ${n ? "" : "disabled"}>${name} · ${count(n)}</button>`;
  }).join("");
}
function filterExamples(start=0) {
  const phrase = $("search").value.toLowerCase().trim();
  visible = payload.reports[current].examples.filter(row => qualifies(row,selected) &&
    [row.id, row.question, row.spacing?.question || "",...(row.original_answers || row.answers)].join(" ").toLowerCase().includes(phrase));
  position = start < visible.length ? start : 0;
  renderExample();
}
function passageList(trace, row) {
  return trace.retrieved.map((key,i) => {
    const gold = row.gold.includes(key), cited = trace.citations.includes(key);
    const label = gold ? badge("labeled","good") : "";
    return `<details><summary>${i+1}. ${sourceName(key)} ${cited?badge("cited"):""}${label}</summary>
      <p>${safe(doc(key)[1])}</p></details>`;
  }).join("");
}
function reader(name,row) {
  const trace = row.runs[name];
  const tag = current === "withheld" ? badge(trace.answer?"answered":"abstained") :
    trace.exact ? badge("exact match","good") : trace.answer ? badge("miss","bad") : badge("abstained");
  const coverage = current === "withheld" ? "original source removed" :
    trace.found ? "all sources found" : "missing evidence";
  return `<div>
    <div class="eyeline"><h4>${labels[name]}</h4>${tag}</div>
    <div class="answer">${safe(trace.answer || "Insufficient evidence")}</div>
    <p class="sub">${trace.seconds.toFixed(2)} s · ${count(trace.tokens)} tokens · ${coverage}</p>
    <div class="sources">${passageList(trace,row)}</div>
    ${trace.initial ? `<details><summary>Initial passages</summary>${trace.initial.map(sourceName).join(" · ")}</details>` : ""}
    </div>`;
}
function rankHistory(row) {
  const {ranks,guesses} = row.runs.gar;
  if (!ranks || !row.gold.length) return "";
  const names = ["Original question"];
  for (let i=1;i<=3;i++) names.push("Guess " + i + " · support", "Guess " + i + " · check");
  names.push("GAR final context");
  const queries = [row.question,...(guesses || []).flatMap(g => [g.support_query,g.independent_query])];
  return `<details class="history"><summary>How GAR ranked each labeled source</summary>
    <p class="sub">The first seven rows show ranks within each search. An em dash means the source was absent from that list. GAR combines these ranks with title matches to choose the final passages.</p>
    <div class="tablewrap"><table><thead><tr><th scope="col">Search</th>
    ${row.gold.map(id => '<th scope="col">' + sourceName(id) + '</th>').join("")}</tr></thead>
    <tbody>${ranks.map((list,i) => `<tr class="${i===7?"selected":""}"><th scope="row">${names[i]}
      ${i===7?"":`<div class="search-terms">${safe(queries[i] || "No terms")}</div>`}</th>
      ${list.map(rank => `<td>${rank || "—"}</td>`).join("")}</tr>`).join("")}
    </tbody></table></div></details>`;
}
function guesses(trace, title) {
  if (!trace.guesses) return "";
  return `<details class="drafts" open><summary>${title}</summary>
    ${trace.conflict ? '<p class="bad">Check the sources. At least one guess marked contradicted matches the final answer.</p>' : ""}
    <p class="sub">The model assigned these verdicts. Its guesses and verdicts can both be wrong.</p>
    <div class="cols">${trace.guesses.map((d,i) => {
      const tone = d.label==="supported" ? "good" : d.label==="contradicted" ? "bad" : "";
      return `<div class="draft"><strong>${i+1}. ${safe(d.answer)}</strong> ${badge(d.label,tone)}
        <p>Subject · ${safe(d.subject)}</p>
        ${d.sources.length ? `<p>Evidence · ${d.sources.map(sourceName).join(", ")}</p>` : ""}
        <details><summary>Searches</summary><p>Support · ${safe(d.support_query || "No search terms")}</p>
          <p>Independent check · ${safe(d.independent_query || "No search terms")}</p></details>
      </div>`;
    }).join("")}</div></details>`;
}
function pager(name, size) {
  $(name).textContent = count(size ? position+1 : 0) + " of " + count(size);
  $(name).parentElement.querySelectorAll("button").forEach(b => b.disabled = size<2);
}
function orderExample(row) {
  const alt = row.alternate;
  if (!alt) return "";
  const result = alt.exact ? badge("exact match","good") : alt.answer ? badge("miss","bad") : badge("abstained");
  return `<details class="drafts"><summary>Same passages with the answer written first</summary>
    <p class="sub">Only the order of the verifier’s response fields changed.</p>
    <h4>${safe(alt.answer || "Insufficient evidence")} ${result}</h4>
    ${alt.citations.length ? `<p>Sources · ${alt.citations.map(sourceName).join(" · ")}</p>` : ""}
    ${alt.conflict ? '<p class="bad">A rejected draft matched this answer.</p>' : ""}
    <div class="cols">${alt.verdicts.map((v,i)=> {
      const guess = row.runs.gar.guesses[i];
      return `<div class="draft"><strong>${safe(guess.answer)}</strong>
        <p>Original · ${safe(guess.label)}</p><p>Answer first · ${safe(v.label)}</p>
        ${v.sources.length ? `<p>Evidence · ${v.sources.map(sourceName).join(", ")}</p>` : ""}</div>`;
    }).join("")}</div></details>`;
}
function spacingExample(row) {
  if (!row.spacing) return "";
  const {question, runs} = row.spacing;
  const display = result => safe(result.answer || "Abstained") + (result.exact ? " " + badge("exact","good") : "");
  const answers = ["rag","gar","blind"].map(name =>
    `<tr><th scope="row">${labels[name]}</th><td>${display(row.runs[name])}</td>
      <td>${display(runs[name])}</td></tr>`).join("");
  const original = row.question.split(/(\s+)/u).map((part,i,parts) => {
    if (i % 2 === 0) return safe(part);
    const keep = parts[i-1] && parts[i+1] && !/^[?!.,]/.test(parts[i+1]) ? 1 : 0;
    if (part === " " && keep) return " ";
    const dots = "·".repeat(part.length - keep);
    return (keep ? " " : "") + (dots ? "<mark>" + dots + "</mark>" : "");
  }).join("");
  return `<details class="spacing-case" ${selected==="spacing"?"open":""}><summary>Same question with spacing cleaned up</summary>
    <p class="sub">Highlighted dots mark removed spaces. The question-only search produced the same ranks.</p>
    <p class="input-line">Original · “${original}”</p>
    <p class="input-line">Cleaned · “${safe(question)}”</p>
    <div class="tablewrap"><table><thead><tr><th>Method</th><th>Original</th><th>Cleaned</th></tr></thead>
      <tbody>${answers}</tbody></table></div>
    <p class="sub">GAR's new searches looked up ${runs.gar.guesses.map(g=>safe(g.subject)).join(" · ")}.</p>
    <details class="sources"><summary>GAR passages after cleanup</summary>${passageList(runs.gar,row)}</details></details>`;
}
function renderExample() {
  pager("position",visible.length);
  const row = visible[position];
  if (!row) {
    $("example").textContent = "No matching questions. Try a different outcome or a shorter search.";
    return;
  }
  const removed = row.original_doc && payload.documents.squad[row.original_doc];
  const reference = removed ?
    `<p class="ref">Original answer · <strong>${row.original_answers.map(safe).join(" / ")}</strong></p>
      <details><summary>Removed passage · ${safe(removed[0])}</summary><p>${safe(removed[1])}</p></details>` :
    `<p class="ref">Reference answer · <strong>${row.answers.map(safe).join(" / ")}</strong></p>
      <p class="ref">Labeled sources · ${row.gold.map(sourceName).join(" · ")}</p>`;
  $("example").innerHTML = `<div class="eyeline">${badge(row.group)}<a class="label" href="#${current}/${encodeURIComponent(row.id)}" aria-label="Link to this question">${safe(row.id)}</a></div>
    <h3>${safe(row.question)}</h3>${reference}
    <div class="split">${reader(comparison,row)}${reader("gar",row)}</div>
    ${rankHistory(row)}
    ${spacingExample(row)}
    ${guesses(row.runs.gar,"GAR hypotheses and verdicts")}
    ${orderExample(row)}
    ${comparison==="iterative" ? guesses(row.runs.iterative,"Iterative RAG hypotheses and verdicts") : ""}`;
}
function renderIntervention() {
  const {summary,examples} = payload.intervention;
  const all = summary.all, prior = summary.first_draft_matched_original;
  function scores(reader) {
    const m = all[reader];
    return `<tr class="${reader==="gar"?"selected":"control"}"><th scope="row">${labels[reader]}</th>
      <td>${m.original_em}</td><td>${m.changed_em}</td><td>${m.stale_on_change}</td>
      <td>${m.abstain_on_withheld}</td></tr>`;
  }
  $("stressSummary").innerHTML = `<div class="tablewrap"><table><thead><tr><th>Reader</th>
    <th>Original exact</th><th>Edited exact</th><th>Old year after edit</th><th>Abstained if hidden</th>
    </tr></thead><tbody>${scores("rag")}${scores("gar")}</tbody></table></div>
    <p class="sub">Counts out of ${all.n} separate paragraphs. In ${prior.n} cases, the first guess matched the original year.
    ${prior.n ? `GAR used the edited year in ${prior.gar.changed_em} of those cases. The plain reader did so in ${prior.rag.changed_em}.` : ""}</p>`;
  pager("probePosition", examples.length);
  const row = examples[position];
  const doc = payload.documents.squad[row.doc];
  const result = key => `<tr><th scope="row">${labels[key]}</th>` +
    ["original","changed","withheld"].map(k =>
      `<td>${safe(row.readers[key][k].answer || "Abstained")}</td>`).join("") + "</tr>";
  $("probe").innerHTML = `<h3>${safe(row.question)}</h3>
    <p class="ref">First guess · <strong>${safe(row.drafts[0].answer)}</strong></p>
    <p class="ref">Original source · ${safe(doc[0])}</p>
    <div class="tablewrap"><table><thead><tr><th>Reader</th><th>Original · ${safe(row.original)}</th>
      <th>Edited · ${safe(row.changed)}</th><th>Hidden</th></tr></thead><tbody>${result("rag")}${result("gar")}</tbody></table></div>
    <details><summary>Read original passage</summary><p>${safe(doc[1])}</p></details>`;
}
function init() {
  const available = Object.keys(payload.reports);
  if (payload.intervention) available.push("intervention");
  $("experiment-select").innerHTML = available.map(name =>
    `<option value="${name}">${titles[name]}</option>`).join("");
  function selectTab(name) {
    if (window.location.hash !== "#" + name) window.history.replaceState(null, "", "#" + name);
    changeExperiment(name);
  }
  $("experiment-select").addEventListener("change", event => selectTab(event.target.value));
  $("experiments").innerHTML = available.map(name =>
    `<button type="button" data-key="${name}">${titles[name]}</button>`).join("");
  $("experiments").addEventListener("click", event => {
    const name = event.target.dataset.key;
    if (name) selectTab(name);
  });
  $("control").addEventListener("change", changeControl);
  $("search").addEventListener("input", () => filterExamples());
  $("choices").addEventListener("click",event => {
    if (!event.target.dataset.choice) return;
    selected = event.target.dataset.choice;
    for (const el of $("choices").children) el.setAttribute("aria-pressed", el.dataset.choice===selected);
    filterExamples();
  });
  for (const button of document.querySelectorAll("[data-step]")) {
    button.addEventListener("click",() => {
      const special = current === "intervention";
      const n = special ? payload.intervention.examples.length : visible.length;
      if (n) position = (position + n + Number(button.dataset.step)) % n;
      if (special) renderIntervention(); else renderExample();
    });
  }
  function openLink() {
    const [tab, id] = window.location.hash.slice(1).split("/");
    const name = available.includes(tab) ? tab : available[0];
    changeExperiment(name);
    if (tab && !id) {
      requestAnimationFrame(() => $(name === "intervention" ? "stress" : "regular").scrollIntoView({block:"start"}));
    }
    if (id && name !== "intervention") {
      const found = visible.findIndex(row => encodeURIComponent(row.id) === id);
      if (found >= 0) {
        position = found;
        renderExample();
        requestAnimationFrame(() => $("example").scrollIntoView({block:"start"}));
      }
    }
  }
  window.addEventListener("hashchange", openLink);
  openLink();
  $("loading").hidden = true;
  $("app").hidden = false;
}
async function start() {
  try {
    const raw = atob($("packed").textContent);
    const bytes = new Uint8Array(raw.length);
    for (let i=0; i<raw.length; i++) bytes[i] = raw.charCodeAt(i);
    const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
    payload = await new Response(stream).json();
    init();
  } catch (error) {
    $("loading").textContent = "Could not load the saved results. Open this file in a current version of Chrome, Safari or Firefox.";
    console.error(error);
  }
}
start();
