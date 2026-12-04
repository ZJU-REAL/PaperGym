/* PaperGym project page: animated method figure, results table, charts, BibTeX copy. */
(function () {
  "use strict";
  var RM = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  function $(s, r) { return (r || document).querySelector(s); }
  function $$(s, r) { return Array.prototype.slice.call((r || document).querySelectorAll(s)); }
  function el(tag, cls, html) { var e = document.createElement(tag); if (cls) e.className = cls; if (html != null) e.innerHTML = html; return e; }
  function pulse(node, kind) {
    if (!node || RM) return;
    var c = "pg-pulse" + (kind ? "-" + kind : "");
    node.classList.remove(c); void node.offsetWidth; node.classList.add(c);
    setTimeout(function () { node.classList.remove(c); }, 1100);
  }

  /* ------------------------------------------------------------------
     Real instance (PaperGym-20k, arXiv 2503.00034). Short labels are ours;
     the full criterion text (title attribute) is verbatim from the data.
  ------------------------------------------------------------------ */
  var RQ = [
    ["Assesses data quality dynamically, without fixed thresholds", "Describes a method for dynamically assessing data quality without relying on fixed scoring thresholds."],
    ["Preserves diversity across task variations", "Includes a mechanism to preserve diversity across task variations (e.g., via clustering, coverage maximization, or adaptive sampling).", "dup"],
    ["Synthesis step that fills distributional gaps", "Proposes a synthesis or augmentation step that generates new training examples to fill distributional gaps.", "dup"],
    ["Scales sub-linearly with dataset size", "Addresses computational feasibility by specifying a method that scales sub-linearly with dataset size (e.g., using efficient sampling or incremental updates)."],
    ["Handles inherent biases in curated data", "Explicitly mentions handling of inherent biases in curated data (e.g., via reweighting, debiasing, or adversarial methods)."],
    ["Compares against at least two baselines", "Compares the proposed method against at least two baseline approaches (e.g., random sampling, LLM-based scoring, clustering-based filtering).", "dup"],
    ["Evaluates on two or more instruction datasets", "Evaluates on at least two distinct instruction-tuning datasets to demonstrate generalizability."],
    ["Separate metrics for quality and diversity", "Reports evaluation metrics that separately measure both data quality (e.g., model performance on downstream tasks) and diversity (e.g., coverage, entropy, or task variety)."],
    ["Keeps the base LLM fixed across conditions", "Controls for confounding variables by keeping the base LLM fixed across all experimental conditions."],
    ["States seeds, splits or hyper-parameters", "Includes a reproducibility statement specifying random seeds, data splits, or hyperparameter configurations."]
  ];
  var RA = [
    ["Two stages: cluster-based selection, then LLM merging", "The solution describes a two-stage framework that first selects representative instructions via clustering and optimization, then merges semantically similar instructions using an LLM-based synthesizer."],
    ["Quality-preservation constraint on merged data", "The solution imposes a quality preservation constraint that requires the merged instruction's quality score to be at least a weighted sum of the original instructions' quality scores."],
    ["Post-merge filtering by perplexity / fluency", "The solution incorporates a post-merging filtering step that uses perplexity or other fluency metrics to discard degraded outputs."],
    ["Similarity threshold picks pairs to merge", "The solution uses a similarity threshold (e.g., cosine similarity) to identify semantically close instruction pairs for merging."],
    ["Topic-aware clustering before selection", "The solution employs topic-aware clustering to partition the training dataset into semantically coherent groups before selecting representative instructions."],
    ["Baselines: Alpaca-52k, SuperFiltering, LIMA", "The solution evaluates its method against established baselines such as Alpaca-52k, SuperFiltering, and LIMA on the same dataset."],
    ["Several task groups to test generalization", "The solution uses multiple evaluation task groups (e.g., Translation, Language Analysis, Calculation) to assess generalization across functional domains."],
    ["Ablation with vs. without merging", "The solution includes ablation studies that compare performance with and without the merging stage to isolate its contribution."],
    ["LLM-as-judge plus standard benchmarks", "The solution uses LLM-as-a-judge protocols (e.g., MT-Bench, AlpacaEval) combined with standard benchmark tasks (e.g., Hellaswag, MMLU, GSM8k, ARC, TruthfulQA) for evaluation."],
    ["Qualitative analysis of explanatory depth", "The solution includes qualitative analysis that demonstrates improvements in explanatory depth or knowledge integration compared to baselines."]
  ];
  // final rubric order (as released), pointing into RA; m = innovation, e = design
  var FINAL = [[0, "m"], [4, "m"], [1, "m"], [3, "m"], [2, "m"], [5, "e"], [7, "e"], [6, "e"], [8, "e"], [9, "e"]];

  function fillList(ol, rows, mapFn) {
    ol.innerHTML = "";
    rows.forEach(function (r, i) {
      var li = mapFn(r, i);
      li.classList.add("pg-item");
      ol.appendChild(li);
    });
  }
  function rubricLi(n, shortT, fullT, dim) {
    var li = el("li");
    li.title = fullT;
    li.appendChild(el("span", "pg-rn", String(n)));
    li.appendChild(el("span", "pg-rt", shortT));
    if (dim) li.appendChild(el("span", "pg-dim pg-dim-" + dim, dim === "m" ? "innov" : "design"));
    li.appendChild(el("span", "pg-flag", ""));
    return li;
  }
  var olQ = $("#pg-rq"), olA = $("#pg-ra"), olF = $("#pg-rf");
  function buildRubrics() {
    fillList(olQ, RQ, function (r, i) { return rubricLi(i + 1, r[0], r[1]); });
    fillList(olA, RA, function (r, i) { return rubricLi(i + 1, r[0], r[1]); });
    fillList(olF, FINAL, function (f, i) { return rubricLi(i + 1, RA[f[0]][0], RA[f[0]][1], f[1]); });
  }

  /* ---------- illustrative OPSD rollout ---------- */
  var TOKS = ["Plan:", " first,", " score", " each", " instruction", " with", " an", " LLM", " judge,", " then", " keep", " the", " top-ranked", " subset", " and", " fine-tune", " …"];
  var HOT = [2, 10];
  var DIST = [
    { prefix: "Plan: first,", rows: [["score", .46, .14], ["cluster", .21, .58], ["filter", .19, .11], ["rank", .08, .07]],
      cap: "At “score” the two distributions split. With the rubric in view, the teacher prefers “cluster” (criterion 2: topic-aware clustering)." },
    { prefix: "… LLM judge, then", rows: [["keep", .52, .16], ["merge", .12, .55], ["filter", .20, .14], ["drop", .09, .06]],
      cap: "At “keep” the teacher leans toward “merge” (criterion 1: a second, LLM-merging stage). The student is pulled toward both, one token at a time." }
  ];
  var roll = $("#pg-roll"), distGrid = $("#pg-dist"), prefixEl = $("#pg-prefix");
  function buildRoll() {
    roll.innerHTML = "";
    TOKS.forEach(function (t) { var sp = el("span", "pg-tok"); var lead = t.charAt(0) === " " ? " " : ""; if (lead) sp.appendChild(document.createTextNode(lead)); sp.appendChild(el("span", "pg-tokw")).textContent = t.slice(lead.length); roll.appendChild(sp); });
  }
  function showDist(k, instant) {
    var d = DIST[k];
    prefixEl.textContent = d.prefix;
    distGrid.innerHTML = "";
    distGrid.appendChild(el("span", "pg-dist-col", "token"));
    distGrid.appendChild(el("span", "pg-dist-col", "student · x"));
    distGrid.appendChild(el("span", "pg-dist-col", "teacher · x + R"));
    var bars = [];
    d.rows.forEach(function (r) {
      distGrid.appendChild(el("span", "pg-dist-tok", r[0]));
      var s = el("span", "pg-pbar pg-pbar-s", "<i></i>"), t = el("span", "pg-pbar pg-pbar-t", "<i></i>");
      distGrid.appendChild(s); distGrid.appendChild(t);
      bars.push([s.firstChild, r[1]], [t.firstChild, r[2]]);
    });
    var go = function () { bars.forEach(function (b) { b[0].style.width = (b[1] * 100 / .6).toFixed(1) + "%"; }); };
    if (instant) go(); else requestAnimationFrame(function () { requestAnimationFrame(go); });
    $$(".pg-tok", roll).forEach(function (t, i) { t.classList.toggle("pg-hot", i === HOT[k]); });
  }

  /* ---------- illustrative GRPO verdicts ---------- */
  var GROUP = [
    { t: "Cluster instructions by topic, keep representative ones by coverage, then compare against random and score-based filtering …",
      s: [1, 1, 0, 1, 0, 1, 0, 1, 1, 0], g: [1, 1, 0, 1, 1, 1, 1] },
    { t: "Score every instruction with a strong LLM and keep the top 10% for LoRA fine-tuning …",
      s: [1, 0, 0, 0, 0, 1, 0, 0, 1, 0], g: [1, 0, 0, 1, 1, 1, 1] },
    { t: "Two stages: topic-aware selection, then merge near-duplicate pairs with an LLM under a quality constraint, filter by perplexity …",
      s: [1, 1, 1, 1, 1, 1, 1, 0, 1, 0], g: [1, 1, 1, 1, 0, 1, 1] },
    { t: "Train a small quality classifier, drop low-scoring samples, and report accuracy on one benchmark …",
      s: [0, 1, 0, 0, 1, 0, 0, 1, 0, 0], g: [0, 1, 0, 1, 1, 1, 1] }
  ];
  (function () {
    var rs = GROUP.map(function (o) {
      o.rs = o.s.reduce(function (a, b) { return a + b; }, 0) / o.s.length;
      o.rg = o.g.reduce(function (a, b) { return a + b; }, 0) / o.g.length;
      o.r = 0.7 * o.rs + 0.3 * o.rg; return o.r;
    });
    var mean = rs.reduce(function (a, b) { return a + b; }, 0) / rs.length;
    var sd = Math.sqrt(rs.reduce(function (a, b) { return a + (b - mean) * (b - mean); }, 0) / rs.length) || 1;
    GROUP.forEach(function (o) { o.adv = (o.r - mean) / sd; });
  })();
  var grows = $("#pg-grows");
  function buildGroup() {
    grows.innerHTML = "";
    GROUP.forEach(function (o, i) {
      var row = el("div", "pg-grow pg-item");
      row.style.setProperty("--i", i);
      row.appendChild(el("div", "pg-grow-t", "<b>o" + (i + 1) + "</b>" + o.t));
      var cells = el("div", "pg-cells");
      o.s.forEach(function () { cells.appendChild(el("span", "pg-cell")); });
      cells.appendChild(el("span", "pg-cell-gap"));
      o.g.forEach(function () { cells.appendChild(el("span", "pg-cell pg-cell-g")); });
      row.appendChild(cells);
      var sc = el("div", "pg-gscore");
      var k = o.s.reduce(function (a, b) { return a + b; }, 0), j = o.g.reduce(function (a, b) { return a + b; }, 0);
      sc.appendChild(el("span", "pg-sc", k + "/10 · " + j + "/7"));
      sc.appendChild(el("span", "pg-r", "r = " + o.r.toFixed(2)));
      var up = o.adv >= 0;
      sc.appendChild(el("span", "pg-adv " + (up ? "pg-adv-up" : "pg-adv-dn"), (up ? "▲ +" : "▼ −") + Math.abs(o.adv).toFixed(2)));
      row.appendChild(sc);
      grows.appendChild(row);
    });
  }
  function fillVerdictColumn(c) {
    $$(".pg-grow", grows).forEach(function (row, i) {
      var o = GROUP[i], cells = $$(".pg-cell", row), v = c < 10 ? o.s[c] : o.g[c - 10], cell = cells[c];
      cell.classList.add(v ? "pg-y" : "pg-n"); cell.textContent = v ? "✓" : "✗";
    });
  }

  /* ---------- result phase ---------- */
  var AVG = [["Qwen3-1.7B", 22.24, 27.81, "+5.6"], ["Qwen3-4B", 29.72, 34.76, "+5.0"], ["Qwen3-8B", 33.74, 38.55, "+4.8"]];
  var p6 = $("#pg-p6");
  function buildResult() {
    p6.innerHTML = "";
    var key = el("div", "pg-r6-key pg-item", '<span><i style="background:#CFC6B6"></i>untrained base</span><span><i style="background:var(--pg-blue)"></i>OPSD → GRPO on PaperGym-20k</span>');
    p6.appendChild(key);
    AVG.forEach(function (a) {
      var r = el("div", "pg-r6 pg-item");
      r.appendChild(el("div", "pg-r6-l", a[0]));
      var bars = el("div", "pg-r6-bars");
      bars.appendChild(el("div", "pg-r6-bar pg-r6-base", "<i></i><span></span>"));
      bars.appendChild(el("div", "pg-r6-bar pg-r6-full", "<i></i><span></span>"));
      r.appendChild(bars);
      r.appendChild(el("div", "pg-r6-gain", ""));
      r.dataset.base = a[1]; r.dataset.full = a[2]; r.dataset.gain = a[3];
      p6.appendChild(r);
    });
  }
  function growResult(which) {
    $$(".pg-r6", p6).forEach(function (r) {
      var v = parseFloat(r.dataset[which]);
      var bar = $(which === "base" ? ".pg-r6-base" : ".pg-r6-full", r);
      var w = v / 42 * 100;
      bar.firstChild.style.width = w + "%";
      var lab = bar.lastChild; lab.textContent = v.toFixed(2); lab.style.left = w + "%";
      if (which === "full") { $(".pg-r6-gain", r).textContent = r.dataset.gain; }
    });
  }

  /* ------------------------------------------------------------------
     Phase definitions: list of [duration ms, action(instant)]
  ------------------------------------------------------------------ */
  var fig = $("#pg-fig"), cap = $("#pg-fig-cap");
  var panels = $$(".pg-ph", fig), tabs = $$(".pg-ftab", fig), playBtn = $("#pg-fplay");
  function on(p, s) { $$('[data-s="' + s + '"]', panels[p]).forEach(function (n) { n.classList.add("pg-on"); }); }
  function items(list, instant, gap) {
    list.forEach(function (n, i) {
      if (instant) n.classList.add("pg-on");
      else setTimeout(function () { n.classList.add("pg-on"); }, i * (gap || 110));
    });
  }
  function say(t) { cap.innerHTML = t; }

  var PH = [
    { reset: function () {}, steps: [
      [1500, function () { on(0, 0); say("An arXiv paper arrives as LaTeX source, which is cleaner than a rendered PDF."); }],
      [2300, function () { on(0, 1); say("Map: each section is read once, and its content is tagged to the stages it informs."); }],
      [2800, function () { on(0, 2); say("Reduce: extractions are merged per stage. The research goal and background describe the problem …"); $$(".pg-stg-q", panels[0]).forEach(function (n) { pulse(n); }); }],
      [3400, function () { on(0, 3); say("… while the research method and experiment design describe the solution. Concrete numerical results are excluded."); $$(".pg-stg-a", panels[0]).forEach(function (n) { pulse(n); }); }]
    ] },
    { reset: function () {}, steps: [
      [3000, function () { on(1, 0); say("The question is synthesized only from the research goal and background, so it states the problem and nothing more."); pulse($(".pg-qa-q", panels[1]), "b"); }],
      [3300, function () { on(1, 1); say("The reference answer is written only from the method and experiment design. The two never share a source."); pulse($(".pg-qa-a", panels[1])); }],
      [4200, function () { on(1, 2); say("As a result, criteria cannot be earned by paraphrasing the question: 3.7% leakage vs. 11.90–34.10% in existing datasets."); }]
    ] },
    { reset: buildRubrics, steps: [
      [2700, function (I) { on(2, 0); items($$("li", olQ), I); say("R<sub>Q</sub>: ten binary criteria written from the question alone, along both dimensions."); }],
      [2700, function (I) { on(2, 1); items($$("li", olA), I); say("R<sub>A</sub>: ten criteria grounded in the question plus the reference answer, which holds content the question cannot reveal."); }],
      [2800, function () { on(2, 2); RQ.forEach(function (r, i) { if (r[2]) { var li = $$("li", olQ)[i]; li.classList.add("pg-dup"); $(".pg-flag", li).textContent = "dup"; } }); say("Merge the two sets and drop semantic duplicates: 20 candidates → 17 unique."); }],
      [4200, function (I) { on(2, 3); items($$("li", olF), I, 90); pulse($(".pg-rcol-final", panels[2]));
        $$("li", olA).forEach(function (li) { li.classList.add("pg-kept"); $(".pg-flag", li).textContent = "kept"; });
        $$("li", olQ).forEach(function (li) { if (!li.classList.contains("pg-dup")) { li.classList.add("pg-out"); $(".pg-flag", li).textContent = "out"; } });
        say("Rank by importance against the reference answer and keep the top ten: five on methodological innovation, five on experimental design."); }]
    ] },
    { reset: function () { buildRoll(); distGrid.innerHTML = ""; prefixEl.textContent = ""; }, steps: [
      [2900, function (I) { on(3, 0); items($$(".pg-tok", roll), I, 120); say("The self-student sees only the question and writes a plan token by token, on-policy."); }],
      [2000, function () { on(3, 1); pulse($(".pg-who-tea", panels[3])); say("The same model, now given the rubric as privileged context, re-scores the student's own prefix."); }],
      [3600, function (I) { on(3, 2); showDist(0, I); say(DIST[0].cap); }],
      [3600, function (I) { showDist(1, I); pulse($(".pg-dist", panels[3]), "b"); say(DIST[1].cap); }],
      [3600, function () { on(3, 3); say("Averaging the per-token JSD gives a dense loss. Only the student is updated, which builds a broad prior before RL."); }]
    ] },
    { reset: buildGroup, steps: [
      [2500, function (I) { on(4, 0); items($$(".pg-grow", grows), I, 160); say("The warmed-up policy samples a group of plans for the same question."); }],
      [1700, function () { on(4, 1); pulse($(".pg-grader", panels[4]), "g"); say("A frozen self-grader checks every plan against each criterion."); }],
      [3000, function (I) {
        say("Each criterion gets a strict 0/1 verdict: the ten instance criteria first, then the seven general ones.");
        for (var c = 0; c < 17; c++) { if (I) fillVerdictColumn(c); else setTimeout(fillVerdictColumn.bind(null, c), c * 130); }
      }],
      [2800, function (I) { items($$(".pg-gscore > .pg-sc, .pg-gscore > .pg-r", grows), I, 150); say("Verdicts average into r<sub>spec</sub> and r<sub>gen</sub>, and r = 0.7·r<sub>spec</sub> + 0.3·r<sub>gen</sub>."); }],
      [3600, function (I) { on(4, 4); items($$(".pg-gscore > .pg-adv", grows), I, 150); say("Rewards are normalized within the group. Plans above the group mean are reinforced and those below are pushed down."); }]
    ] },
    { reset: buildResult, steps: [
      [1900, function (I) { items($$(".pg-item", p6), true); growResult("base"); say("Five-benchmark average of the untrained Qwen3 base models."); }],
      [3000, function () { growResult("full"); say("After OPSD → GRPO on PaperGym-20k: +5.6, +5.0 and +4.8 points at 1.7B, 4B and 8B."); }],
      [3800, function () { on(5, 2); }]
    ] }
  ];

  /* ---------- engine ---------- */
  var cur = 0, token = 0, playing = !RM, inView = false, started = false;
  function resetPanel(p) {
    $$("[data-s]", panels[p]).forEach(function (n) { n.classList.remove("pg-on"); });
    PH[p].reset();
    $$(".pg-r6-bar i", panels[p]).forEach(function (i) { i.style.width = "0"; });
  }
  function select(p) {
    cur = p;
    tabs.forEach(function (t, i) {
      t.setAttribute("aria-selected", i === p ? "true" : "false");
      t.classList.toggle("pg-done", i < p);
      t.style.setProperty("--pg-prog", i < p ? 1 : 0);
      t.tabIndex = i === p ? 0 : -1;
    });
    panels.forEach(function (ph, i) { ph.classList.toggle("pg-cur", i === p); });
    resetPanel(p);
  }
  function total(p) { return PH[p].steps.reduce(function (a, s) { return a + s[0]; }, 0); }
  function showStatic(p) {
    token++;
    select(p);
    // transitions off for an instant full reveal
    PH[p].steps.forEach(function (s) { s[1](true); });
    tabs[p].style.setProperty("--pg-prog", 1);
  }
  function run(p) {
    var my = ++token;
    select(p);
    var steps = PH[p].steps, T = total(p), done = 0, k = 0, elapsed = 0, last = null;
    steps[0][1](false);
    function frame(ts) {
      if (my !== token) return;
      if (last == null) last = ts;
      var dt = Math.min(ts - last, 250); last = ts;
      if (playing && inView) {
        elapsed += dt;
        tabs[p].style.setProperty("--pg-prog", Math.min(1, (done + elapsed) / T));
        if (elapsed >= steps[k][0]) {
          done += steps[k][0]; elapsed = 0; k++;
          if (k >= steps.length) { run((p + 1) % PH.length); return; }
          steps[k][1](false);
        }
      }
      requestAnimationFrame(frame);
    }
    requestAnimationFrame(frame);
  }
  function setPlaying(v) {
    playing = v;
    playBtn.classList.toggle("pg-paused", !v);
    playBtn.setAttribute("aria-label", v ? "Pause animation" : "Play animation");
  }

  buildRubrics(); buildRoll(); buildGroup(); buildResult();
  tabs.forEach(function (t, i) {
    t.addEventListener("click", function () {
      if (RM) { showStatic(i); return; }
      started = true; setPlaying(true); run(i);
    });
    t.addEventListener("keydown", function (e) {
      if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
        var n = (i + (e.key === "ArrowRight" ? 1 : PH.length - 1)) % PH.length;
        tabs[n].focus(); tabs[n].click();
      }
    });
  });
  playBtn.addEventListener("click", function () {
    if (RM) { showStatic((cur + 1) % PH.length); return; }
    setPlaying(!playing);
  });

  if (RM) {
    setPlaying(false);
    showStatic(0);
  } else {
    setPlaying(true);
    select(0);
    if ("IntersectionObserver" in window) {
      new IntersectionObserver(function (es) {
        es.forEach(function (e) {
          inView = e.isIntersecting;
          if (inView && !started) { started = true; run(0); }
        });
      }, { threshold: 0.25 }).observe(fig);
    } else { inView = true; started = true; run(0); }
    document.addEventListener("visibilitychange", function () {
      if (document.hidden) { inView = false; return; }
      var b = fig.getBoundingClientRect();
      inView = b.bottom > 0 && b.top < window.innerHeight;
    });
  }

  /* ------------------------------------------------------------------
     Results table (Table 1; GRPO → OPSD rows from Table 7)
  ------------------------------------------------------------------ */
  var T1 = {
    q17: [["Qwen3-1.7B (base)", [31.84, 4.89, 55.14, 10.76, 8.58, 22.24], "base"],
          ["w/ SFT", [31.95, 5.85, 57.36, 11.88, 8.50, 23.11]],
          ["w/ OPSD", [34.31, 6.75, 60.61, 14.16, 10.45, 25.26]],
          ["w/ GRPO", [31.62, 5.34, 55.67, 11.47, 8.60, 22.54]],
          ["w/ GRPO → OPSD", [34.09, 7.16, 61.86, 14.41, 11.35, 25.77], "t7"],
          ["w/ OPSD → GRPO (ours)", [34.90, 8.37, 65.93, 17.38, 12.45, 27.81], "ours"]],
    q4: [["Qwen3-4B (base)", [41.97, 13.48, 63.15, 16.12, 13.89, 29.72], "base"],
         ["w/ SFT", [41.57, 12.14, 64.87, 17.90, 15.04, 30.30]],
         ["w/ OPSD", [44.03, 15.71, 66.93, 18.98, 15.06, 32.14]],
         ["w/ GRPO", [43.64, 13.60, 66.97, 18.57, 15.95, 31.75]],
         ["w/ GRPO → OPSD", [44.34, 16.30, 70.03, 20.54, 17.64, 33.77], "t7"],
         ["w/ OPSD → GRPO (ours)", [45.15, 16.93, 70.74, 22.81, 18.19, 34.76], "ours"]],
    q8: [["Qwen3-8B (base)", [46.07, 20.28, 66.65, 18.69, 17.03, 33.74], "base"],
         ["w/ SFT", [45.29, 17.91, 67.53, 17.52, 15.68, 32.79]],
         ["w/ OPSD", [47.41, 23.17, 69.17, 21.42, 18.04, 35.84]],
         ["w/ GRPO", [48.09, 20.76, 71.02, 20.26, 19.17, 35.86]],
         ["w/ GRPO → OPSD", [48.36, 22.27, 72.53, 22.55, 20.53, 37.25], "t7"],
         ["w/ OPSD → GRPO (ours)", [49.41, 23.53, 73.48, 24.47, 21.88, 38.55], "ours"]],
    ref: [["Proprietary models"],
          ["Qwen3.5-Plus", [63.74, 47.32, 75.12, 27.28, 27.07, 48.11]],
          ["GLM-5.1", [63.93, 51.89, 78.69, 30.44, 28.73, 50.74]],
          ["Kimi K2.6", [63.31, 54.49, 73.19, 31.12, 36.07, 51.64]],
          ["Claude-Sonnet-5", [60.10, 60.03, 66.04, 36.17, 39.63, 52.39]],
          ["DeepSeek-V4-Flash", [62.04, 52.97, 79.59, 29.82, 37.74, 52.43]],
          ["GPT-5.1", [63.75, 61.66, 76.52, 36.59, 34.11, 54.53]],
          ["Rubric-based models"],
          ["Intern-S1-Mini (8B)", [42.69, 18.43, 68.60, 7.48, 4.48, 28.34]],
          ["Rebicon-Preview (30B-A3B)", [56.83, 25.40, 76.59, 20.88, 20.42, 40.02]],
          ["S1-VL-RL (32B)", [57.77, 29.23, 72.09, 22.31, 23.68, 41.02]],
          ["For comparison"],
          ["Qwen3-8B w/ OPSD → GRPO (ours)", [49.41, 23.53, 73.48, 24.47, 21.88, 38.55], "ours"]]
  };
  // subscripts exactly as printed in Table 1 (computed by the authors from unrounded scores); row order as in T1
  var DELTAS = {
    q17: [null, [0.11, 0.96, 2.22, 1.12, -0.08, 0.87], [2.47, 1.86, 5.47, 3.40, 1.87, 3.01], [-0.22, 0.45, 0.53, 0.71, 0.02, 0.30], null, [3.06, 3.48, 10.79, 6.62, 3.87, 5.56]],
    q4: [null, [-0.40, -1.34, 1.72, 1.78, 1.15, 0.58], [2.06, 2.23, 3.78, 2.86, 1.17, 2.42], [1.67, 0.12, 3.82, 2.45, 2.06, 2.02], null, [3.18, 3.45, 7.59, 6.69, 4.30, 5.04]],
    q8: [null, [-0.78, -2.37, 0.88, -1.17, -1.35, -0.96], [1.34, 2.89, 2.52, 2.73, 1.01, 2.10], [2.02, 0.48, 4.37, 1.57, 2.14, 2.12], null, [3.34, 3.25, 6.83, 5.78, 4.85, 4.81]]
  };
  var tbody = $("#pg-tbl tbody"), segs = $$(".pg-seg");
  function renderTable(g) {
    segs.forEach(function (s) { s.setAttribute("aria-selected", s.dataset.g === g ? "true" : "false"); });
    var rows = T1[g]; tbody.innerHTML = "";
    // best per column within each block (blocks split by group header rows; "For comparison" rows excluded)
    var blocks = [], curB = [];
    rows.forEach(function (r) { if (!r[1]) { if (curB.length) blocks.push(curB); curB = []; curB.head = r[0]; } else curB.push(r); });
    if (curB.length) blocks.push(curB);
    var best = new Map();
    blocks.forEach(function (b) {
      if (b.head === "For comparison") return;
      for (var c = 0; c < 6; c++) {
        var m = Math.max.apply(null, b.map(function (r) { return r[1][c]; }));
        b.forEach(function (r) { if (r[1][c] === m) { if (!best.has(r)) best.set(r, {}); best.get(r)[c] = true; } });
      }
    });
    rows.forEach(function (r, ri) {
      var tr = el("tr");
      if (!r[1]) { tr.className = "pg-grp"; var td0 = el("td", "", r[0]); td0.colSpan = 7; tr.appendChild(td0); tbody.appendChild(tr); return; }
      if (r[2] === "ours") tr.className = "pg-ours";
      var name = el("td", "", r[0] + (r[2] === "t7" ? '<span class="pg-src7">Table 7</span>' : ""));
      tr.appendChild(name);
      r[1].forEach(function (v, c) {
        var td = el("td");
        var isBest = best.has(r) && best.get(r)[c];
        if (isBest) td.className = "pg-best";
        var html = '<span class="pg-v">' + v.toFixed(2) + "</span>";
        var dl = DELTAS[g] && DELTAS[g][ri];
        if (dl) {
          var d = dl[c];
          html += '<span class="pg-dl ' + (d >= 0 ? "pg-dl-up" : "pg-dl-dn") + '">' + (d >= 0 ? "+" : "−") + Math.abs(d).toFixed(2) + "</span>";
        } else if (DELTAS[g]) { html += '<span class="pg-dl"></span>'; }
        td.innerHTML = html;
        tr.appendChild(td);
      });
      tbody.appendChild(tr);
    });
  }
  segs.forEach(function (s) { s.addEventListener("click", function () { renderTable(s.dataset.g); }); });
  renderTable("q8");

  /* ---------- leakage bars ---------- */
  var LEAK = [["PaperGym-20k", 3.73, 1], ["PaperGym-Innov", 4.71, 1], ["PaperGym-Design", 4.97, 1], null,
              ["HealthBench", 11.90], ["RubricHub Science", 17.39], ["ResearchQA", 19.22], ["ResearchPlanGen-ML", 31.29], ["ResearchPlanGen-ArXiv", 34.10]];
  var lb = $("#pg-leakbars");
  LEAK.forEach(function (d) {
    if (!d) { lb.appendChild(el("div", "pg-bar-sep")); return; }
    var r = el("div", "pg-bar" + (d[2] ? " pg-bar-pg" : ""));
    r.setAttribute("aria-hidden", "true");
    r.appendChild(el("span", "pg-bar-l", d[0]));
    var t = el("span", "pg-bar-t", "<i></i>"); t.firstChild.dataset.w = (d[1] / 36 * 100).toFixed(2);
    r.appendChild(t);
    r.appendChild(el("span", "pg-bar-v", d[1].toFixed(2) + "%"));
    lb.appendChild(r);
  });
  function growLeak() { $$(".pg-bar-t i", lb).forEach(function (i) { i.style.width = i.dataset.w + "%"; }); }
  if (RM || !("IntersectionObserver" in window)) growLeak();
  else new IntersectionObserver(function (es, o) { es.forEach(function (e) { if (e.isIntersecting) { growLeak(); o.disconnect(); } }); }, { threshold: 0.3 }).observe(lb);

  /* ---------- BibTeX copy ---------- */
  var cb = $("#pg-copy"), pre = $("#pg-bibtex");
  cb.addEventListener("click", function () {
    var txt = pre.textContent;
    var ok = function () { cb.textContent = "Copied"; cb.classList.add("pg-copied"); setTimeout(function () { cb.textContent = "Copy"; cb.classList.remove("pg-copied"); }, 1800); };
    if (navigator.clipboard && navigator.clipboard.writeText) navigator.clipboard.writeText(txt).then(ok, fallback); else fallback();
    function fallback() { var ta = document.createElement("textarea"); ta.value = txt; ta.style.position = "fixed"; ta.style.opacity = "0"; document.body.appendChild(ta); ta.select(); try { document.execCommand("copy"); ok(); } catch (e) {} ta.remove(); }
  });
})();
