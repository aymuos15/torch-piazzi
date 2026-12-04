// Interactive benchmark report: filters, a solver-by-problem matrix, performance and data profiles, and tables.
//
// The same file runs in the standalone report (`python -m piazzi.benchmark report`, inlined) and on the
// documentation's Benchmarks page. It reads the data that piazzi.benchmark._report.report_data() embeds in each
// `.pz-report` element as JSON. The computations are pure functions on that data (exported on
// `globalThis.PiazziBenchmark` and tested with node in tests/js/); the rest builds the DOM. Names and messages come
// from the report: they are only ever set with textContent.
(function () {
  "use strict";

  // -- measures -----------------------------------------------------------------------------------------------------
  const MEASURES = {
    // In units of one value-only evaluation, with the weights of piazzi's evaluation_cost(): a value and its gradient
    // by reverse-mode autograd costs about two, and an evaluation of second-order information what the runner
    // recorded for the solver (sw): 1 + n for a dense Jacobian by forward-mode autograd, 1 + k for residual blocks
    // whose residuals each see k coordinates, 2 for a Hessian-vector product; 1 + n in an older report.
    cost: {
      label: "Cost (weighted evaluations)",
      short: "cost",
      get: (r) => r.f + 2 * r.fg + (r.sw ?? r.nvar + 1) * r.sys,
      counts: true,
    },
    n_fun_grad: { label: "n_fun_grad", short: "n_fun_grad", get: (r) => r.fg, counts: true },
    n_fun: { label: "n_fun", short: "n_fun", get: (r) => r.f, counts: true },
    n_system: { label: "n_system", short: "n_system", get: (r) => r.sys, counts: true },
    time: { label: "Elapsed time", short: "time", get: (r) => (r.t == null ? 0 : r.t), counts: false },
  };
  const BINS = [1, 2, 4, 8]; // matrix shades: the best, within 2x, 4x, 8x of it, and beyond
  const TIE = 1e-9; // a value within this relative margin of the best is a tie for the best

  // -- pure computations --------------------------------------------------------------------------------------------

  /** The cases (problem, start) of the report, each with its run per solver index. */
  function indexCases(data) {
    const cases = new Map();
    for (const run of data.runs) {
      run.nvar = data.problems[run.p].nvar; // for the cost of an evaluation of second-order information
      const key = run.p + "|" + run.start;
      if (!cases.has(key)) cases.set(key, { p: run.p, start: run.start, runs: new Map() });
      cases.get(key).runs.set(run.s, run);
    }
    return Array.from(cases.values()).sort((a, b) => a.p - b.p || a.start - b.start);
  }

  /** Whether a solver ran on a case (a row exists and is not "unsupported"). */
  function ran(c, s) {
    const run = c.runs.get(s);
    return run !== undefined && run.status !== "unsupported";
  }

  /**
   * The cases whose problem passes the filter: a group ("" for all) and a case-insensitive text in the label, or the
   * whole label when `exact` is set (a click on a problem of the matrix: "mgh.pb1" must not also give mgh.pb10).
   */
  function filterCases(cases, data, filter) {
    const text = (filter.text || "").trim().toLowerCase();
    return cases.filter((c) => {
      const problem = data.problems[c.p];
      const label = problem.label.toLowerCase();
      const match = !text || (filter.exact ? label === text : label.includes(text));
      return (!filter.group || problem.group === filter.group) && match;
    });
  }

  /**
   * The solvers that count the measure: a solver that never counts a kind of evaluation (a least-squares solver has no
   * n_fun_grad) has nothing to compare on it, and would show as solving nothing.
   */
  function countingSolvers(cases, solvers, measure) {
    const get = MEASURES[measure].get;
    return solvers.filter((s) => cases.some((c) => ran(c, s) && get(c.runs.get(s)) > 0));
  }

  /** The cost of a solved run on the measure, or Infinity for a failure (not solved, or nothing counted). */
  function cost(run, measure) {
    if (run === undefined || !run.solved) return Infinity;
    const value = MEASURES[measure].get(run);
    return value > 0 ? value : Infinity;
  }

  /**
   * Performance ratios (Dolan and Moré, 2002): r[p][s] = t[p][s] / min over the solvers of t[p][·], with
   * t = Infinity for a failure. A case that no solver solved keeps Infinity for all, so it lowers every curve alike.
   */
  function performanceRatios(cases, solvers, measure) {
    return cases.map((c) => {
      const costs = solvers.map((s) => cost(c.runs.get(s), measure));
      const best = Math.min(...costs);
      return costs.map((t) => (Number.isFinite(t) ? Math.max(1, t / best) : Infinity));
    });
  }

  /**
   * Budgets of a data profile (Moré and Wild, 2009): the cost in simplex gradients, t[p][s] / (n_p + 1), with n_p the
   * number of variables of the problem; Infinity for a failure.
   */
  function dataBudgets(cases, solvers, measure, data) {
    return cases.map((c) => solvers.map((s) => cost(c.runs.get(s), measure) / (data.problems[c.p].nvar + 1)));
  }

  /**
   * The profile of one solver: the steps (x, fraction of the cases with a value <= x) of its column of values.
   * `rho(x)` is the fraction of the n cases with a value at most x; Infinity never counts.
   */
  function profile(values) {
    const n = values.length;
    const finite = values.filter(Number.isFinite).sort((a, b) => a - b);
    const steps = [];
    finite.forEach((x, i) => {
      if (i + 1 < finite.length && finite[i + 1] === x) return; // one step per distinct value
      steps.push([x, (i + 1) / n]);
    });
    const rho = (x) => {
      let k = 0;
      while (k < finite.length && finite[k] <= x * (1 + TIE)) k += 1;
      return n ? k / n : 0;
    };
    return { steps, rho, solved: n ? finite.length / n : 0 };
  }

  /** A column of a matrix (one value per case) for each solver. */
  function columns(matrix, count) {
    return Array.from({ length: count }, (_, j) => matrix.map((row) => row[j]));
  }

  /**
   * The shade of a cell of the matrix. Kinds: "none" (did not run), "failed" (an exception or a non-finite result),
   * "false" (reported converged without reaching the optimum), "unsolved", "solved". A solved run has a bin, 0 for
   * the best of the case (or a tie), then 1 to 4 for within 2x, 4x, 8x and beyond, or null when the measure counts
   * nothing for it.
   */
  function cell(run, best, measure) {
    if (run === undefined || run.status === "unsupported") return { kind: "none" };
    if (run.status === "exception" || run.status === "non_finite") return { kind: "failed" };
    if (!run.solved) return { kind: run.converged ? "false" : "unsolved" };
    const t = cost(run, measure);
    if (!Number.isFinite(t) || !Number.isFinite(best)) return { kind: "solved", bin: null, ratio: null };
    const ratio = Math.max(1, t / best);
    let bin = BINS.findIndex((limit) => ratio <= limit * (1 + TIE));
    if (bin < 0) bin = BINS.length;
    return { kind: "solved", bin, ratio };
  }

  /** The best (smallest) cost among the solvers on a case, or Infinity. */
  function bestCost(c, solvers, measure) {
    return Math.min(Infinity, ...solvers.map((s) => cost(c.runs.get(s), measure)));
  }

  /**
   * The groups of a profile: the cases split by which of the solvers ran them. A profile needs the same cases for
   * every curve, and solvers that take bounds run problems that the others do not run: each group is one set of
   * solvers with every case that exactly those ran, largest first. Groups of one solver are dropped when any group
   * has more, since a profile of one solver compares nothing.
   */
  function profileGroups(cases, solvers) {
    const groups = new Map();
    for (const c of cases) {
      const set = solvers.filter((s) => ran(c, s));
      if (!set.length) continue;
      const key = set.join(",");
      if (!groups.has(key)) groups.set(key, { solvers: set, cases: [] });
      groups.get(key).cases.push(c);
    }
    let list = Array.from(groups.values());
    if (list.some((g) => g.solvers.length > 1)) list = list.filter((g) => g.solvers.length > 1);
    return list.sort((a, b) => b.cases.length - a.cases.length || b.solvers.length - a.solvers.length);
  }

  /** Summary of each solver on the comparable cases: solved, fastest, within 2x and 4x, and false convergence. */
  function summary(cases, solvers, measure) {
    const ratios = columns(performanceRatios(cases, solvers, measure), solvers.length);
    return solvers.map((s, j) => {
      const p = profile(ratios[j]);
      const runs = cases.map((c) => c.runs.get(s));
      return {
        solver: s,
        solved: runs.filter((r) => r.solved).length,
        fastest: Math.round(p.rho(1) * cases.length),
        within2: Math.round(p.rho(2) * cases.length),
        within4: Math.round(p.rho(4) * cases.length),
        falseConvergence: runs.filter((r) => !r.solved && r.converged).length,
      };
    });
  }

  /** Rows sorted by a key, stably, with missing values last in both directions. */
  function sortRows(rows, key, ascending) {
    const sign = ascending ? 1 : -1;
    return rows
      .map((row, i) => [row, i])
      .sort(([a, i], [b, j]) => {
        const x = a[key];
        const y = b[key];
        const missingX = x === null || x === undefined;
        const missingY = y === null || y === undefined;
        if (missingX || missingY) return missingX === missingY ? i - j : missingX ? 1 : -1;
        const order = typeof x === "string" ? x.localeCompare(y, undefined, { numeric: true }) : x - y;
        return order ? sign * order : i - j;
      })
      .map(([row]) => row);
  }

  // -- formatting ---------------------------------------------------------------------------------------------------
  const MAX_DIGITS = 12; // an exact optimum scores 300 digits: 1e-30 and 1e-25 are the same here

  function formatNumber(value, kind) {
    if (value === null || value === undefined) return "—";
    if (kind === "digits") return value >= MAX_DIGITS ? "≥" + MAX_DIGITS : value.toFixed(1);
    if (kind === "objective") {
      const size = Math.abs(value);
      return size && (size < 1e-3 || size >= 1e6) ? value.toExponential(3) : Number(value.toPrecision(4)).toString();
    }
    if (kind === "time") return Number(value.toPrecision(3)).toString();
    if (kind === "ratio") return value >= 100 ? value.toFixed(0) + "×" : Number(value.toPrecision(3)) + "×";
    if (kind === "percent") return (100 * value).toFixed(0) + "%";
    // A data profile's budget: whole numbers from 1,000 on, as its ticks are powers of two (4,096, not 4,100).
    if (kind === "budget")
      return (value >= 1000 ? Math.round(value) : Number(value.toPrecision(3))).toLocaleString("en");
    return String(value);
  }

  const STATUS_LABELS = {
    converged: "converged",
    max_iter: "budget",
    unknown: "stopped",
    non_finite: "non-finite",
    exception: "error",
    unsupported: "not run",
  };

  // -- DOM helpers --------------------------------------------------------------------------------------------------
  const SVG = "http://www.w3.org/2000/svg";

  function el(tag, attrs, ...children) {
    const node = tag.startsWith("svg:") ? document.createElementNS(SVG, tag.slice(4)) : document.createElement(tag);
    for (const [key, value] of Object.entries(attrs || {})) {
      if (value === null || value === undefined || value === false) continue;
      if (key === "text") node.textContent = value;
      else if (key === "class") node.setAttribute("class", value);
      else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
      else node.setAttribute(key, value === true ? "" : value);
    }
    for (const child of children.flat()) if (child) node.append(child);
    return node;
  }

  function colour(s) {
    return `var(--pz-series-${s % 8})`;
  }

  function dash(s) {
    return ["", "7 4", "2 4"][Math.floor(s / 8) % 3] || null;
  }

  // -- the report ---------------------------------------------------------------------------------------------------
  function mount(root) {
    const source = root.querySelector('script[type="application/json"]');
    if (!source || root.dataset.mounted) return;
    root.dataset.mounted = "true";
    const data = JSON.parse(source.textContent);
    const heading = root.dataset.heading || "h2";
    const sub = heading === "h2" ? "h3" : "h4";
    const deeper = sub === "h3" ? "h4" : "h5";
    const cases = indexCases(data);
    const groups = Array.from(new Set(data.problems.map((p) => p.group)));
    const state = {
      measure: "cost",
      group: "",
      text: "",
      exact: false,
      solvers: new Set(data.solvers.map((_, s) => s)), // all: the profiles group them by the cases they share
      status: "",
      sort: { key: "problem", ascending: true },
    };

    const tooltip = el("div", { class: "pz-tooltip", role: "status", hidden: true });
    const showTip = (event, lines) => {
      tooltip.replaceChildren(
        ...lines.map(([label, value, s]) =>
          el(
            "div",
            { class: "pz-tip-row" },
            s === undefined ? null : el("span", { class: "pz-key", style: `border-color:${colour(s)}` }),
            value === undefined ? el("strong", { text: label }) : el("span", { text: label + " " }),
            value === undefined ? null : el("strong", { text: value }),
          ),
        ),
      );
      tooltip.hidden = false;
      const x = Math.min(event.clientX + 14, window.innerWidth - tooltip.offsetWidth - 8);
      const y = Math.min(event.clientY + 14, window.innerHeight - tooltip.offsetHeight - 8);
      tooltip.style.left = `${Math.max(8, x)}px`;
      tooltip.style.top = `${Math.max(8, y)}px`;
    };
    const hideTip = () => {
      tooltip.hidden = true;
    };

    // Filters: one row above everything they scope.
    const measure = el(
      "select",
      { onchange: (e) => update({ measure: e.target.value }) },
      Object.entries(MEASURES).map(([key, m]) => el("option", { value: key, text: m.label })),
    );
    const group = el(
      "select",
      { onchange: (e) => update({ group: e.target.value }) },
      el("option", { value: "", text: "All problems" }),
      groups.map((g) => el("option", { value: g, text: g })),
    );
    const search = el("input", {
      type: "search",
      placeholder: "Problem name",
      oninput: (e) => update({ text: e.target.value, exact: false }),
    });
    const controls = el(
      "div",
      { class: "pz-controls" },
      el("label", {}, "Measure ", measure),
      el("label", {}, "Problems ", group),
      el("label", {}, "Search ", search),
    );
    const chips = data.solvers.map((name, s) =>
      el(
        "label",
        { class: "pz-chip" },
        el("input", {
          type: "checkbox",
          checked: state.solvers.has(s),
          onchange: (e) => {
            if (e.target.checked) state.solvers.add(s);
            else state.solvers.delete(s);
            render();
          },
        }),
        el("svg:svg", { width: 22, height: 10, "aria-hidden": "true" }, [
          el("svg:line", {
            x1: 1,
            x2: 21,
            y1: 5,
            y2: 5,
            stroke: colour(s),
            "stroke-width": 2,
            "stroke-dasharray": dash(s),
          }),
        ]),
        el("span", { text: name }),
      ),
    );
    const solverBox = el("fieldset", { class: "pz-solvers" }, el("legend", { text: "Solvers" }), chips);
    const note = el("p", { class: "pz-note" });
    const matrix = el("div", { class: "pz-section" });
    const profiles = el("div", { class: "pz-section" });
    const table = el("div", { class: "pz-section" });
    root.replaceChildren(source, controls, solverBox, note, matrix, profiles, table, tooltip);
    window.addEventListener("scroll", hideTip, { passive: true }); // the pointer may never leave a scrolled-away mark

    function update(change) {
      Object.assign(state, change);
      render();
    }

    function render() {
      hideTip();
      const selected = Array.from(state.solvers).sort((a, b) => a - b);
      const shown = filterCases(cases, data, state);
      const m = state.measure;
      const groups = profileGroups(shown, selected);
      note.textContent = groupNote(groups, selected, shown);
      renderMatrix(shown, selected, m);
      renderProfiles(groups, m);
      renderTables(shown, selected);
    }

    /** Which cases the profiles use: the groups, and the cases that no group holds. */
    function groupNote(groups, selected, shown) {
      const names = (solvers) => solvers.map((s) => data.solvers[s]).join(", ");
      const run = shown.filter((c) => selected.some((s) => ran(c, s))).length;
      const grouped = groups.reduce((n, g) => n + g.cases.length, 0);
      let text = `${selected.length} solvers selected and ${shown.length} cases match the filters. `;
      if (!groups.length) return `${text}No selected solver ran any of them.`;
      if (groups.length === 1 && groups[0].solvers.length === selected.length) {
        text += `The profiles and the summary use the ${grouped} cases that every selected solver ran.`;
      } else if (groups.length === 1) {
        const all = groups[0].solvers.length === 1 ? "" : " all";
        const who = `${names(groups[0].solvers)}${all}`;
        text += `The profiles and the summary use the ${grouped} cases that ${who} ran.`;
      } else {
        text +=
          "The selected solvers did not all run the same cases, so the profiles and the summaries come in " +
          `${groups.length} groups, each on the cases that its solvers all ran.`;
      }
      if (run > grouped) {
        text += ` ${run - grouped} cases are in no profile: only one selected solver ran each of them.`;
      }
      return text;
    }

    // -- matrix --------------------------------------------------------------------------------------------------
    function renderMatrix(shown, selected, m) {
      const rows = new Map();
      for (const c of shown) {
        if (!selected.some((s) => ran(c, s))) continue;
        if (!rows.has(c.p)) rows.set(c.p, []);
        rows.get(c.p).push(c);
      }
      const starts = Array.from(new Set(shown.map((c) => c.start))).sort((a, b) => a - b);
      const idle = selected.filter((s) => !shown.some((c) => ran(c, s)));
      selected = selected.filter((s) => !idle.includes(s)); // a column of "not run" only would be noise
      const intro = el("p", {
        text:
          "One row per problem and one block per solver, with a cell per starting point (left to right: " +
          starts.join(", ") +
          `). A solved run is shaded by its ${MEASURES[m].short} relative to the cheapest selected solver ` +
          "that solved the same case: the stronger the shade, the closer to the cheapest, and a 1 marks the " +
          "cheapest. Hover over a cell for its numbers; click a problem to list its runs below." +
          (idle.length
            ? ` Not shown, as they ran none of these problems: ${idle.map((s) => data.solvers[s]).join(", ")}.`
            : ""),
      });
      if (!rows.size || !selected.length) {
        matrix.replaceChildren(el(sub, { text: "Solved by which solver" }), el("p", { text: "No runs match." }));
        return;
      }
      const grid = el("div", {
        class: "pz-matrix",
        role: "table",
        "aria-label": "Runs by problem and solver",
        style: `--pz-starts:${starts.length};--pz-solvers:${selected.length}`,
      });
      grid.append(
        el("div", { class: "pz-corner", role: "columnheader", text: "Problem" }),
        ...selected.map((s) =>
          el("div", { class: "pz-col", role: "columnheader", title: data.solvers[s], text: data.solvers[s] }),
        ),
      );
      for (const [p, rowCases] of rows) {
        const label = data.problems[p].label;
        grid.append(
          el("button", {
            class: "pz-row",
            role: "rowheader",
            type: "button",
            text: label,
            title: "List the runs of " + label,
            onclick: () => {
              search.value = label;
              update({ text: label, exact: true });
              table.scrollIntoView({ behavior: "smooth", block: "start" });
            },
          }),
        );
        for (const s of selected) {
          const block = el("div", { class: "pz-block", role: "cell" });
          for (const start of starts) {
            const c = rowCases.find((x) => x.start === start);
            const run = c?.runs.get(s);
            const shade = c ? cell(run, bestCost(c, selected, m), m) : { kind: "none" };
            const node = el("span", {
              class: `pz-cell pz-${shade.kind}` + (shade.kind === "solved" ? ` pz-bin-${shade.bin ?? "na"}` : ""),
              "aria-label": `${label}, start ${start}, ${data.solvers[s]}: ${describe(shade)}`,
              // The cheapest of the case (or a tie) is marked as well as shaded: 1 for 1x.
              text: shade.bin === 0 ? "1" : { false: "!", failed: "×", unsolved: "·" }[shade.kind] || "",
            });
            if (run && shade.kind !== "none") {
              node.addEventListener("pointermove", (e) => showTip(e, cellTip(label, start, s, run, shade)));
              node.addEventListener("pointerleave", hideTip);
            }
            block.append(node);
          }
          grid.append(block);
        }
      }
      matrix.replaceChildren(
        el(sub, { text: "Solved by which solver" }),
        intro,
        matrixLegend(m),
        el("div", { class: "pz-scroll" }, grid),
      );
    }

    function describe(shade) {
      if (shade.kind === "solved") {
        return shade.ratio === null ? "solved" : `solved, ${formatNumber(shade.ratio, "ratio")} the cheapest`;
      }
      return {
        none: "not run",
        failed: "failed (error or non-finite)",
        false: "reported converged, wrong answer",
        unsolved: "not solved",
      }[shade.kind];
    }

    function cellTip(label, start, s, run, shade) {
      const lines = [[`${label}, start ${start}`], [data.solvers[s], STATUS_LABELS[run.status] || run.status, s]];
      lines.push(["result", describe(shade)]);
      if (run.digits !== null) lines.push(["correct digits", formatNumber(run.digits, "digits")]);
      lines.push(["evaluations", `${run.fg} / ${run.f} / ${run.sys} (fun_grad / fun / system)`]);
      if (run.t !== null) lines.push(["time", formatNumber(run.t, "time") + " s"]);
      if (run.message) lines.push([run.message, undefined]);
      return lines;
    }

    function matrixLegend(m) {
      const what = MEASURES[m].short;
      const items = [
        ["pz-solved pz-bin-0", "1", `cheapest ${what} (or a tie)`],
        ["pz-solved pz-bin-1", "", "≤ 2×"],
        ["pz-solved pz-bin-2", "", "≤ 4×"],
        ["pz-solved pz-bin-3", "", "≤ 8×"],
        ["pz-solved pz-bin-4", "", "> 8×"],
        ["pz-solved pz-bin-na", "", `solved, no ${what} counted`],
        ["pz-unsolved", "·", "not solved"],
        ["pz-false", "!", "reported converged, but not solved"],
        ["pz-failed", "×", "error or non-finite"],
        ["pz-none", "", "not run"],
      ];
      return el(
        "ul",
        { class: "pz-legend" },
        items.map(([cls, glyph, text]) =>
          el(
            "li",
            {},
            el("span", { class: `pz-cell ${cls}`, "aria-hidden": "true", text: glyph }),
            el("span", { text }),
          ),
        ),
      );
    }

    // -- profiles ------------------------------------------------------------------------------------------------
    function renderProfiles(groups, m) {
      const what = m === "time" ? "time" : MEASURES[m].short;
      const children = [
        el(sub, { text: "Profiles" }),
        el("p", {
          text:
            "The performance profile of a solver (Dolan and Moré, 2002) is the fraction of the cases that it solved " +
            `within a factor τ of the cheapest ${what} of any solver of its group on that case: at τ = 1, the ` +
            "fraction where it was the cheapest (ties count for each); at the right, the fraction it solved at all. " +
            "Higher is better, and the curves depend on which solvers are compared." +
            (MEASURES[m].counts
              ? " The data profile (Moré and Wild, 2009) is the fraction solved within " +
                `α × (n + 1) ${what}, with n the number of variables: α counts simplex gradients, the cost of a ` +
                "forward-difference gradient, and the curve of a solver does not depend on the others."
              : ""),
        }),
      ];
      if (!groups.length) children.push(el("p", { text: "No selected solver ran any of these cases." }));
      for (const g of groups) {
        const counting = MEASURES[m].counts ? countingSolvers(g.cases, g.solvers, m) : g.solvers;
        const silent = g.solvers.filter((s) => !counting.includes(s)).map((s) => data.solvers[s]);
        children.push(
          el(deeper, { text: `${g.solvers.map((s) => data.solvers[s]).join(", ")}: ${g.cases.length} cases` }),
          el("p", {
            class: "pz-note",
            text:
              groupDescription(g) +
              (silent.length ? ` ${silent.join(", ")} count no ${what}, so ${what} cannot rank them.` : ""),
          }),
        );
        if (!counting.length) continue;
        const ratios = columns(performanceRatios(g.cases, counting, m), counting.length);
        children.push(
          plot({
            series: counting.map((s, j) => ({ s, values: ratios[j] })),
            from: 0,
            xLabel: `τ: ${what} relative to the cheapest solver (log scale)`,
            yLabel: "cases solved within τ",
            xFormat: (v) => formatNumber(v, "ratio"),
            title: "Performance profile",
          }),
        );
        if (MEASURES[m].counts) {
          const budgets = columns(dataBudgets(g.cases, counting, m, data), counting.length);
          children.push(
            plot({
              series: counting.map((s, j) => ({ s, values: budgets[j] })),
              xLabel: `α: ${what} / (n + 1) (log scale)`,
              yLabel: "cases solved within α",
              xFormat: (v) => formatNumber(v, "budget"),
              title: "Data profile",
            }),
          );
        }
        const rows = summary(g.cases, counting, m);
        children.push(
          simpleTable(
            ["Solver", "Solved", "Cheapest", "Within 2×", "Within 4×", "Reported converged, not solved"],
            rows.map((r) => [data.solvers[r.solver], r.solved, r.fastest, r.within2, r.within4, r.falseConvergence]),
            g.cases.length,
          ),
        );
      }
      profiles.replaceChildren(...children);
    }

    /** Which problems a group's cases come from: their families, as in the problem filter. */
    function groupDescription(g) {
      const families = Array.from(new Set(g.cases.map((c) => data.problems[c.p].group)));
      const who = g.solvers.length === 1 ? "this solver" : "these solvers all";
      return `The ${g.cases.length} cases (${families.join(", ")}) that ${who} ran.`;
    }

    /** A step plot of the profiles of the series, on a log2 x axis, with a crosshair and a tooltip. */
    function plot({ series, from, xLabel, yLabel, xFormat, title }) {
      const W = 680;
      const H = 300;
      const left = 52;
      const right = 16;
      const top = 12;
      const bottom = 52;
      const curves = series.map(({ s, values }) => ({ s, ...profile(values) }));
      const finite = curves.flatMap((c) => c.steps.map(([x]) => x));
      if (!finite.length) return el("p", { text: "No selected solver solved any of these cases." });
      const lo = from ?? Math.floor(Math.log2(Math.min(...finite)));
      let hi = Math.ceil(Math.log2(Math.max(...finite)) + 1e-12);
      if (hi <= lo) hi = lo + 1;
      const x = (v) => left + ((W - left - right) * (Math.log2(v) - lo)) / (hi - lo);
      const y = (f) => H - bottom - (H - top - bottom) * f;
      const svg = el("svg:svg", {
        viewBox: `0 0 ${W} ${H}`,
        class: "pz-plot",
        role: "img",
        "aria-label": `${title}: ${yLabel} against ${xLabel}`,
      });
      const tickStep = Math.max(1, Math.ceil((hi - lo) / 8));
      for (let e = lo; e <= hi; e += tickStep) {
        svg.append(
          el("svg:line", { class: "pz-grid", x1: x(2 ** e), x2: x(2 ** e), y1: y(0), y2: y(1) }),
          el("svg:text", {
            class: "pz-tick",
            x: x(2 ** e),
            y: y(0) + 16,
            "text-anchor": "middle",
            text: xFormat(2 ** e),
          }),
        );
      }
      for (const f of [0, 0.25, 0.5, 0.75, 1]) {
        svg.append(
          el("svg:line", { class: f ? "pz-grid" : "pz-axis", x1: left, x2: W - right, y1: y(f), y2: y(f) }),
          el("svg:text", {
            class: "pz-tick",
            x: left - 6,
            y: y(f) + 4,
            "text-anchor": "end",
            text: formatNumber(f, "percent"),
          }),
        );
      }
      svg.append(
        el("svg:text", {
          class: "pz-label",
          x: (left + W - right) / 2,
          y: H - 10,
          "text-anchor": "middle",
          text: xLabel,
        }),
        el("svg:text", {
          class: "pz-label",
          x: 12,
          y: (top + H - bottom) / 2,
          "text-anchor": "middle",
          transform: `rotate(-90 12 ${(top + H - bottom) / 2})`,
          text: yLabel,
        }),
      );
      for (const c of curves) {
        // From the left edge at 0, a step up at each value, and on to the right edge at the fraction solved.
        let d = `M ${x(2 ** lo)} ${y(0)}`;
        for (const [v, f] of c.steps) d += ` H ${x(Math.max(v, 2 ** lo)).toFixed(2)} V ${y(f).toFixed(2)}`;
        d += ` H ${W - right}`;
        svg.append(
          el("svg:path", {
            d,
            class: "pz-curve",
            stroke: colour(c.s),
            "stroke-dasharray": dash(c.s),
            "data-solver": c.s,
          }),
        );
      }
      if (curves.length <= 4) {
        // Direct labels at the right end, nudged apart; the solver legend above stays as well.
        const labels = curves.map((c) => ({ c, y: y(c.solved) })).sort((a, b) => a.y - b.y);
        for (let i = 1; i < labels.length; i += 1) labels[i].y = Math.max(labels[i].y, labels[i - 1].y + 13);
        for (const { c, y: ly } of labels) {
          svg.append(
            el("svg:text", {
              class: "pz-direct",
              x: W - right - 4,
              y: ly - 4,
              "text-anchor": "end",
              text: data.solvers[c.s],
            }),
          );
        }
      }
      const cross = el("svg:line", { class: "pz-cross", y1: y(0), y2: y(1), visibility: "hidden" });
      const hit = el("svg:rect", {
        class: "pz-hit",
        x: left,
        y: top,
        width: W - left - right,
        height: H - top - bottom,
      });
      svg.append(cross, hit);
      hit.addEventListener("pointermove", (event) => {
        const box = svg.getBoundingClientRect();
        const px = ((event.clientX - box.left) / box.width) * W;
        const v = 2 ** (lo + ((px - left) / (W - left - right)) * (hi - lo));
        cross.setAttribute("x1", px);
        cross.setAttribute("x2", px);
        cross.setAttribute("visibility", "visible");
        const rows = curves
          .map((c) => ({ c, f: c.rho(v) }))
          .sort((a, b) => b.f - a.f)
          .map(({ c, f }) => [data.solvers[c.s], formatNumber(f, "percent"), c.s]);
        showTip(event, [[`${title} at ${xFormat(v)}`], ...rows]);
      });
      hit.addEventListener("pointerleave", () => {
        cross.setAttribute("visibility", "hidden");
        hideTip();
      });
      return el("figure", { class: "pz-figure" }, el("figcaption", { text: title }), svg);
    }

    // -- tables --------------------------------------------------------------------------------------------------
    function renderTables(shown, selected) {
      table.replaceChildren(el(sub, { text: "All runs" }), runsTable(shown, selected));
    }

    function simpleTable(headers, rows, n) {
      return el(
        "div",
        { class: "pz-scroll" },
        el(
          "table",
          { class: "pz-table" },
          el(
            "thead",
            {},
            el(
              "tr",
              {},
              headers.map((h, i) => el("th", { class: i ? "pz-num" : null, text: h })),
            ),
          ),
          el(
            "tbody",
            {},
            rows.map((row) =>
              el(
                "tr",
                {},
                row.map((v, i) =>
                  el("td", {
                    class: i ? "pz-num" : null,
                    text: i && n ? `${v} (${formatNumber(v / n, "percent")})` : v,
                  }),
                ),
              ),
            ),
          ),
        ),
      );
    }

    const COLUMNS = [
      { key: "problem", label: "Problem" },
      { key: "start", label: "Start", num: true },
      { key: "solver", label: "Solver" },
      { key: "status", label: "Status" },
      { key: "solved", label: "Solved" },
      { key: "objective", label: "Objective", num: true, kind: "objective" },
      { key: "digits", label: "Digits", num: true, kind: "digits" },
      { key: "fg", label: "n_fun_grad", num: true },
      { key: "f", label: "n_fun", num: true },
      { key: "sys", label: "n_system", num: true },
      { key: "t", label: "Time (s)", num: true, kind: "time" },
      { key: "message", label: "Message" },
    ];

    function runsTable(shown, selected) {
      const keep = new Set(selected);
      const rows = shown
        .flatMap((c) => Array.from(c.runs.values()))
        .filter((r) => keep.has(r.s) && (!state.status || r.status === state.status))
        .map((r) => ({
          ...r,
          problem: data.problems[r.p].label,
          solver: data.solvers[r.s],
          status: STATUS_LABELS[r.status] || r.status,
          solved: r.solved ? "yes" : r.converged ? "no (reported converged)" : "no",
        }));
      const sorted = sortRows(rows, state.sort.key, state.sort.ascending);
      const statuses = Array.from(new Set(data.runs.map((r) => r.status)));
      const status = el(
        "select",
        { onchange: (e) => update({ status: e.target.value }) },
        el("option", { value: "", text: "Any status" }),
        statuses.map((s) => el("option", { value: s, selected: state.status === s, text: STATUS_LABELS[s] || s })),
      );
      const head = el(
        "tr",
        {},
        COLUMNS.map((col) => {
          const active = state.sort.key === col.key;
          return el(
            "th",
            {
              class: col.num ? "pz-num" : null,
              "aria-sort": active ? (state.sort.ascending ? "ascending" : "descending") : "none",
            },
            el("button", {
              type: "button",
              class: "pz-sort",
              text: col.label + (active ? (state.sort.ascending ? " ▲" : " ▼") : ""),
              onclick: () => update({ sort: { key: col.key, ascending: active ? !state.sort.ascending : true } }),
            }),
          );
        }),
      );
      const body = el(
        "tbody",
        {},
        sorted.map((r) =>
          el(
            "tr",
            {},
            COLUMNS.map((col) =>
              el("td", {
                class: (col.num ? "pz-num" : "") + (col.key === "message" ? " pz-message" : "") || null,
                title: col.key === "message" ? r.message : null,
                text: col.kind ? formatNumber(r[col.key], col.kind) : (r[col.key] ?? "—"),
              }),
            ),
          ),
        ),
      );
      return el(
        "div",
        {},
        el(
          "div",
          { class: "pz-controls" },
          el("label", {}, "Status ", status),
          el("span", {
            class: "pz-count",
            text: `${sorted.length} of ${data.runs.length} runs (click a heading to sort)`,
          }),
        ),
        el("div", { class: "pz-scroll pz-tall" }, el("table", { class: "pz-table" }, el("thead", {}, head), body)),
      );
    }

    render();
  }

  function mountAll() {
    document.querySelectorAll(".pz-report").forEach(mount);
  }

  globalThis.PiazziBenchmark = {
    MEASURES,
    indexCases,
    filterCases,
    countingSolvers,
    performanceRatios,
    dataBudgets,
    profile,
    columns,
    cell,
    bestCost,
    profileGroups,
    summary,
    sortRows,
    formatNumber,
    mount,
    mountAll,
  };
  if (typeof document !== "undefined") {
    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", mountAll);
    else mountAll();
  }
})();
