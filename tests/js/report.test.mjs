// Tests of the computations of the interactive benchmark report (src/piazzi/benchmark/_assets/report.js).
// Run with `node --test tests/js/`; tests/test_benchmark_report_js.py runs them under pytest when node is installed.
import assert from "node:assert/strict";
import { test } from "node:test";

await import("../../src/piazzi/benchmark/_assets/report.js");
const B = globalThis.PiazziBenchmark;

function run(
  p,
  s,
  start,
  { solved = true, converged = solved, status, fg = 0, f = 0, sys = 0, t = 0.1, nvar, sw } = {},
) {
  const shown = status ?? (converged ? "converged" : "max_iter");
  return { p, s, start, status: shown, solved, converged, fg, f, sys, t, nvar, sw };
}

const data = {
  solvers: ["lm", "gn", "lbfgs"],
  problems: [
    { label: "mgh.pb1", group: "mgh", nvar: 2 },
    { label: "mgh.pb10", group: "mgh", nvar: 3 },
    { label: "mgh.pb4:bounded", group: "mgh:bounded", nvar: 1 },
  ],
  runs: [
    run(0, 0, 0, { sys: 4 }),
    run(0, 1, 0, { sys: 8 }),
    run(0, 2, 0, { fg: 30 }),
    run(1, 0, 0, { sys: 10 }),
    run(1, 1, 0, { solved: false, converged: true, sys: 3 }), // reported converged at a wrong point
    run(1, 2, 0, { solved: false, fg: 500 }),
    run(2, 0, 0, { status: "unsupported", solved: false }),
    run(2, 1, 0, { status: "unsupported", solved: false }),
    run(2, 2, 0, { fg: 12 }),
  ],
};
const cases = B.indexCases(data);

test("cases are (problem, start) pairs with one run per solver", () => {
  assert.equal(cases.length, 3);
  assert.deepEqual(
    cases.map((c) => [c.p, c.start, c.runs.size]),
    [
      [0, 0, 3],
      [1, 0, 3],
      [2, 0, 3],
    ],
  );
});

test("the problem filter takes a group, a text, and a whole label when exact", () => {
  assert.equal(B.filterCases(cases, data, { group: "mgh:bounded" }).length, 1);
  assert.equal(B.filterCases(cases, data, { text: "MGH.PB1" }).length, 2); // pb1 and pb10
  assert.equal(B.filterCases(cases, data, { text: "mgh.pb1", exact: true }).length, 1);
});

test("the default cost weighs the evaluations as piazzi's evaluation_cost does: 1, 2 and 1 + n", () => {
  assert.equal(B.MEASURES.cost.get(run(0, 0, 0, { f: 3, fg: 2, sys: 1, nvar: 2 })), 3 + 2 * 2 + (2 + 1) * 1);
  assert.equal(cases[0].runs.get(0).nvar, 2); // indexCases gives each run the variables of its problem
  // The runner records what one system evaluation costs (sw): residual blocks cost far less than 1 + n.
  assert.equal(B.MEASURES.cost.get(run(0, 0, 0, { sys: 10, nvar: 5000, sw: 13 })), 10 * 13);
});

test("a solver that never counts the measure is left out of its profile", () => {
  assert.deepEqual(B.countingSolvers(cases, [0, 1, 2], "n_fun_grad"), [2]);
  assert.deepEqual(B.countingSolvers(cases, [0, 1, 2], "n_system"), [0, 1]);
  assert.deepEqual(B.countingSolvers(cases, [0, 1, 2], "cost"), [0, 1, 2]);
});

test("performance ratios follow Dolan and Moré: cost over the best cost, Infinity for a failure", () => {
  const ratios = B.performanceRatios(B.profileGroups(cases, [0, 1, 2])[0].cases, [0, 1, 2], "cost");
  assert.deepEqual(ratios, [
    [1, 2, 5], // costs 12, 24 and 60: four and eight systems of 1 + 2, thirty gradients of 2
    [1, Infinity, Infinity], // gn reported converged without solving: a failure, as is lbfgs on its budget
  ]);
});

test("a case that no solver solved keeps every ratio infinite", () => {
  const unsolved = { p: 0, start: 1, runs: new Map([[0, run(0, 0, 1, { solved: false, sys: 3 })]]) };
  assert.deepEqual(B.performanceRatios([unsolved], [0], "cost"), [[Infinity]]);
});

test("data profile budgets are in simplex gradients, cost / (n + 1)", () => {
  const budgets = B.dataBudgets(B.profileGroups(cases, [0, 1, 2])[0].cases, [0, 1, 2], "cost", data);
  assert.deepEqual(budgets[0], [12 / 3, 24 / 3, 60 / 3]);
  assert.deepEqual(budgets[1], [40 / 4, Infinity, Infinity]);
});

test("a profile is a step function over the distinct values, out of all the cases", () => {
  const p = B.profile([1, 1, 2, Infinity]);
  assert.deepEqual(p.steps, [
    [1, 0.5],
    [2, 0.75],
  ]);
  assert.equal(p.rho(1), 0.5);
  assert.equal(p.rho(1.999), 0.5);
  assert.equal(p.rho(2), 0.75);
  assert.equal(p.rho(1e9), 0.75); // a failure never counts
  assert.equal(p.solved, 0.75);
  assert.equal(B.profile([]).rho(1), 0);
});

test("the matrix shades a solved run by its ratio to the cheapest and marks every failure apart", () => {
  const [first, second, third] = cases;
  const best = B.bestCost(first, [0, 1, 2], "cost");
  assert.equal(best, 12);
  assert.deepEqual(B.cell(first.runs.get(0), best, "cost"), { kind: "solved", bin: 0, ratio: 1 });
  assert.deepEqual(B.cell(first.runs.get(1), best, "cost"), { kind: "solved", bin: 1, ratio: 2 });
  assert.equal(B.cell(first.runs.get(2), best, "cost").bin, 3); // 5x is within 8x
  assert.equal(B.cell(run(0, 0, 0, { sys: 400, nvar: 2 }), best, "cost").bin, 4);
  assert.equal(B.cell(second.runs.get(1), 10, "cost").kind, "false");
  assert.equal(B.cell(second.runs.get(2), 10, "cost").kind, "unsolved");
  assert.equal(B.cell(third.runs.get(0), 12, "cost").kind, "none");
  assert.equal(B.cell(undefined, 12, "cost").kind, "none");
  assert.equal(
    B.cell(run(0, 0, 0, { status: "exception", solved: false, converged: false }), 4, "cost").kind,
    "failed",
  );
  // A solved run that counts nothing of the measure has no shade of ratio.
  assert.deepEqual(B.cell(first.runs.get(0), 30, "n_fun_grad"), { kind: "solved", bin: null, ratio: null });
});

test("profile groups split the cases by the solvers that ran them, largest first", () => {
  // lm and gn do not take bounds: the bounded problem is lbfgs's alone, so it leaves the profiles.
  assert.deepEqual(
    B.profileGroups(cases, [0, 1, 2]).map((g) => [g.solvers, g.cases.map((c) => c.p)]),
    [
      [
        [0, 1, 2],
        [0, 1],
      ],
    ],
  );
  // With a second bounded solver, the bounded problem makes a group of its own.
  const withBounds = B.indexCases({ ...data, solvers: [...data.solvers, "trf"], runs: [...data.runs, run(2, 3, 0)] });
  assert.deepEqual(
    B.profileGroups(withBounds, [0, 1, 2, 3]).map((g) => [g.solvers, g.cases.length]),
    [
      [[0, 1, 2], 2],
      [[2, 3], 1],
    ],
  );
  // One solver alone: its cases are a group of one, as nothing else is selected.
  assert.deepEqual(
    B.profileGroups(cases, [2]).map((g) => [g.solvers, g.cases.length]),
    [[[2], 3]],
  );
  assert.deepEqual(B.profileGroups(cases, []), []);
});

test("the summary counts solved, cheapest, within 2x and 4x, and false convergence", () => {
  const rows = B.summary(B.profileGroups(cases, [0, 1, 2])[0].cases, [0, 1, 2], "cost");
  assert.deepEqual(
    rows.map((r) => [r.solver, r.solved, r.fastest, r.within2, r.within4, r.falseConvergence]),
    [
      [0, 2, 2, 2, 2, 0],
      [1, 1, 0, 1, 1, 1],
      [2, 1, 0, 0, 0, 0],
    ],
  );
});

test("sorting is stable, numeric in strings, and puts missing values last both ways", () => {
  const rows = [{ k: "mgh.pb10" }, { k: "mgh.pb2" }, { k: null }, { k: "mgh.pb1" }];
  assert.deepEqual(
    B.sortRows(rows, "k", true).map((r) => r.k),
    ["mgh.pb1", "mgh.pb2", "mgh.pb10", null],
  );
  assert.deepEqual(
    B.sortRows(rows, "k", false).map((r) => r.k),
    ["mgh.pb10", "mgh.pb2", "mgh.pb1", null],
  );
  const numbers = [
    { v: 2, i: 0 },
    { v: 1, i: 1 },
    { v: 2, i: 2 },
  ];
  assert.deepEqual(
    B.sortRows(numbers, "v", true).map((r) => r.i),
    [1, 0, 2],
  );
});

test("numbers are short in the tables", () => {
  assert.equal(B.formatNumber(300, "digits"), "≥12");
  assert.equal(B.formatNumber(5.43, "digits"), "5.4");
  assert.equal(B.formatNumber(2.914e-5, "objective"), "2.914e-5");
  assert.equal(B.formatNumber(1.0714285714, "objective"), "1.071");
  assert.equal(B.formatNumber(0, "objective"), "0");
  assert.equal(B.formatNumber(0.0397988, "time"), "0.0398");
  assert.equal(B.formatNumber(null, "time"), "—");
  assert.equal(B.formatNumber(2, "ratio"), "2×");
  assert.equal(B.formatNumber(0.5, "percent"), "50%");
  // The budgets of a data profile: its ticks are powers of two, and were rounded to 4,100 and 16,400.
  assert.equal(B.formatNumber(4096, "budget"), "4,096");
  assert.equal(B.formatNumber(16384, "budget"), "16,384");
  assert.equal(B.formatNumber(0.25, "budget"), "0.25");
  assert.equal(B.formatNumber(4100.37, "budget"), "4,100");
  assert.equal(B.formatNumber(12.3456, "budget"), "12.3");
});
