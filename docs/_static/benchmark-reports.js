const reports = document.querySelector("[data-benchmark-reports]");
if (reports) {
  const version = reports.querySelector("[data-benchmark-version]");
  const runner = reports.querySelector("[data-benchmark-runner]");
  const panels = Array.from(reports.querySelectorAll(":scope > [data-version][data-runner]"));
  const setOptions = (select, labels) => {
    select.replaceChildren(...Array.from(new Set(labels), (label) => new Option(label, label)));
  };
  const showReport = () => {
    for (const panel of panels) {
      panel.hidden = panel.dataset.version !== version.value || panel.dataset.runner !== runner.value;
    }
  };
  const updateRunners = () => {
    const selected = panels.filter((panel) => panel.dataset.version === version.value);
    setOptions(
      runner,
      selected.map((panel) => panel.dataset.runner),
    );
    showReport();
  };
  setOptions(
    version,
    panels.map((panel) => panel.dataset.version),
  );
  version.addEventListener("change", updateRunners);
  runner.addEventListener("change", showReport);
  updateRunners();
  reports.querySelector("[data-benchmark-selectors]").hidden = false;
}
