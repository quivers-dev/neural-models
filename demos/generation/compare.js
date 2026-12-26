const $ = (id) => document.getElementById(id);

export function comparison(model) {
  const file = $("model-file"),
    status = $("import-status"),
    depth = $("other-depth");
  let worker,
    ready = false,
    latest,
    revision = 0;
  function clear() {
    worker?.terminate();
    worker = undefined;
    ready = false;
    status.textContent = "";
    $("import-controls").hidden = true;
    $("other-sentence").textContent = "";
    $("other-plan").textContent = "";
  }
  function predict() {
    if (!ready || !latest) return;
    $("other-sentence").textContent = "Generating…";
    $("other-plan").textContent = "";
    worker.postMessage({
      ...latest,
      revision: ++revision,
      options: { ...latest.options, loops: Number(depth.value) },
    });
  }
  depth.onchange = predict;
  $("forget").onclick = () => {
    clear();
    file.value = "";
  };
  file.onchange = () => {
    const input = file.files[0];
    if (!input) return;
    clear();
    const fail = (message) => {
      clear();
      file.value = "";
      status.textContent = message;
    };
    status.textContent = "Reading weights…";
    worker = new Worker(new URL("inference.js", import.meta.url), { type: "module" });
    worker.onerror = () => fail("The browser could not start the second decoder.");
    worker.onmessage = ({ data }) => {
      if (data.error) return fail(data.error);
      if (data.loaded) {
        status.textContent =
          input.name + " · " + data.parameters.toLocaleString("en") + " parameters";
        depth.replaceChildren(
          ...Array.from({ length: data.loops }, (_, i) => new Option(i + 1, i + 1)),
        );
        depth.value = data.loops;
        $("import-controls").hidden = false;
        ready = true;
        predict();
      } else if (data.revision === revision) {
        $("other-sentence").textContent = data.text || "No evidence available.";
        $("other-plan").textContent = data.plans
          .map(
            ({ type, slot, probability }) =>
              "Edge " + slot + " · " + type + " (" + (100 * probability).toFixed(1) + "%)",
          )
          .join(", ");
      }
    };
    worker.postMessage({
      file: input,
      graph: model.training.data.graph_sha256,
      types: model.types,
    });
  };
  document.querySelector('a[href="#local-model"]').onclick = () => {
    $("local-model").open = true;
  };
  return (subject, edges, options) => {
    latest = { subject, edges, options };
    predict();
  };
}
