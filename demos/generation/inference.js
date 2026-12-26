// Run the second model off the UI thread. The only inputs are a local
// JSON export and data already visible in the experiment.
import { generate, validateModel } from "./learned.js";
let model;
self.onmessage = async ({ data }) => {
  try {
    if (data.file) {
      if (data.file.size > 32000000) throw Error("The export exceeds the supported size.");
      const m = validateModel(JSON.parse(await data.file.text()));
      if (
        m.training?.data?.graph_sha256 !== data.graph ||
        JSON.stringify(m.types) !== JSON.stringify(data.types)
      )
        throw Error("This export belongs to a different graph or relation vocabulary.");
      model = m;
      postMessage({ loaded: true, loops: m.config.loops, parameters: m.parameters });
      return;
    }
    const { subject, edges, options, revision } = data;
    const result = generate(model, subject, edges, options);
    postMessage({
      revision,
      text: result.text,
      plans: result.steps
        .filter((s) => s.kind === "plan")
        .map((s) => ({
          slot: s.slot,
          probability: s.probability,
          type: edges[s.slot - 1].type,
        })),
    });
  } catch {
    postMessage({
      error: "Could not read the model. Select a compatible JSON export trained on this graph.",
    });
  }
};
