// Portable evaluation of the checked constant projections in influence.step.
// A decoder pass reads the entire continuous state. Argmax is for display only.
function traceAttention(params, edges, visible, start, passes) {
  const n = params.query.length;
  let state = Array.from({ length: n }, (_, i) => Number(i === start));
  const result = [];
  const factNorm = 1 / Math.sqrt(2 / (2 * n) + 1e-6);
  for (let pass = 0; pass < passes; pass++) {
    const norm =
      1 / Math.sqrt(state.reduce((sum, x) => sum + x * x, 0) / (2 * n) + 1e-6);
    const query = state.map(
      (_, j) =>
        state.reduce((sum, x, i) => sum + x * params.query[i][j], 0) * norm,
    );
    const scores = edges.map(([s], i) =>
      visible[i]
        ? (params.key[s].reduce((sum, x, j) => sum + x * query[j], 0) *
            factNorm) /
          Math.sqrt(n)
        : -Infinity,
    );
    const max = Math.max(...scores);
    const exp = scores.map((x) => (x === -Infinity ? 0 : Math.exp(x - max)));
    const sum = exp.reduce((x, y) => x + y, 0);
    const weights = exp.map((x) => (sum ? x / sum : 0));
    const next = state.slice();
    edges.forEach(([s, t], i) => {
      next[s] -= weights[i];
      next[t] += weights[i];
    });
    state = next;
    result.push({
      weights,
      state,
      prediction: state.indexOf(Math.max(...state)),
    });
  }
  return result;
}

// Score a page by reading out the target after each successive shared block.
// The policy receives the decoder's projections, never the checked routes.
function policy(model, visible, step) {
  const { edges, nodes } = model.facts;
  const traces = nodes.map((_, i) =>
    traceAttention(model.frames[step], edges, visible, i, 5),
  );
  const scores = traces.map((trace) =>
    trace.reduce((sum, f, i) => sum + f.state[7] * model.coefficients[i], 0),
  );
  const probabilities = edges.map(([s, t], i) => {
    if (!visible[i]) return 0;
    const options = edges.filter(([a], j) => visible[j] && a === s);
    const max = Math.max(...options.map(([, b]) => scores[b]));
    return (
      Math.exp(scores[t] - max) /
      options.reduce((sum, [, b]) => sum + Math.exp(scores[b] - max), 0)
    );
  });
  return { traces, scores, probabilities };
}
if (typeof module !== "undefined") module.exports = { traceAttention, policy };
