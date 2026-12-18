// The juggle policy: the same graph as policies/juggle.onnx (normalise, clip, tanh MLP, clip, scale), from the
// weights the exporter reads out of that file. Output is in physical units (m, rad), like the ONNX graph's.

export function createPolicy(p) {
  const layers = p.layers.map(({ w, b }) => ({ w, b, out: new Float64Array(b.length) }));
  const clip = (v, lo, hi) => Math.min(Math.max(v, lo), hi);
  return (obs) => {
    let h = Float64Array.from(obs, (v, i) => clip((v - p.obs_mean[i]) * p.obs_inv_std[i], p.obs_lo, p.obs_hi));
    layers.forEach(({ w, b, out }, k) => {
      for (let i = 0; i < b.length; i++) {
        let s = b[i];
        const row = w[i];
        for (let j = 0; j < h.length; j++) s += row[j] * h[j];
        out[i] = k < layers.length - 1 ? Math.tanh(s) : s;
      }
      h = out;
    });
    return Array.from(h, (v, i) => clip(v, p.act_lo, p.act_hi) * p.act_scale[i]);
  };
}
