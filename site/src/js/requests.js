// Links made before the model selector had no version. Keep those seeds on their original sampler.
export function modelFromQuery(query) {
  const model = query.get("model");
  if (model === "3" || model === "4") return model;
  const type = query.get("type");
  if (type === "coastal" || type === "plateau") return "4";
  return query.has("seed") || ["ridges", "mesas", "islands"].includes(type) ? "3" : "4";
}

export function mapURL(page, model, req, properties) {
  const url = new URL(page);
  const query = new URLSearchParams({ model, type: req.type, seed: req.seed, steps: req.steps });
  for (const { key, q } of properties) if (key in req.props) query.set(q, req.props[key]);
  url.search = query.toString();
  url.hash = "generate";
  return url.href;
}

export function sliderRange(meta, type, key) {
  const [lo, mid, hi] = meta.ranges[type][key];
  // One tick is half a percentage point on Earth, so e.g. 50% means exactly 2,048 cells.
  if (meta.name === "Talus-4" && key === "water_fraction") return [0, mid, 1];
  return [lo, mid, hi - lo > 1e-4 ? hi : lo + 0.01];
}
