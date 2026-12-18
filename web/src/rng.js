// A small seeded generator (mulberry32) with the draws the sim needs. Not numpy's: episodes match the Python env in
// distribution, not draw for draw.

export function createRng(seed = 1) {
  let s = seed >>> 0;
  const next = () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  let spare = null;
  return {
    uniform: (lo = 0, hi = 1) => lo + (hi - lo) * next(),
    integers: (lo, hiExclusive) => lo + Math.floor(next() * (hiExclusive - lo)),
    normal(mu = 0, sd = 1) {
      if (spare !== null) {
        const v = spare;
        spare = null;
        return mu + sd * v;
      }
      let u = 0;
      while (u === 0) u = next();
      const r = Math.sqrt(-2 * Math.log(u)), th = 2 * Math.PI * next();
      spare = r * Math.sin(th);
      return mu + sd * r * Math.cos(th);
    },
  };
}
