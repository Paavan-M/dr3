// Shared by the scroll story (intro.js) and the viewer (app.js)
export const clamp = (v) => Math.min(Math.max(v, 0), 1);
export const smooth = (t) => t * t * (3 - 2 * t);

async function get(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: ${res.status}`);
  return res;
}
export const getJSON = async (url) => (await get(url)).json();

// Every view has the same number of points in the same order, so any view can flow into any other
export async function fetchPoints(flight, kind) {
  const data = await (await get(`api/points/${encodeURIComponent(flight)}/${kind}`)).arrayBuffer();
  const n = (data.byteLength - 4) / 15;     // real count, then 3 floats + 3 colour bytes per point
  return { count: new Uint32Array(data, 0, 1)[0], xyz: new Float32Array(data, 4, n * 3), rgb: new Uint8Array(data, 4 + n * 12, n * 3) };
}

// Middle and size of a cloud, ignoring a few stray points
export function extent(xyz) {
  const middle = [0, 1, 2].map((a) => {
    const values = xyz.filter((_, i) => i % 3 === a).sort();
    return (values[Math.floor(values.length * 0.02)] + values[Math.floor(values.length * 0.98)]) / 2;
  });
  const reach = new Float32Array(xyz.length / 3);
  for (let i = 0; i < reach.length; i++) reach[i] = Math.hypot(...middle.map((m, a) => xyz[i * 3 + a] - m));
  return { middle, radius: reach.sort()[Math.floor(reach.length * 0.95)] };
}
