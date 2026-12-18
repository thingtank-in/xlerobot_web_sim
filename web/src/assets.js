// Loading the exported assets (web/public/demo/, written by `uv run xlerobot-web-export`). `read(name, gz)` returns
// an ArrayBuffer: fetch in the browser, the file system in Node (scripts/test.mjs).

export function browserReader(base = 'demo/') {
  return async (name, gz = false) => {
    const res = await fetch(new URL(base + name, document.baseURI));
    if (!res.ok) throw new Error(`${name}: HTTP ${res.status}`);
    if (!gz) return res.arrayBuffer();
    return new Response(res.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
  };
}

const json = (buf) => JSON.parse(new TextDecoder().decode(buf));

export async function loadPhysics(mujoco, read) {
  const [mjb, config, policy] = await Promise.all([read('physics.mjb.gzbin', true), read('config.json'), read('policy.json')]);
  const path = '/physics.mjb';
  mujoco.FS.writeFile(path, new Uint8Array(mjb));
  const vfs = new mujoco.MjVFS();
  try {
    const model = mujoco.MjModel.from_binary_path(path, vfs);
    return { model, config: json(config), policy: json(policy) };
  } finally {
    vfs.delete();
    mujoco.FS.unlink(path);
  }
}

export async function loadVisuals(read) {
  const [info, blob] = await Promise.all([read('visuals.json'), read('visuals.gzbin', true)]);
  const v = json(info);
  return { ...v, verts: new Float32Array(blob, 0, v.nvert * 3), faces: new Uint32Array(blob, v.nvert * 12, v.nface * 3) };
}
