// three.js view of the MuJoCo state: the full model's visual meshes placed by the physics model's body poses, the
// balls, the tracker's estimates, and the robot's own cameras (head, wrists) as insets.

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';

const HOME_VIEW = { pos: [1.35, -1.05, 1.45], target: [0.22, 0, 0.98] };

function geometry(vis, m) {
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(vis.verts.subarray(m.vert * 3, (m.vert + m.nvert) * 3), 3));
  g.setIndex(new THREE.BufferAttribute(vis.faces.subarray(m.face * 3, (m.face + m.nface) * 3), 1));
  g.computeVertexNormals();
  return g;
}

/** A three.js camera placed like a MuJoCo camera (both look along their -z with +y up). */
function placeCamera(cam, data, id) {
  const p = data.cam_xpos, r = data.cam_xmat, i = id * 3, k = id * 9;
  cam.matrixAutoUpdate = false;
  cam.matrix.set(r[k], r[k + 1], r[k + 2], p[i], r[k + 3], r[k + 4], r[k + 5], p[i + 1], r[k + 6], r[k + 7], r[k + 8], p[i + 2], 0, 0, 0, 1);
  cam.matrixWorldNeedsUpdate = true;
  cam.updateMatrixWorld(true);
}

export function createView(container, { mujoco, model, config, visuals }) {
  const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.setScissorTest(true);
  container.append(renderer.domElement);

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0xeeeae2);
  const pmrem = new THREE.PMREMGenerator(renderer);
  scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
  scene.environmentIntensity = 0.35;
  pmrem.dispose();
  scene.add(new THREE.HemisphereLight(0xffffff, 0x9a9384, 1.2));
  const key = new THREE.DirectionalLight(0xfff3e0, 2.2);
  key.position.set(1.2, -1.0, 3.0);
  key.target.position.set(0.1, 0, 0.8);
  key.castShadow = true;
  key.shadow.mapSize.set(2048, 2048);
  Object.assign(key.shadow.camera, { left: -1, right: 1, top: 1, bottom: -1, near: 0.5, far: 6 });
  key.shadow.bias = -0.0003;
  scene.add(key, key.target);

  const floor = new THREE.Mesh(new THREE.PlaneGeometry(20, 20), new THREE.MeshStandardMaterial({ color: 0xe2ddd2, roughness: 0.95 }));
  floor.receiveShadow = true;
  scene.add(floor);
  const grid = new THREE.GridHelper(10, 100, 0xbdb5a3, 0xd2cbbb);
  grid.rotation.x = Math.PI / 2;
  grid.position.z = 0.001;
  scene.add(grid);

  // Visual meshes, one group per body, posed from the physics model every frame.
  const geoms = visuals.meshes.map((m) => geometry(visuals, m));
  const bodies = new Map();
  for (const g of visuals.geoms) {
    const id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY.value, g.body);
    if (!bodies.has(id)) {
      const grp = new THREE.Group();
      grp.matrixAutoUpdate = false;
      scene.add(grp);
      bodies.set(id, grp);
    }
    const [r, gr, b, a] = g.rgba;
    const mat = new THREE.MeshStandardMaterial({ color: new THREE.Color(r, gr, b), roughness: 0.6, metalness: 0.05,
      transparent: a < 1, opacity: a });
    const mesh = new THREE.Mesh(geoms[g.mesh], mat);
    mesh.position.set(...g.pos);
    mesh.quaternion.set(g.quat[1], g.quat[2], g.quat[3], g.quat[0]);
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    bodies.get(id).add(mesh);
  }

  const R = config.ball_radius;
  const ballGeo = new THREE.SphereGeometry(R, 32, 16);
  const balls = {}, ghosts = {};
  for (const a of Object.keys(config.arms)) {
    balls[a] = new THREE.Mesh(ballGeo, new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.35 }));
    balls[a].castShadow = true;
    ghosts[a] = new THREE.Mesh(ballGeo, new THREE.MeshBasicMaterial({ color: 0xff7a1a, transparent: true, opacity: 0.45, depthWrite: false }));
    scene.add(balls[a], ghosts[a]);
  }

  const camera = new THREE.PerspectiveCamera(38, 1, 0.02, 30);
  camera.up.set(0, 0, 1);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.1;
  controls.minDistance = 0.3;
  controls.maxDistance = 5;
  const home = () => {
    camera.position.set(...HOME_VIEW.pos);
    controls.target.set(...HOME_VIEW.target);
    controls.update();
  };
  home();

  const robotCams = Object.fromEntries(['head', 'left_wrist', 'right_wrist'].map((name) => {
    const c = config.cameras[name];
    return [name, { id: c.id, aspect: c.resolution[0] / c.resolution[1], cam: new THREE.PerspectiveCamera(c.fovy, c.resolution[0] / c.resolution[1], 0.01, 20) }];
  }));

  const insets = [];
  function setInsets(list) {
    insets.length = 0;
    insets.push(...list);
  }

  function resize() {
    const w = container.clientWidth, h = container.clientHeight;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  }
  new ResizeObserver(resize).observe(container);
  resize();

  const m4 = new THREE.Matrix4(), q = new THREE.Quaternion(), p = new THREE.Vector3(), one = new THREE.Vector3(1, 1, 1);

  function sync(sim, showGhosts) {
    const d = sim.data;
    for (const [id, grp] of bodies) {
      p.set(d.xpos[id * 3], d.xpos[id * 3 + 1], d.xpos[id * 3 + 2]);
      q.set(d.xquat[id * 4 + 1], d.xquat[id * 4 + 2], d.xquat[id * 4 + 3], d.xquat[id * 4]);
      grp.matrix.copy(m4.compose(p, q, one));
      grp.matrixWorldNeedsUpdate = true;
    }
    for (const a of sim.arms) {
      balls[a].position.set(...sim.ballState(a)[0]);
      const tr = sim.trackers[a];
      ghosts[a].visible = showGhosts && !!tr;
      if (tr) ghosts[a].position.set(...tr.pos);
    }
    for (const { name } of insets) placeCamera(robotCams[name].cam, d, robotCams[name].id);
  }

  function render() {
    controls.update();
    const w = container.clientWidth, h = container.clientHeight;
    renderer.setViewport(0, 0, w, h);
    renderer.setScissor(0, 0, w, h);
    renderer.render(scene, camera);
    // Insets: bottom-left, side by side, each at its camera's aspect ratio.
    const ih = Math.round(Math.min(h * 0.24, 200));
    let x = 12;
    for (const inset of insets) {
      const rc = robotCams[inset.name];
      const iw = Math.round(ih * rc.aspect);
      renderer.setViewport(x, 12, iw, ih);
      renderer.setScissor(x, 12, iw, ih);
      renderer.render(scene, rc.cam);
      inset.rect = { x, y: h - 12 - ih, w: iw, h: ih };
      x += iw + 10;
    }
  }

  /** The world point under a click on the horizontal plane z, or null. */
  const ray = new THREE.Raycaster(), ndc = new THREE.Vector2();
  function pick(event, z) {
    const r = renderer.domElement.getBoundingClientRect();
    ndc.set(((event.clientX - r.left) / r.width) * 2 - 1, -((event.clientY - r.top) / r.height) * 2 + 1);
    ray.setFromCamera(ndc, camera);
    const t = (z - ray.ray.origin.z) / ray.ray.direction.z;
    if (!(t > 0)) return null;
    return ray.ray.at(t, new THREE.Vector3()).toArray();
  }

  return { renderer, sync, render, home, pick, setInsets, insets, canvas: renderer.domElement };
}
