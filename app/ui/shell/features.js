// Loads UI features. A feature file's default export is one hub, or several:
//   { id, mount, needs?, setup({ host, app }) -> teardown? }
// `mount` names a region (see mounts.js). A feature that cannot load, names a region nobody offers,
// needs a service the app lacks, names (`modules`) a backend module the server does not have, or throws in setup is hidden -- nothing of it reaches the screen.
import { hostFor, offered } from "./mounts.js";

const lacks = (hub, app) => (hub.modules || []).filter((id) => app.hasModule && !app.hasModule(id));

function mountOne(hub, has, app) {
  const host = hostFor(hub.mount);
  if (!host) throw new Error(`no region offers "${hub.mount}" (offered: ${offered().join(", ")})`);
  const lacking = (hub.needs || []).filter((name) => !has(name));
  if (lacking.length) throw new Error(`needs ${lacking.join(", ")}`);
  const gone = lacks(hub, app);              // a button whose backend did not load would only fail when pressed
  if (gone.length) throw new Error(`module ${gone.join(", ")} is not installed`);
  const before = [...host.childNodes];
  const heard = [];                         // what the feature subscribed to, so a failed one can be unsubscribed
  const mine = { ...app, on: (fn) => { const off = app.on(fn); heard.push(off); return off; } };
  let put = [];
  const clear = (nodes) => { nodes.forEach((n) => n.remove()); heard.forEach((off) => off()); };
  try {
    const teardown = hub.setup({ host, app: mine });
    put = [...host.childNodes].filter((n) => !before.includes(n));
    return { id: hub.id, hub, teardown, remove: () => { try { if (typeof teardown === "function") teardown(); } finally { clear(put); } } };
  } catch (err) {                           // whatever it put on the page and listened to goes with it
    clear([...host.childNodes].filter((n) => !before.includes(n)));
    throw err;
  }
}

// `app` is what the core offers features (project, ...). A feature names what it needs; a missing one hides it.
export async function loadFeatures(paths, { load = (path) => import(path), app = {}, has = (name) => name in app, onProgress = () => {} } = {}) {
  const mounted = [], hidden = [];
  const hide = (id, err) => { hidden.push({ id, why: err.message }); console.warn(`[FunUI] ${id} hidden: ${err.message}`); };
  for (const [i, path] of paths.entries()) {
    try { onProgress({ n: i + 1, of: paths.length, path }); } catch (err) { console.warn(err); }      // a broken progress display must not stop loading
    let hubs;
    try { hubs = [].concat((await load(path)).default); } catch (err) { hide(path, err); continue; }
    for (const hub of hubs) {
      try { mounted.push(mountOne(hub, has, app)); } catch (err) { hide(hub?.id || path, err); }
    }
  }
  /** The module list came after the page was built: a feature whose module is absent goes, and everything else stays as it is. */
  const recheck = () => {
    for (const m of mounted.filter((x) => lacks(x.hub, app).length)) {
      mounted.splice(mounted.indexOf(m), 1);
      try { m.remove(); } catch (err) { console.warn(err); }
      hide(m.id, new Error(`module ${lacks(m.hub, app).join(", ")} is not installed`));
    }
  };
  return { mounted, hidden, recheck };
}
