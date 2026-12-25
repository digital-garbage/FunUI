// Backend: where generation runs. FunUI finds one on its own when it opens (running on this computer, installed
// here, or the last remote one); this section shows which, and connects another over SSH or by the link a backend
// prints. Projects, media and shortcuts always stay on this computer; only the work of generating goes there.
import { composer as c } from "../../composer/composer.js";
import { forgetSystem } from "./about.js";
import { parseAddress } from "./remote_address.js";
import { loadState } from "../../shell/load_state.js";

const WHERE = { running: "a backend already running on this computer", started: "the backend installed on this computer",
  remote: "a remote backend" };

export const remote = (app) => function mount() {
  const api = app.api;
  const body = c.region.stack({ gap: "sm", label: "Backend" });
  body.set([loadState("Checking the backend connection…")]);
  let form = null, pending = null;           // pending: {remote, fingerprints} while a new SSH host waits to be trusted

  const field = (label, props, hint) => {
    const input = c.input.md({ label, ...props });
    return { input, row: c.settingsRow.default({ label, hint, control: input }) };
  };

  const room = (n) => (n < 2 ** 30 ? `${Math.round(n / 2 ** 20)} MB` : `${(n / 2 ** 30).toFixed(1)} GB`);
  /** What the backend keeps of results and uploads, with the button that empties it. A backend that cannot say shows no row. */
  function kept() {
    const clean = c.button.sm({ label: "Clean", disabled: true, onClick: async () => {
      if (!await c.modal.dialogue({ title: "Clean the backend's files?", message: "Deletes every result and every picture and clip kept on the backend. What FunUI has on this computer stays: a picture or clip a later run needs is sent again.", tone: "danger", confirmLabel: "Clean" }).result) return;
      clean.setDisabled(true);
      try { const r = await api.cleanBackendStorage(); show(r); c.toast.good({ text: `Freed ${room(r.freed)} on the backend.` }); }
      catch (err) { clean.setDisabled(false); c.toast.warn({ text: `Not cleaned: ${err.message}` }); }
    } });
    const total = c.hint.busy({ text: "Counting…" });
    const row = c.settingsRow.default({ label: "Files on the backend", hint: "The results made there, and the pictures and clips sent to it. Update and clean, Restart and clean and Stop backend delete the results this computer has already. The rest stays until you press Clean.", control: c.toolbar.default({ items: [total], trailing: [clean] }) });
    const show = (r) => { total.setText(r.files ? room(r.bytes) : "Empty"); clean.setDisabled(!r.files); };
    Promise.resolve().then(() => api.backendStorage()).then(show, () => { row.node.hidden = true; });
    return row;
  }

  let looks = 0;
  function draw(s, message = "", failed = false) {
    if (["reconnecting", "searching"].includes(s.phase)) follow(s); else looks += 1;
    const head = s.phase === "connected"
      ? c.hint.default({ text: `Connected to ${WHERE[s.how] || "a backend"}${s.where ? ` (${s.where})` : ""}.` })
      : s.phase === "searching" ? c.hint.busy({ text: "Looking for a backend…" })
      : s.phase === "reconnecting" ? c.hint.busy({ text: "Reconnecting to the last backend…" })
      : c.hint.default({ text: "No backend is connected. Generating needs one; everything else works without it." });
    const tried = (s.tried || []).map((t) => c.hint.default({ text: `· ${t}` }));
    if (s.phase === "connected") {            // a backend is connected: nothing to fill in, only the way to let it go
      body.set([head, ...tried, ...(message ? [c.hint.default({ text: message })] : []),
        c.inset.group({ rows: [
          ...(app.installs?.openBackendSetup ? [c.inset.link({ label: "Check backend…", onClick: () => app.installs.openBackendSetup() })] : []),
          kept(),
          c.inset.link({ label: "Disconnect", chevron: false, onClick: async () => { try { if (app.say) app.say("backend.left"); const s = await api.backendDisconnect(); forgetSystem(); draw(s); } catch (err) { c.toast.warn({ text: `Could not disconnect: ${err.message}` }); } } }),
        ] })]);
      watch(s);
      return;
    }
    const address = field("SSH address", { value: form ? form.address.input.value : "", placeholder: "root@host -p 22 or the ssh line" },
      "The whole ssh line your provider shows works. The backend must be started there.");
    const key = field("Key file", { value: form ? form.key.input.value : "", placeholder: "~/.ssh/id_ed25519" }, "Leave empty for your default keys. A key with a passphrase has to be unlocked first: type ssh-add and its path in a terminal.");
    const link = field("Or a link", { value: form ? form.link.input.value : "", placeholder: "https://…/fun/?key=…" }, "The link a backend prints when it starts.");
    form = { address, key, link };
    const trust = pending ? [
      c.hint.default({ text: `Its fingerprints: ${pending.fingerprints.map((f) => `${f.kind} ${f.fingerprint}`).join("; ")}` }),
      c.button.sm({ label: "They match: connect", tone: "danger", onClick: () => connect(pending.fingerprints.map((f) => f.fingerprint)) }),
    ] : [];
    body.set([
      head, ...tried,
      c.inset.group({ label: "Connect over SSH or a link", rows: [address.row, key.row, link.row] }),
      ...(message ? [(failed ? c.banner.warn : c.hint.default)({ text: message })] : []),
      ...trust,
      c.inset.group({ rows: [
        c.inset.link({ label: "Connect", chevron: false, onClick: () => connect() }),
        c.inset.link({ label: "Look again on this computer", chevron: false, onClick: async () => { body.set([c.hint.busy({ text: "Looking for a backend…" })]); try { draw(await api.backendSearch()); } catch (err) { draw(s, `Could not look: ${err.message}`, true); } } }),
        ...(s.last ? [c.inset.link({ label: `Reconnect to ${s.last}`, chevron: false, onClick: reconnect })] : []),
        ...(s.remembered || s.last ? [c.inset.link({ label: "Forget the last connection", chevron: false, onClick: async () => { try { draw(await api.backendForget(), "Forgotten: nothing will try that backend again."); } catch (err) { c.toast.warn({ text: `Could not forget it: ${err.message}` }); } } })] : []),
      ] }),
      ...(s.remembered ? [c.hint.default({ text: `The last remote backend, ${s.remembered}, is tried again at every start.` })] : []),
    ]);
  }

  // While connected, the backend may still be moving to this app's branch: its notes arrive a little later, so the line is looked at again.
  function watch(s) {
    const before = JSON.stringify(s.tried || []);
    const timer = setTimeout(async () => {
      try {
        if (body.node && !body.node.isConnected) return;          // the page was left
        const now = await api.backend();
        if (now.phase === "connected" && JSON.stringify(now.tried || []) !== before) draw(now);
        else if (now.phase === "connected") watch(now);
        else { forgetSystem(); draw(now); }
      } catch (_err) { /* the page was closed or the app is restarting: nothing to redraw */ }
    }, 5000);
    if (timer && typeof timer.unref === "function") timer.unref();
  }

  // While a backend is looked for the page follows how it ends: found, given up, or cancelled in the window that counts the tries.
  function follow(s) {
    const mine = ++looks, timer = setTimeout(async () => {
      if (mine !== looks || (body.node && !body.node.isConnected)) return;
      const now = await api.backend().catch(() => s);
      if (mine !== looks) return;
      if (now.phase !== s.phase || JSON.stringify(now.tried || []) !== JSON.stringify(s.tried || [])) draw(now); else follow(s);
    }, 1500);
    if (timer && typeof timer.unref === "function") timer.unref();
  }

  async function reconnect() {
    looks += 1;
    body.set([c.hint.busy({ text: "Reconnecting…" })]);
    try {
      draw(await api.backendReconnect());
      forgetSystem();
      app.pipeline && app.pipeline.reloadModules && app.pipeline.reloadModules();
    } catch (err) {
      draw(await api.backend().catch(() => ({ phase: "none" })), err.message, true);
    }
  }

  async function connect(trust) {
    let target;
    const linkText = form.link.input.value.trim();
    if (linkText) target = { kind: "url", address: linkText };
    else {
      const parsed = parseAddress(form.address.input.value);
      if (!parsed.host) return c.toast.warn({ text: "Fill in an SSH address or paste a link first." });
      if (parsed.wrongPort) return c.toast.warn({ text: "The port in that address is not a number from 1 to 65535." });
      if (parsed.left) return c.toast.warn({ text: `FunUI does not read ${parsed.left.join(" and ")} from a pasted line. Put it under a Host name in ~/.ssh/config and type that name here.` });
      target = { kind: "ssh", host: parsed.user ? `${parsed.user}@${parsed.host}` : parsed.host,
                 ...(parsed.port ? { port: parsed.port } : {}), ...(parsed.jump ? { jump: parsed.jump } : {}),
                 ...((parsed.key || form.key.input.value) ? { identity: parsed.key || form.key.input.value } : {}) };
    }
    let cancelled = false;
    looks += 1;
    body.set([c.hint.busy({ text: "Connecting…" }),
      c.button.sm({ label: "Cancel", tone: "ghost", onClick: () => { cancelled = true; api.backendConnectCancel().catch(() => {}); } })]);
    try {
      const s = await api.backendConnect(trust ? { ...target, trust } : target);
      pending = null;
      draw(s);
      forgetSystem();
      app.pipeline && app.pipeline.reloadModules && app.pipeline.reloadModules();
    } catch (err) {
      if (err.status === 409 && err.body && err.body.fingerprints) pending = { fingerprints: err.body.fingerprints };
      draw(await api.backend().catch(() => ({ phase: "none" })), cancelled ? "Connecting was cancelled." : err.message, !cancelled && !pending);
    }
  }

  api.backend(true).then((s) => draw(s)).catch((err) => draw({ phase: "none" }, err.message));
  return body;
};
