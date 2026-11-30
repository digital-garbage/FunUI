// Remote Instance: drive ComfyUI and FunUI on another machine over SSH. While connected, the modules, models and queue shown
// are that machine's; projects, shortcuts and the rest of your work stay on this computer.
import { composer as c } from "../../composer/composer.js";
import { parseAddress, addressText } from "./remote_address.js";

const wait = (ms) => new Promise((r) => setTimeout(r, ms));

export const remote = (app) => function mount() {
  const api = app.api;
  const body = c.region.stack({ gap: "sm", label: "Remote Instance" });
  let saved = {}, timer = null, form = null, misses = 0, connecting = false;

  const field = (label, props, hint) => {
    const input = c.input.md({ label, ...props });
    return { input, row: c.settingsRow.default({ label, hint, control: input }) };
  };

  function draw(s) {
    if (s.state === "on") {
      body.set([
        c.hint.default({ text: `Connected to ${s.target}. This page now controls ComfyUI and FunUI on that machine: the modules, models and queue you see are theirs. Your projects, media you add and shortcuts stay on this computer, but clips made while connected are saved on that machine; taste ratings, the enhancer's chat history and add-on choices are kept on that machine.` }),
        c.button.sm({ label: "Disconnect", tone: "primary", onClick: async () => { await api.disconnectRemote(); location.reload(); } }),
      ]);
      return;
    }
    if (s.state === "working") {
      body.set([c.label.section({ text: "Connecting" }), ...s.steps.map((t, i) => c.hint.default({ text: `${i === s.steps.length - 1 ? "▸" : "✓"} ${t}` })),
        c.hint.default({ text: "Installing or updating FunUI on the other machine can take a few minutes." }),
        c.button.sm({ label: "Cancel", tone: "ghost", onClick: async () => { try { await api.disconnectRemote(); } catch { /* the next look at the state says what is true */ } follow(); } })]);
      return;
    }
    const L = s.login || {};
    saved = L;
    const typed = s.state === "failed" && form ? form : null;          // after a failure the person's own entries stay, so Trust names the machine the warning named
    const address = field("Address", { value: typed ? typed.address.input.value : addressText(L), placeholder: "host:port or the ssh line" }, "Where the machine is. The whole ssh line from a rental site works.");
    const user = field("Login", { value: typed ? typed.user.input.value : L.user || "root", placeholder: "root" });
    const key = field("Key file", { value: typed ? typed.key.input.value : L.key || "", placeholder: "~/.ssh/id_ed25519" }, "Leave empty to use the password, or your default keys.");
    const pass = field("Password", { value: "", type: "password" }, "Or the passphrase of the key. It is not saved.");
    form = { address, user, key, pass };
    const go = c.button.sm({ label: "Connect", tone: "primary", onClick: () => connect(false) });
    const trust = s.state === "failed" && s.hostkey ? [c.button.sm({ label: "Trust the new key", tone: "danger", onClick: () => connect(true) })] : [];
    body.set([
      c.hint.default({ text: "Connect over SSH and this page controls ComfyUI and FunUI on another machine. FunUI there is installed or updated to this version first." }),
      address.row, user.row, key.row, pass.row,
      ...(s.state === "failed" && s.message ? [c.hint.default({ text: s.message })] : []),
      ...(s.paramiko === false ? [c.hint.default({ text: "The SSH library is not installed here. Update FunUI's requirements, then try again." })] : []),
      go, ...trust,
    ]);
  }

  async function connect(trustNew = false) {
    const parsed = parseAddress(form.address.input.value);
    if (!parsed.host) return c.toast.warn({ text: "Fill in the address first." });
    try {
      await api.connectRemote({
        host: parsed.host, port: parsed.port || 22, user: parsed.user || form.user.input.value || "root",
        key: parsed.key || form.key.input.value, password: form.pass.input.value, trust_new: trustNew === true,
      });
    } catch (err) { return c.toast.warn({ text: `Could not start the connection: ${err.message}` }); }
    connecting = true;
    follow();
  }

  async function follow() {
    clearTimeout(timer);
    let s;
    try { s = await api.remote(); misses = 0; }
    catch (err) {                                                    // this computer's FunUI did not answer: say so, never sit on "Connecting"
      if (++misses < 4) { timer = setTimeout(follow, 1500); return; }
      return draw({ state: "failed", message: `This computer's FunUI is not answering (${err.message}).`, login: saved, steps: [] });
    }
    if (s.state === "on" && connecting) return location.reload();   // the connection just came up: everything on the page is now the remote machine's
    connecting = s.state === "working";
    draw(s);                                                        // opened while already connected: show it, with the Disconnect button
    if (s.state === "working") timer = setTimeout(follow, 1000);
  }

  follow();
  return body;
};
