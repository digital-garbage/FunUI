// A project that used a module this machine does not have yet (a new rental) says so, with a way to Settings ▸ Models & Pipeline.
import { composer as c } from "../../composer/composer.js";

export const RESTART_HINT = "This module is being installed now. The backend restarts by itself when the install is finished, and this page reloads then.";

export default {
  id: "addons",
  mount: "menubar.right",
  needs: ["api", "project"],
  setup({ app }) {
    let asked = null;                                       // the project id already told about: once per open
    const check = async () => {
      const p = app.project.project;
      const used = p && (p.editor_settings || {}).addons;
      if (!p || asked === p.id || !Array.isArray(used) || !used.length) return;
      asked = p.id;
      let all; try { all = await app.api.addons(); } catch { return; }
      const n = all.filter((a) => used.includes(a.id) && (a.state === "available" || a.state === "disabled")).length;
      if (!n) return;
      const link = c.button.sm({ label: "Models & Pipeline", tone: "ghost", onClick: () => app.openSettings("modules") });
      c.toast.info({ text: `${n} module(s) this project used are off or not installed here.`, action: link, duration: 12000 });
    };
    const off = app.on((what) => { if (what === "open") check(); });
    check();
    return off;
  },
};
