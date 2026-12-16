import { composer as c } from "../../composer/composer.js";

export const RESTART_HINT = "This module is being installed now. FunUI asks before restarting when the install is finished.";

export default {
  id: "addons",
  mount: "menubar.right",
  needs: ["api", "project"],
  setup({ app }) {
    let asked = null;                                       // the project id already told about: once per open
    const check = async () => {
      const p = app.project.project;
      const saved = p && (p.editor_settings || {}).addons;
      const used = Array.isArray(saved) ? saved.map((id) => id === "nvidia_vsr" || id === "nvidia_framegen" ? "nvidia_rtx" : id) : saved;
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
