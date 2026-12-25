// The Assets zone's project list: every project, the open one marked, "New" to start another.
// It folds to one line (the open project's name and a chevron); the choice is remembered in this browser.
import { composer as c } from "../../composer/composer.js";
import { list } from "../../shell/project.js";

const KEY = "funui.projects.open";
const wasOpen = () => { try { return localStorage.getItem(KEY) !== "0"; } catch { return true; } };

export default {
  id: "projects",
  mount: "assets.projects",
  needs: ["project"],
  setup({ host, app }) {
    const p = app.project;
    let open = wasOpen(), known = [], shown = null;
    const rows = c.gallery.rows({ short: true, items: [], onActivate: (item) => p.open(item.id).catch((err) => c.toast.warn({ text: err.message })) });
    const news = c.button.sm({ label: "＋ New", onClick: async () => {
      const name = await c.modal.prompt({ title: "New project", label: "Name", value: "Untitled" }).result;
      if (name) await p.newProject(name.trim() || "Untitled").catch((err) => c.toast.warn({ text: err.message }));
    } });
    const fold = c.button.sm({ icon: "chevronRight", label: "Projects", tone: "ghost", expanded: open, title: "Show or hide the list of projects", onClick: () => {
      open = !open;
      try { localStorage.setItem(KEY, open ? "1" : "0"); } catch { /* private window: lasts until reload */ }
      draw();
    } });
    host.append(c.toolbar.default({ items: [fold], trailing: [news] }).node, rows.node);

    const draw = () => {
      fold.node.setAttribute("aria-expanded", String(open));
      rows.node.hidden = !open;
      rows.setItems(known.map((r) => ({ id: r.id, label: p.project && p.project.id === r.id ? p.project.name : r.name, title: p.project && p.project.id === r.id ? p.project.name : r.name, hint: r.scene_count == null ? "" : `${r.scene_count} scene${r.scene_count === 1 ? "" : "s"}` })));
      if (p.project) rows.setValue([p.project.id]);
      if (p.project && p.project.id !== shown && known.length) { shown = p.project.id; rows.showValue(); }
    };
    const refresh = () => list().then((all) => { known = all; draw(); }).catch(() => draw());
    refresh();
    // Another window may have made, renamed or deleted a project meanwhile.
    const back = app.dom && app.dom.onWindow && app.dom.onWindow("focus", () => list().then((all) => { if (JSON.stringify(all) !== JSON.stringify(known)) { known = all; draw(); } }).catch(() => {}));
    const off = app.on((what) => { if (what === "open") refresh(); else draw(); });
    return () => { off(); if (back) back(); };
  },
};
