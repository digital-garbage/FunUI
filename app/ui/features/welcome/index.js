// The welcome screen: shown the first time this browser opens the app, and from Help ▸ Welcome window.
import { composer as c } from "../../composer/composer.js";
import { list } from "../../shell/project.js";

const SEEN = "funui_welcomed";
const card = (title, sub, onClick) => c.tile.action({ title, sub, onClick });

const short = (name) => { const all = [...String(name)]; return all.length > 40 ? `${all.slice(0, 39).join("").trimEnd()}…` : all.join(""); };          // a button is one line

export default {
  id: "welcome",
  mount: "menubar.right",
  needs: ["project", "maintenance"],
  setup({ app }) {
    let win = null;
    const seen = () => { try { return localStorage.getItem(SEEN) === "1"; } catch { return true; } };
    const markSeen = () => { try { localStorage.setItem(SEEN, "1"); } catch { /* private window */ } };
    // Saved projects, or a project file from disk: the same two ways File ▸ Load and Open recent offer.
    const load = async () => {
      let all = []; try { all = await list(); } catch (err) { return c.toast.warn({ text: err.message }); }
      const items = [{ id: "__import__", label: "Import a project file…" }, ...all.map((r) => ({ id: r.id, label: r.name }))];
      const id = await c.modal.choice({ title: "Load a project", items }).result;
      if (!id) return;
      if (id === "__import__") {
        markSeen(); if (win) win.close("done");
        return app.say("project.load");
      }
      try { await app.project.open(id); markSeen(); if (win) win.close("done"); } catch (err) { c.toast.warn({ text: err.message }); }
    };
    const open = () => {
      if (win) return;
      const recent = app.project.project;
      const done = () => { markSeen(); if (win) win.close("done"); };
      const tiles = c.grid.pair({ children: [
        card("Update", "Pull the newest version from origin, install missing requirements and restart the backend (a running generation and the waiting ones are stopped)", () => app.maintenance.update()), card("Switch branch", "Pick another branch", () => app.maintenance.switchBranch()),
        card("Restart backend", "Reload the backend without updating", () => app.maintenance.restart()), card("Rollback update", "Undo the last update", () => app.maintenance.rollback())] });
      win = c.modal.generic({
        title: "Welcome to FunUI", size: "lg",
        body: c.region.stack({ gap: "md", children: [
          c.hint.default({ text: "Multi-scene video on a real timeline." }),
          c.button.lg({ label: "Show me around", tone: "primary", title: "A short tour: writing a prompt, making a video, and what each part of the screen is for", onClick: () => { done(); setTimeout(() => app.say("tour.start"), 300); } }),
          c.hint.default({ text: "Or on your own: click a scene on the timeline, write its prompt on the right, press Generate." }),
          c.button.md({ label: recent ? `Continue with “${short(recent.name)}”` : "Begin without the tour", onClick: done }),
          c.button.md({ label: "Load an existing project", tone: "ghost", onClick: load }),
          tiles,
        ] }),
        onClose: () => { markSeen(); win = null; },
      });
    };
    const timer = seen() ? 0 : setTimeout(open, 600);                 // after the first paint, so the screen it sits over is already there
    const off = app.on((what) => { if (what === "welcome.open") open(); });
    return () => { clearTimeout(timer); off(); };
  },
};
