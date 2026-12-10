// "Timeline" in the Show/Hide menu: ticked while the timeline stays open, unticked when it shows only while the pointer is on it
// (auto-hide). The behaviour is the frame's (shell/peek.js); this feature keeps the choice in this browser and offers it to the menu
// as `app.timelineAuto`.
const KEY = "funui_timeline_peek";

export default {
  id: "peek",
  mount: "menubar.right",
  needs: ["peek"],
  setup({ app }) {
    let on = false;
    try { on = localStorage.getItem(KEY) === "1"; } catch { /* the plain layout */ }
    app.peek.set(on);
    app.timelineAuto = {
      on: () => on,
      toggle: () => {
        on = !on; app.peek.set(on);
        try { on ? localStorage.setItem(KEY, "1") : localStorage.removeItem(KEY); } catch { /* lasts until reload */ }
      },
    };
    return () => { app.peek.set(false); delete app.timelineAuto; };
  },
};
