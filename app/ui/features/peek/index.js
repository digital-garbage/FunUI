// "Timeline" in the Show/Hide menu: ticked while the timeline stays open, unticked when it shows only while the pointer is on it
// (auto-hide). The behaviour is the frame's (shell/peek.js); this feature keeps the choice in this browser and offers it to the menu
// as `app.peek.auto` (app.peek is shared between features; a feature gets its own copy of `app`, so a new property of that copy would not reach the menu).
const KEY = "funui_timeline_peek";

export default {
  id: "peek",
  mount: "menubar.right",
  needs: ["peek"],
  setup({ app }) {
    let on = false;
    try { on = localStorage.getItem(KEY) === "1"; } catch { /* the plain layout */ }
    app.peek.set(on);
    app.peek.auto = {
      on: () => on,
      toggle: () => {
        on = !on; app.peek.set(on);
        try { on ? localStorage.setItem(KEY, "1") : localStorage.removeItem(KEY); } catch { /* lasts until reload */ }
      },
    };
    return () => { app.peek.set(false); delete app.peek.auto; };
  },
};
