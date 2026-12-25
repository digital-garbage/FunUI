// One "Show/Hide" button beside Log: a menu with Assets, Preview, Properties and Timeline, each ticked while it shows.
import { composer as c } from "../../composer/composer.js";

const ZONES = [["assets", "Assets"], ["preview", "Preview"], ["properties", "Properties"]];

export default {
  id: "dock",
  mount: "menubar.right",
  needs: ["dock"],
  setup({ host, app }) {
    let menu = null;
    const items = () => [...ZONES.map(([zone, label]) => ({ id: zone, label: `${app.dock.shown(zone) ? "✓" : " "}  ${label}` })),
      ...(app.peek.auto ? [{ separator: true }, { id: "timeline", label: `${app.peek.auto.on() ? " " : "✓"}  Timeline` }] : [])];
    const button = c.button.sm({ label: "Show/Hide ▾", tone: "neutral", title: "Show or hide Assets, Preview and Properties", onClick: () => {
      if (menu) return menu.close();
      menu = c.menu.dropdown({ anchor: button, items: items(), onPick: (zone) => (zone === "timeline" ? app.peek.auto.toggle() : app.dock.toggle(zone)), onClose: () => { menu = null; } });
    } });
    host.append(button.node);
    return () => { if (menu) menu.close(); button.node.remove(); };
  },
};
