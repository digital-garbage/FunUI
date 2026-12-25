import { composer } from "../../composer/composer.js";
import { open } from "./window.js";

export default {
  id: "log",
  mount: "menubar.right",
  needs: ["dom"],
  setup: ({ host, app }) => {
    let pop = null;
    const button = composer.button.sm({ label: "Log", title: "What the backend and the app wrote down, newest at the bottom", onClick: () => {
      if (pop) return pop.close();
      pop = open({ dom: app.dom, anchor: button, onClose: () => { pop = null; } });
    } });
    host.append(button.node);
  },
};
