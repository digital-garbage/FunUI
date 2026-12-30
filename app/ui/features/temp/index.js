import { mount } from "./view.js";

export default {
  id: "temp",
  mount: "settings",
  needs: ["dom"],
  setup: ({ host, app }) => host.add({
    id: "temp", group: "System", title: "Generated & Output Files", subtitle: "What was generated since FunUI started or is on a timeline (its temp folder), and what is in the results folder.",
    keywords: "gallery generated saved temp files output directory videos pictures delete", icon: "archive", mount: (ctx) => mount({ ...ctx, dom: app.dom, onDeleted: () => app.say && app.say("files.deleted") }),
  }),
};
