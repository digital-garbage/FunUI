// The Settings window. It owns no section: features announce theirs by mounting at "settings"
//   setup({ host }) { host.add({ id, group?, title, subtitle, keywords, icon, tone, mount({ setFooter, close }) -> handle }) }
// and the window lists whatever arrived. It is also the one place a "Settings" button is made.
import { composer } from "../composer/composer.js";
import { offer } from "./mounts.js";

export function createSettings({ menubar }) {
  const GROUPS = ["", "Generation", "Learning", "System"];       // the order v4 laid the window out in
  const sections = [];
  // childNodes: the feature loader checks a region's children to undo a feature that fails half-way
  const host = { childNodes: [], add: (section) => { sections.push(section); sections.sort((a, b) => GROUPS.indexOf(a.group || "") - GROUPS.indexOf(b.group || "")); } };
  offer("settings", host);
  let current = null;
  const offered = () => sections.filter((s) => !s.when || s.when());       // `when`: whether the section's module is here, asked each time the window opens

  function open(id) {
    if (current) { current.show(id); return current; }
    let shown = null;
    const content = composer.region.stack({ gap: "sm", fill: true });
    content.node.classList.add("cx-settings-content");
    const bar = composer.region.stack({ gap: "none" });
    bar.node.classList.add("cx-settings-bar");
    // Pages the person has been through inside the open section; back and forward walk them like macOS Settings does.
    let trail = [], at = -1, spec = null, tools = [];

    function paint() {
      const page = trail[at];
      modal.setFooter(page.footer || {});   // a page with no footer must not keep the last one's buttons
      if (!page.handle) page.handle = page.build(page);
      shown = page.handle;
      head();
      content.set([page.subtitle ? composer.hint.default({ text: page.subtitle }) : null, shown]);
      content.node.scrollTop = 0;
    }
    // The line above the page: back and forward, its title, then the section's own small buttons (`setTools`), the same on every page of it.
    function head() {
      const page = trail[at];
      const back = composer.iconButton.sm({ icon: "chevronLeft", label: "Back", onClick: () => go(-1) });
      const fwd = composer.iconButton.sm({ icon: "chevronRight", label: "Forward", onClick: () => go(1) });
      back.node.disabled = at <= 0; fwd.node.disabled = at >= trail.length - 1;
      const x = composer.iconButton.sm({ icon: "close", label: "Close settings", onClick: () => modal.close("done") });
      bar.set([composer.toolbar.default({ items: [back, fwd, composer.header.sm({ text: page.title })], trailing: [...tools, x] })]);
    }
    function go(step) { const next = at + step; if (next < 0 || next >= trail.length) return; at = next; paint(); }
    // A section opens a page of its own (a chevron row's target) without leaving the window.
    // Pages stay built while the person walks back and forth; they are dropped when the trail is cut or closed.
    const drop = (pages) => pages.forEach((p) => { p.handle?.destroy?.(); p.handle = null; });
    const push = (title, build, subtitle) => { drop(trail.slice(at + 1)); trail = [...trail.slice(0, at + 1), { title, build, subtitle }]; at = trail.length - 1; paint(); };

    function show(pick) {
      // The Modules and Engine pages are folded into Models & Pipeline; links that still name them land there.
      const want = pick === "modules" || pick === "engine" ? "models" : pick;
      spec = offered().find((x) => x.id === want) || offered()[0];
      if (!spec) return;
      const mine = spec;
      drop(trail);
      tools = [];
      trail = [{ title: mine.title, subtitle: mine.subtitle, build: (entry) => mine.mount({ setFooter: (f) => { entry.footer = f; if (trail[at] === entry) modal.setFooter(f); }, close: () => modal.close("done"), push,
        setTools: (list) => { if (spec === mine) { tools = list; if (trail.length && at >= 0) head(); } } }) }];
      at = 0;
      paint();
      nav.setValue(mine.id);
    }

    const nav = composer.filterList.md({
      items: offered().map((s) => ({ id: s.id, label: s.title, icon: s.icon, keywords: s.keywords, tone: s.tone || "neutral" })),
      value: id, placeholder: "Search settings", clearable: true,
      // Entries inside a section (a module, say) are found too; picking one opens that section and then the entry itself.
      extra: (q) => offered().flatMap((x) => (x.search ? x.search(q) : []).map((hit) => ({ id: `${x.id}\0${hit.id}`, label: hit.label, hint: [x.title, hit.hint].filter(Boolean).join(" · "), icon: x.icon, tone: x.tone || "neutral", deep: true }))),
      onChange: (pick) => {
        const [section, entry] = String(pick).split("\0");
        show(section);
        if (entry) trail[0]?.handle?.reveal?.(entry);
      },
    });
    nav.node.classList.add("cx-filter-full", "cx-settings-rail");
    const pane = composer.region.stack({ gap: "none", fill: true, children: [bar, content] });
    pane.node.classList.add("cx-settings-pane");
    const body = composer.region.stack({ gap: "none", fill: true, children: [nav, pane] });
    body.node.classList.add("cx-settings-body");
    const modal = composer.modal.generic({
      title: "Settings", size: "xl", body,
      closeOnOutside: false,                // a half-finished edit must not vanish on a stray backdrop click
      onClose: () => { drop(trail); current = null; },
    });
    modal.node.classList.add("cx-settings-modal");
    current = { show, close: () => modal.close() };
    show(id);
    return current;
  }

  // Added once the other menus are in, so it sits last as in v4.
  const addButton = () => menubar.append(composer.button.menu({ label: "Settings", onClick: () => open() }).node);
  return { open, addButton, sections: offered };
}
