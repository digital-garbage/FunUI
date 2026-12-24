// The log, in the app: what the backend printed, and what the app itself had to say (projects, media, training sets).
//
// Users do not open devtools. "It did not work" with nothing to read is where a
// bug report dies, and the one place the reason is written down is a terminal
// they may not even be able to see -- a rented box behind a tunnel has no
// terminal on this desk at all.
//
// It polls only while open, and it stops polling while you are selecting text:
// a panel that redraws under a drag makes copying a stack trace impossible,
// which is the single thing anybody opens a log to do.

import { composer } from "../../composer/composer.js";
import { reach } from "../../shell/api.js";

const EVERY = 2000;

/** mount({ poll, setFooter, close }) -> { node, destroy }. See tempfiles.js's
 *  mount() for why setFooter/close are the only things asked for -- `destroy`
 *  additionally stops the poll, since this one runs a timer nothing else does. */
export function mount({ dom, poll = EVERY, setFooter = () => {}, close = () => {} }) {
  let timer = null;
  let follow = true;                 // stick to the end until the user scrolls off it
  let last = "";
  let previous = false;              // the run before this one, from disk: what a restart took off the screen
  let copyText = "";                 // what Copy gives: the lines, never the colour bookkeeping

  const view = composer.code.block({ text: "Reading…", tall: true });
  let of = "backend", chosen = false;  // whose log; with no backend the app's own opens by itself, until somebody chooses
  const whose = composer.segmented.sm({
    label: "Whose log", value: of,
    options: [{ value: "backend", label: "Backend", title: "What the backend printed: models, generations, errors" },
      { value: "app", label: "App", title: "What the app on this side reported: projects, media, training sets, the connection" }],
    onChange: (v) => { chosen = true; show(v); },
  });
  const show = (v) => { of = v; previous = false; last = ""; follow = true; whose.setValue(v); refresh(); };
  const body = composer.region.stack({ gap: "sm", fill: true, children: [whose, view] });

  const selecting = () => dom.selectingIn(view.node);

  // Following the end is the default and stops being it the moment someone
  // scrolls up -- otherwise reading anything older than two seconds is a fight.
  view.node.addEventListener("scroll", () => {
    const room = view.node.scrollHeight - view.node.scrollTop - view.node.clientHeight;
    follow = room < 40;
  });

  async function refresh() {
    if (selecting()) return;         // never redraw under a drag
    const asked = `${of}${previous}`;
    try {
      const res = await reach(`/fun/api/log?limit=600${of === "app" ? "&of=app" : previous ? "&previous=1" : ""}`, { cache: "no-store" });
      const payload = await res.json().catch(() => ({}));
      if (asked !== `${of}${previous}`) return;                  // another log was chosen while this one was on its way
      if (payload.no_backend && !chosen) { chosen = true; return show("app"); }
      const lines = payload.lines || [];
      const text = lines.join("\n") || payload.detail || "Nothing in the log yet.";
      const key = text + "\u0000" + (payload.tones || []).join(",");
      if (key !== last) {
        last = key;
        copyText = text;
        if (lines.length) view.setLines(lines, payload.tones || []);
        else view.setText(text);
        if (follow) view.node.scrollTop = view.node.scrollHeight;
      }
      setFooter({ note: payload.path || "", actions: footer() });
    } catch (err) {
      // The server being gone is the most interesting thing a log can say, so it
      // is said -- and the lines already on screen are kept, because they are
      // the ones from just before it went.
      setFooter({ note: `Cannot reach the backend: ${err.message}`, actions: footer() });
    }
  }

  const footer = () => [
    composer.button.md({
      label: previous ? "This run" : "Previous run", tone: "ghost", minChars: 16, title: of === "app" ? "The app's log goes on through restarts: older lines are above" : "The backend's console from before its last start, kept on disk",
      disabled: of === "app",
      onClick: () => { previous = !previous; last = ""; follow = true; refresh(); },
    }),
    composer.button.md({
      label: "Copy", onClick: () => {
        // Selecting a thousand lines by hand is the other reason this is hard to
        // get out of a log panel.
        const failed = () => composer.toast.warn({ text: "The browser does not let this page copy. Select the text and copy it by hand." });
        if (!navigator.clipboard) return failed();          // only a secure address (this computer, or https) has it
        navigator.clipboard.writeText(copyText).then(() => composer.toast.good({ text: "The log is copied." }), failed);
      },
    }),
    composer.button.md({ label: "Close", tone: "primary", onClick: () => close() }),
  ];

  setFooter({ actions: footer() });
  refresh();
  timer = setInterval(refresh, poll);
  return { node: body.node, destroy: () => { clearInterval(timer); timer = null; body.destroy(); } };
}

/** The log as a card under the Log button, like Status: it closes on a click outside, and the page stays usable behind it. */
export function open({ dom, anchor, poll = EVERY, onClose = () => {} }) {
  let pop = null;
  const foot = composer.region.stack({ gap: "sm", children: [] });
  const content = mount({
    dom, poll,
    setFooter: ({ actions = [], note = "" } = {}) => foot.set([composer.toolbar.default({ items: note ? [composer.text.sm({ text: note })] : [], trailing: actions })]),
    close: () => pop && pop.close("done"),
  });
  const body = composer.region.stack({ gap: "sm", children: [{ node: content.node }, foot] });
  pop = composer.popover.anchored({
    anchor, side: "bottom", align: "end", wide: true, body,
    onClose: () => { content.destroy(); foot.destroy(); body.destroy(); pop = null; onClose(); },
  });
  return pop;
}
