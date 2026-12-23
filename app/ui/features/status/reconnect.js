// The window that shows a lost remote backend being reached again: which try it is, a way to end it, and a way to the backend on this
// computer when there is one. Nothing is switched without being asked.
import { composer as c } from "../../composer/composer.js";

export function createReconnect({ api, dom = null, onAnswer = () => {} }) {
  let card = null, parts = null, was = null, working = "";

  function open(lost) {
    const says = c.text.md({ text: "" }), at = c.region.stack({ gap: "sm" }), bar = c.progress.bar({ value: 0, max: lost.of, label: "Tries to reach the backend" }), why = c.hint.default({ text: "" });
    const act = (what, text) => async () => {
      working = text; show(was);
      let state = null;
      try { state = await api.backendLost(what); } catch (err) { c.toast.warn({ text: err.message }); }
      working = "";
      if (!state) return show(was);
      if (what === "here") {
        if (state.phase === "connected") c.toast.good({ text: "Connected to the backend on this computer." });
        else c.toast.warn({ text: `No backend is connected. ${(state.tried || []).at(-1) || ""}`.trim() });
      }
      onAnswer(state);
    };
    const cancel = c.button.lg({ label: "Cancel", title: "End the tries. Nothing starts on its own, and Settings ▸ Backend keeps this backend for Reconnect", onClick: act("cancel", "Ending…") });
    const here = lost.here ? c.button.lg({ label: "Use this computer", title: "Connect to the backend on this computer instead. The remote one stays remembered in Settings ▸ Backend", onClick: act("here", "Starting the backend on this computer…") }) : null;
    const again = c.button.lg({ label: "Try again", tone: "primary", title: "Available when all tries are used up", onClick: act("again", "Trying again…") });
    parts = { says, at, bar, why, cancel, here, again };
    card = c.modal.stacked({ title: "Backend connection lost", size: "md", steady: "short", closeOnOutside: false, closeOnEsc: false,
      body: c.region.stack({ gap: "md", children: [says, bar, at, why] }), actions: [cancel, ...(here ? [here] : []), again] });
    if (dom) dom.blur();             // no button holds the keys: a space typed into a text as this opens would press it
  }
  function close() { if (card) card.close("done"); card = parts = null; }

  function show(lost) {
    if (!parts || !lost) return;
    parts.says.setText(`${lost.name} stopped answering.`);
    parts.bar.setValue(lost.tries);
    const now = working || (lost.gave_up ? lost.tries < lost.of ? "It could not be reached again." : `It could not be reached in ${lost.of} tries.` : `Reaching it again: try ${Math.max(1, lost.tries)} of ${lost.of}`);
    if (parts.now !== now) { parts.now = now; parts.at.set([c.hint[working || !lost.gave_up ? "busy" : "default"]({ text: now })]); }
    parts.why.setText(lost.why ? `Last answer: ${lost.why}` : "");
    parts.cancel.setDisabled(Boolean(working));
    if (parts.here) parts.here.setDisabled(Boolean(working));
    parts.again.setDisabled(Boolean(working) || !lost.gave_up);
  }

  return {
    /** The backend's state as just read. */
    update(state) {
      const lost = state.lost || null;
      if (!lost) {
        if (working) return;           // the answer to the button says how it went
        if (was && card && state.phase === "connected" && state.how === "remote") c.toast.good({ text: `Reconnected to ${was.name}.` });
        was = null;
        return close();
      }
      was = lost;
      if (!card) open(lost);
      show(lost);
    },
    close,
  };
}
