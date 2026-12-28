// Which clips are selected: a set, one of them in focus (what the inspector shows), and an anchor for shift-ranges.
// Nothing is selected until the user picks: the inspector may show a scene that is not selected on the timeline.
// Click picks one, cmd/ctrl toggles, shift extends from the anchor. Pure; the project says which scene is focused.

/** The clip the timeline shows as picked and in focus, or null: not while a sound or an overlay is picked there. */
export function shownClip({ project, selection, timelineSelection: lane }) {
  if (!project.project || (lane && (lane.audio || lane.overlay)) || !selection.ids.includes(selection.focus)) return null;
  return project.project.scenes.find((s) => s.id === selection.focus) || null;
}

export function createSelection({ project }) {
  let ids = null;
  let projectId = project.project?.id;
  let anchor = null;
  const heard = new Set();
  const say = () => heard.forEach((fn) => { try { fn(); } catch { /* one listener must not stop the rest */ } });

  const live = () => new Set(project.scenes.map((s) => s.id));
  const heal = () => {
    const current = project.project?.id;
    if (projectId !== current) { projectId = current; ids = null; anchor = null; }
    const have = live();
    if (ids) ids = ids.filter((id) => have.has(id));
    if (anchor && !have.has(anchor)) anchor = null;
  };

  return {
    get ids() { heal(); return ids ? [...ids] : []; },
    has(id) { return this.ids.includes(id); },
    get focus() { return project.selectedId; },
    on: (fn) => { heard.add(fn); return () => heard.delete(fn); },
    /** `order`: scene ids as the timeline shows them, which is what a range means. */
    pick(id, { additive = false, range = false } = {}, order = project.scenes.map((s) => s.id)) {
      if (!project.scenes.some((s) => s.id === id)) return;
      const was = this.ids;
      if (range && anchor) {
        const a = order.indexOf(anchor), b = order.indexOf(id);
        ids = a < 0 || b < 0 ? [id] : order.slice(Math.min(a, b), Math.max(a, b) + 1);
      } else if (additive) {
        ids = was.includes(id) ? was.filter((x) => x !== id) : [...was, id];
        anchor = ids.includes(id) ? id : ids[ids.length - 1] || null;     // after un-picking, the last one still picked
      } else {
        ids = [id];
        anchor = id;
      }
      const focus = ids.includes(id) ? id : ids[ids.length - 1] || null;
      if (focus) project.select(focus);
      say();
    },
    clear() { heal(); ids = []; anchor = null; say(); },
    /** The project was replaced or restructured: drop what no longer exists. */
    heal() { heal(); say(); },
  };
}
