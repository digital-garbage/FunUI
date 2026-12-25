// The audio lanes laid over the cut (files from the bin, and a clip's separated sound): drawn on the timeline, slid and trimmed there,
// and a window for each lane's volume, start, split and removal.
import { composer as c } from "../../composer/composer.js";
import { moveLane, trimLane, removeTrack, settle, splitTrack } from "../../shell/audio.js";
import { segments, totalSeconds } from "../../shell/scenes.js";
import { laneGain } from "../../shell/gain.js";

const ID = "t:";

export function tracksLanes(p, selected = null, editTrack = null) {
  const tracks = p.audio_tracks || [];
  if (!tracks.length) return [];          // no empty track: it takes room, and a sound dropped on the timeline makes one
  const lanes = new Map();
  for (const track of tracks) {
    const id = track.lane_id || track.id;
    if (!lanes.has(id)) lanes.set(id, { id: `audio:${id}`, label: `Audio ${lanes.size + 1}`, kind: "audio", move: true, clips: [] });
    const dur = track.pinned_dur ?? track.source_dur ?? 1;
    lanes.get(id).clips.push({ id: ID + track.id, start: track.start_sec || 0, dur, sound: soundOf(p, track, dur),
      title: track.label || "Audio", head: [], actions: editTrack ? [{ label: "Edit", title: "Edit audio track", onClick: () => editTrack(track.id) }] : [],
      selected: selected === ID + track.id, trim: track.kind === "separated" ? track.pinned_dur != null : track.source_dur != null });
  }
  return [...lanes.values()];
}

function soundOf(p, track, dur) {
  const m = track.pinned_media;
  const bin = track.kind === "separated" || track.kind === "detached" ? track.pinned_bin_ref : track.media_ref;
  const query = bin ? { bin } : m && m.filename ? { filename: m.filename, subfolder: m.subfolder || "", type: m.type || "output" } : null;
  if (!query) return undefined;
  const heard = Math.min(dur, totalSeconds(p) - (track.start_sec || 0));          // what the video leaves of it is not faded to
  return { query, dur, from: track.pinned_in_sec ?? track.source_in_sec ?? 0, gain: (at) => laneGain(track, at, heard > 0 ? heard : dur) };
}

export default {
  id: "audio-tracks",
  mount: "timeline.toolbar",
  needs: ["project", "playhead"],
  setup({ app }) {
    const p = app.project;
    const edit = (fn) => p.edit(fn);
    function open(id) {
      const t = (p.project.audio_tracks || []).find((x) => x.id === id);
      if (!t) return;
      const separated = t.kind === "separated";
      let volume = t.volume != null ? t.volume : 1, start = t.start_sec || 0;
      const end = segments(p.project).at(-1), past = separated || t.kind === "detached" ? 0 : start + (t.pinned_dur ?? t.source_dur ?? 0) - (end ? end.start + end.dur : 0);
      let fadeIn = +t.fade_in_sec || 0, fadeOut = +t.fade_out_sec || 0;
      const fade = (label, value, hint, set) => c.field.default({ label: `${label} (s)`, hint, control: c.number.md({ label, value, min: 0, max: 600, step: 0.1, precision: 2, onChange: set }) });
      const body = c.region.stack({ gap: "sm", children: [
        c.hint.default({ text: separated ? "This clip's own sound. It follows its clip; slide or trim it on the timeline." : "A sound over the cut. Slide and trim it on the timeline." }),
        past > 0.05 ? c.hint.default({ text: `The video ends ${past.toFixed(1)} s before this sound does: a render leaves the rest of it out.` }) : null,
        c.field.default({ label: "Volume", hint: "1 = as recorded. Above 1 makes the rendered sound louder; the monitor plays at most 1.", control: c.slider.readout({ label: "Volume", value: volume, min: 0, max: 2, step: 0.05, precision: 2, onCommit: (v) => { volume = v; } }) }),
        separated ? null : c.field.default({ label: "Starts at (s)", control: c.number.md({ label: "Starts at", value: start, min: 0, step: 0.1, precision: 2, onChange: (v) => { start = v; } }) }),
        fade("Fade in", fadeIn, "The sound rises from silence over this long. 0: it starts at once.", (v) => { fadeIn = v; }),
        fade("Fade out", fadeOut, "The sound falls to silence over this long, ending where it is last heard: at its own end, or at the end of the video when it is longer. 0: it stops at once.", (v) => { fadeOut = v; }),
      ].filter(Boolean) });
      const win = c.modal.generic({ title: t.label || "Audio track", body });
      win.setFooter({ actions: [
        c.button.sm({ label: "Remove", tone: "danger", onClick: async () => { if (await c.modal.dialogue({ title: "Remove audio track", message: separated ? "Remove this audio? The video clip will remain silent." : "Remove this audio track?", tone: "danger", confirmLabel: "Remove" }).result) { edit((pr) => removeTrack(pr, id)); win.close("done"); } } }),
        separated ? null : c.button.sm({ label: "Split at playhead", tone: "ghost", onClick: () => { if (edit((pr) => splitTrack(pr, id, app.playhead.at))) win.close("done"); else c.toast.warn({ text: "Put the playhead inside the track to split it." }); } }),
        c.button.sm({ label: "Cancel", tone: "ghost", onClick: () => win.close("cancel") }),
        c.button.sm({ label: "Save", tone: "primary", onClick: () => { edit((pr) => { const x = pr.audio_tracks.find((y) => y.id === id); if (!x) return false; x.volume = volume; for (const [key, v] of [["fade_in_sec", fadeIn], ["fade_out_sec", fadeOut]]) { if (v > 0) x[key] = v; else delete x[key]; } if (!separated) { x.start_sec = Math.max(0, start); settle(pr, x); } return true; }); win.close("done"); } }),
      ].filter(Boolean) });
    }
    const entry = {
      owns: (id) => id.startsWith(ID),
      lanes: (pr) => tracksLanes(pr, app.timelineSelection.audio, open),
      select: (id) => { app.timelineSelection.audio = id; app.say("timeline.audio.select"); },
      activate: (id) => open(id.slice(ID.length)),
      move: (id, d) => edit((pr) => moveLane(pr, id.slice(ID.length), d)),
      trim: (id, edge, d) => edit((pr) => trimLane(pr, id.slice(ID.length), edge, d)),
    };
    app.timelineLanes.push(entry);
    app.say("timeline.lanes");
    return () => { const i = app.timelineLanes.indexOf(entry); if (i >= 0) app.timelineLanes.splice(i, 1); app.say("timeline.lanes"); };
  },
};
