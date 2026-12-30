// Takes: "Takes ×N" makes the picked scene N times with only the seed changing; the Scene tab steps through them.
// Rate each while it is on the timeline: taste learns from the comparison, the best stays.
import { shownVideo, workScene } from "../../shell/selection.js";
import { composer as c } from "../../composer/composer.js";
import { fold } from "../inspector/fold.js";
import { pickTake, stepTake, takesOf } from "../../shell/takes.js";
import { mood } from "../../shell/mood.js";
import { FOLDERS, keyOf } from "../../shell/renders.js";

const COUNTS = [2, 3, 4, 6, 8];

export default {
  id: "takes",
  mount: "timeline.actions",
  needs: ["project", "selection", "runner"],
  setup({ host, app }) {
    const p = app.project;
    const many = c.button.sm({ label: "Takes ×N", tone: "ghost", title: "Generate this many variations of the same prompt with different seeds",
      onClick: async () => {
        const sc = workScene(app);
        if (!sc) return c.toast.warn({ text: "Pick a scene first." });
        const n = await c.modal.choice({ title: "How many takes?", subtitle: `Of “${(sc.text || "").trim().split("\n")[0].slice(0, 60) || "the picked scene, which has no prompt yet"}”`, items: COUNTS.map((k) => ({ id: String(k), label: `${k} takes`, hint: k > 4 ? "Takes a while." : "" })) }).result;
        if (n) app.runner.units([sc.id], Number(n));
      } });
    host.append(many.node);
    const section = {
      // With one of the scene's videos picked, its own take is the one shown, and another one goes on that video.
      key: (sc, pr) => { const t = takesOf(pr, sc, shownVideo(app)); return `${t.list.map((x) => (x.media ? keyOf(x.media) : "") + (x.promptId || "")).join()}|${t.at}|${t.head.rating}`; },
      rows: (sc, pr) => {
        const video = shownVideo(app), { list, at } = takesOf(pr, sc, video), now = takesOf(pr, sc).at;
        const bare = !video && !(pr.scene_renders || {})[sc.id];          // the file of the current one is gone: the others can still be picked
        if (bare ? !list.length : list.length < 2 || at < 0) return [];
        const go = (d) => () => { p.edit((x) => stepTake(x, x.scenes.find((s) => s.id === sc.id), d, video && video.id)); };
        const mark = (r) => ({ liked: "★", disliked: "✕" })[mood(r)] || "";
        const still = (t) => `/fun/api/m/render/poster?filename=${encodeURIComponent(t.media.filename)}&subfolder=${encodeURIComponent(t.media.subfolder || "")}&type=${encodeURIComponent(t.media.type || "output")}${t.promptId ? `&v=${encodeURIComponent(t.promptId)}` : ""}`;
        const made = (t) => [["upscale", ", upscaled"], ["interpolate", ", interpolated"]].filter(([k]) => t.media.subfolder === FOLDERS[k] || (t.media.steps || []).includes(k)).map(([, word]) => word).join("");
        const items = list.map((t, i) => ({ id: String(i), label: `Take ${i + 1}${made(t)}`, thumb: still(t), icon: "play", badge: mark(i === now ? sc.rating : t.rating) || undefined }));
        const step = (label, d, off, title) => c.button.sm({ label, title, disabled: off, onClick: go(d) });
        return [fold("scene-takes", at < 0 ? `${list.length} take${list.length === 1 ? "" : "s"}, none in use` : `Take ${at + 1} of ${list.length}`, [
          c.gallery.adaptive({ id: "takes", items, selection: at < 0 ? [] : [String(at)], cols: 3, empty: "", onContext: (it, e) => {
            const take = list[Number(it.id)], items = (app.videoMenu || []).flatMap((f) => { try { return f({ media: take.media, sceneId: sc.id }) || []; } catch { return []; } });
            if (items.length) c.menu.context({ x: e.clientX, y: e.clientY, items: items.map(({ id, label }) => ({ id, label })), onPick: (id) => items.find((x) => x.id === id)?.run() });
          }, onActivate: (it) => p.edit((x) => pickTake(x, x.scenes.find((s) => s.id === sc.id), Number(it.id), video && video.id)) })], "", true, [
          step("‹", -1, at <= 0, "Earlier: put the earlier take of this scene on the timeline. Each take keeps its own rating."),
          step("›", 1, at === list.length - 1, "Later: put the later take of this scene on the timeline. Each take keeps its own rating.")])];
      },
    };
    app.sceneSections.push(section);
    return () => { const i = app.sceneSections.indexOf(section); if (i >= 0) app.sceneSections.splice(i, 1); many.node.remove(); };
  },
};
