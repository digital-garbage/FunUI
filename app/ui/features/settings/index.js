// Settings sections that sit in v4's window: the real ones, and stand-ins (named, grouped, saying what is coming) for the rest.
import { composer as c } from "../../composer/composer.js";
import { about, forgetSystem, readiness } from "./about.js";
import { appearance } from "./appearance.js";
import { models } from "./models.js";
import { system } from "./system.js";
import { remote } from "./remote.js";
import { taste } from "./taste.js";
import { editor } from "./editor.js";
import { moduleRows } from "./modulelist.js";
import { partFields } from "./partfields.js";
import { shotMemory } from "./shotmemory.js";

export default {
  id: "settings-sections",
  mount: "settings",
  needs: ["api", "theme", "pipeline", "maintenance", "dom"],
  setup({ host, app }) {
    const add = (id, title, subtitle, icon, tone, mount, group = "", keywords = "", search = null, when = null) => host.add({ id, group, title, subtitle, icon, tone, mount, search, when, keywords: `${keywords} ${title}` });
    // Modules are found by name from the search box, whichever page is open; picking one opens its own page.
    const fields = partFields(app), finder = moduleRows(app, () => {}, Object.assign(() => null, { fields: fields.list }));
    finder.load();
    add("about", "About FunUI", "", "info", "accent", about(app.api), "", "version commit branch cpu memory gpu disk python torch");
    add("readiness", "Ready to generate?", "Check this machine before a first run: ffmpeg, GPU, models, modules.", "check", "accent", readiness(app.api), "", "check preflight gpu ffmpeg models missing");
    add("appearance", "Appearance", "Light, dark, or follow the system.", "contrast", "neutral", appearance(app.theme), "", "theme colour light dark auto");
    add("editor", "Editor", "How the editor behaves. The open project remembers these, so they follow it to another machine.", "list", "neutral",
      editor(app), "", "upscale interpolate autocomplete shortcuts ideas preferences revolver wheel picker helper save after generate autosave render");
    add("models", "Models & Pipeline", "The model's files and every module, grouped by kind.", "hexagon", "accent",
      models(app), "Generation", "models vae lora modules engine enable disable quarantine install family denoiser text encoder weights precision attention seed steps sampler schedule cfg shift sampling guidance", (q) => { finder.load(); fields.load(); return finder.find(q); });
    add("refinement", "Refinement & Taste", "What your ratings taught, by Taste key or model file, and this project's saved ratings.", "sparkles", "danger",
      taste(app), "Learning", "refinement taste keys rating", null, () => !app.hasModule || app.hasModule("taste"));
    if (app.on) app.on((what) => { if (what === "backend") forgetSystem(); });          // another backend is another machine
    // only when that module is installed: a section for something absent would be a dead end
    // checked again on every pipeline change: the backend may be down when the page loads and answer later
    let shot = false;
    const offerShot = () => {
      if (shot || !app.pipeline.modulesById()["conditioning_shot_camera"]) return;
      shot = true;
      add("shotmemory", "Movement infusion memory", "What Movement infusion has learned from your prompts and ratings.", "film", "neutral", shotMemory(app), "Learning", "shot camera views moves words forget");
    };
    app.pipeline.ensureLoaded().then(offerShot);
    app.pipeline.subscribe(offerShot);
    add("system", "Updates", "Update FunUI, switch its branch, roll back, or restart the backend.", "refresh", "good",
      system(app), "System", "update git branch restart rollback");
    add("remote", "Backend", "Where generation runs: this computer, or another machine over SSH or a link.", "shuffle", "accent",
      remote(app), "System", "backend remote ssh gpu server connect tunnel link files clean delete results uploads disk");
  },
};
