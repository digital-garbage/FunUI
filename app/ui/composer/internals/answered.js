// A click never fails in silence: what a handler could not do, and did not say itself, is said for it.
import { lookup } from "./register.js";

/** `fn`, with an error of its promise shown as a message. */
export const answered = (fn) => fn && ((...args) => {
  const done = fn(...args);
  if (done && typeof done.catch === "function") done.catch((err) => { console.error(err); lookup("toast", "warn")({ text: (err && err.message) || String(err) }); });
  return done;
});
