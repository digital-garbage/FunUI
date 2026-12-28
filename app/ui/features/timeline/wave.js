// The sound of what is on the timeline, as the outline drawn inside its clips.
const MOST = 600;          // points in one clip: more than a screen can show apart

/** `ask(query)` -> {rate, peaks}. `again` redraws when a file's sound has arrived.
 *  -> (sound) => [0..1] for a clip, or undefined while there is nothing to draw.
 *  sound: { query, from, dur, gain?(seconds into the clip), reverse? } */
export function waves(ask, again) {
  const known = new Map();
  return (sound) => {
    if (!sound || !ask) return undefined;
    const key = new URLSearchParams(sound.query).toString();
    const had = known.get(key);
    if (had === undefined) {
      known.set(key, null);
      Promise.resolve().then(() => ask(key)).then((got) => { known.set(key, got && Array.isArray(got.peaks) ? got : { peaks: [] }); again(); }, () => { known.delete(key); });
      return undefined;
    }
    return had && had.peaks.length ? outline(had, sound) : undefined;
  };
}

export function outline({ rate, peaks }, { from, dur, gain, reverse }) {
  const n = Math.max(1, Math.min(MOST, Math.round(dur * rate))), out = [];
  for (let i = 0; i < n; i += 1) {
    const at = Math.floor((from + (i * dur) / n) * rate), to = Math.max(at + 1, Math.floor((from + ((i + 1) * dur) / n) * rate));
    let top = 0;
    for (let k = Math.max(0, at); k < to && k < peaks.length; k += 1) if (peaks[k] > top) top = peaks[k];
    out.push(top / 255);
  }
  if (reverse) out.reverse();
  return gain ? out.map((v, i) => v * gain(((i + 0.5) * dur) / n)) : out;
}
