/** How loud a sound track is `within` seconds after its start: its volume, under its fade in and its fade out. `heard`: how long it is
 *  heard at all, its own length or what is left of the video. The monitor plays at most 1. */
export function laneGain(t, within, heard) {
  const volume = Math.max(0, Math.min(1, t.volume != null ? +t.volume : 1)), fadeIn = +t.fade_in_sec || 0, fadeOut = Math.min(+t.fade_out_sec || 0, heard);
  const rise = fadeIn > 0 ? Math.max(0, Math.min(1, within / fadeIn)) : 1, fall = fadeOut > 0 ? Math.max(0, Math.min(1, (heard - within) / fadeOut)) : 1;
  return volume * rise * fall;
}
