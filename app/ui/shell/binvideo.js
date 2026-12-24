// A video of the media bin as the browser gets it: the file itself or, where this browser cannot show it (an AVI, an H.265 clip of a phone), an
// H.264 copy the app makes once.
const foreign = new Set();          // ids of the files this browser could not show

export const binFile = (id) => `/fun/api/media/${encodeURIComponent(id)}/file`;
export const binVideo = (id) => (foreign.has(id) ? `/fun/api/m/render/result?${new URLSearchParams({ bin: id, play: "1" })}` : binFile(id));
/** The file could not be shown. -> whether its copy is worth asking for (false: that was the copy). */
export const wantCopy = (id) => Boolean(id) && !foreign.has(id) && Boolean(foreign.add(id));
