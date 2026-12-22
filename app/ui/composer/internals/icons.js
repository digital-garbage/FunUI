// The icon set: outline only, drawn on a 24 x 24 grid, one stroke weight, painted in the text colour (so it is right in the dark and the
// light theme and when a control is disabled or hovered). An icon is a few path strings; the element is built with the SVG namespace,
// never parsed from markup.
import { el } from "./el.js";

const circle = (x, y, r) => `M${x - r} ${y}a${r} ${r} 0 1 0 ${2 * r} 0a${r} ${r} 0 1 0 ${-2 * r} 0`;
const rect = (x, y, w, h, r = 0) => `M${x + r} ${y}h${w - 2 * r}a${r} ${r} 0 0 1 ${r} ${r}v${h - 2 * r}a${r} ${r} 0 0 1 ${-r} ${r}h${-(w - 2 * r)}a${r} ${r} 0 0 1 ${-r} ${-r}v${-(h - 2 * r)}a${r} ${r} 0 0 1 ${r} ${-r}z`;

const ICONS = {
  play: ["M8 5.5v13l10.5-6.5z"],
  playOne: [rect(4, 4, 16, 16, 3.5), "M10 8.5v7l5.5-3.5z"],
  pause: ["M8.5 5.5v13", "M15.5 5.5v13"],
  stop: [rect(6, 6, 12, 12, 2)],
  close: ["M6 6l12 12", "M18 6L6 18"],
  search: [circle(10.5, 10.5, 6), "M15 15l5 5"],
  check: ["M5 12.5l4.5 4.5L19 7.5"],
  plus: ["M12 5v14", "M5 12h14"],
  film: [rect(3.5, 5, 17, 14, 2), "M8 5v14", "M16 5v14", "M3.5 9.5H8", "M3.5 14.5H8", "M16 9.5h4.5", "M16 14.5h4.5"],
  audio: ["M4 9.5v5h3.5L12 18.5v-13L7.5 9.5z", "M15.5 9.2a4 4 0 010 5.6", "M18.2 6.6a8 8 0 010 10.8"],
  image: [rect(3.5, 5, 17, 14, 2), circle(9, 10, 1.6), "M4 17l4.5-4.5 3.5 3.5 3-3 5 5"],
  folder: ["M3.5 7.5a2 2 0 012-2h4l2 2.5h7a2 2 0 012 2v7a2 2 0 01-2 2h-13a2 2 0 01-2-2z"],
  sparkles: ["M11 4.5l1.9 5.1 5.1 1.9-5.1 1.9L11 18.5l-1.9-5.1L4 11.5l5.1-1.9z", "M18.5 3.5v3.5", "M16.8 5.2h3.4"],
  graduation: ["M2.5 9.5L12 5l9.5 4.5L12 14z", "M6.5 11.8v4.2c0 1.3 2.5 2.5 5.5 2.5s5.5-1.2 5.5-2.5v-4.2", "M21.5 9.5V15"],
  gauge: ["M4.5 17.5a8.5 8.5 0 1115 0", "M12 14.5l4-5", circle(12, 14.5, 1)],
  clapper: [rect(3.5, 9, 17, 10.5, 2), "M3.5 9l3-4.5h3.5L7 9", "M10.5 9l3-4.5H17L14 9", "M17.5 9l3-4.5"],
  pencil: ["M4 20l1-4L16.2 4.8a2 2 0 012.8 0l.2.2a2 2 0 010 2.8L8 19z", "M14.5 6.5l3 3"],
  undo: ["M9 6.5L4.5 11 9 15.5", "M5 11h9.5a4.5 4.5 0 010 9H11"],
  redo: ["M15 6.5l4.5 4.5-4.5 4.5", "M19 11H9.5a4.5 4.5 0 000 9H13"],
  cube: ["M12 3.5l8 4.5v8l-8 4.5-8-4.5V8z", "M4 8l8 4.5L20 8", "M12 12.5V20.5"],
  ban: [circle(12, 12, 8.5), "M6 6l12 12"],
  compass: [circle(12, 12, 8.5), "M15.8 8.2l-2 5.6-5.6 2 2-5.6z"],
  camera: ["M4 8h3l1.5-2.5h7L17 8h3a1 1 0 011 1v9a1 1 0 01-1 1H4a1 1 0 01-1-1V9a1 1 0 011-1z", circle(12, 13, 3.5)],
  snowflake: ["M12 3v18", "M4.2 7.5l15.6 9", "M4.2 16.5l15.6-9", "M9.5 4.8L12 6.8l2.5-2", "M9.5 19.2l2.5-2 2.5 2"],
  shuffle: ["M3.5 7H7c2 0 3.5 1 4.5 3l1 4c1 2 2.5 3 4.5 3h3", "M3.5 17H7c1.2 0 2.2-.4 3-1.2", "M13 8.2c.8-.8 1.8-1.2 3-1.2h3", "M17.5 4.5L20 7l-2.5 2.5", "M17.5 14.5L20 17l-2.5 2.5"],
  eraser: ["M5 14l8.5-8.5a2 2 0 012.8 0l3.2 3.2a2 2 0 010 2.8l-7 7H9L5 16.8a1.9 1.9 0 010-2.8z", "M9 19.5h11", "M9.5 10l5.5 5.5"],
  dice: [rect(4.5, 4.5, 15, 15, 3), circle(9, 9, .6), circle(15, 15, .6), circle(12, 12, .6), circle(15, 9, .6), circle(9, 15, .6)],
  refresh: ["M19.5 12a7.5 7.5 0 01-13 5", "M4.5 12a7.5 7.5 0 0113-5", "M17.5 3.5v4h-4", "M6.5 20.5v-4h4"],
  checkSquare: [rect(4, 4, 16, 16, 3.5), "M8.5 12.3l2.5 2.5 4.5-5"],
  clock: [circle(12, 12, 8.5), "M12 7.5V12l3 2"],
  warning: ["M12 4l9 16H3z", "M12 10v4", "M12 17.2v.1"],
  log: ["M7 3.5h8l4 4V20a1 1 0 01-1 1H7a1 1 0 01-1-1V4.5a1 1 0 011-1z", "M14.5 3.5v4h4", "M9 12h6", "M9 15.5h6"],
  pin: ["M9 4h6l-1 5 3 3.5H7L10 9z", "M12 12.5V20"],
  bulb: ["M9.5 17.5h5", "M10 20.5h4", "M12 3.5a5.5 5.5 0 00-3.2 10c.7.5 1.2 1.3 1.2 2.2v.3h4v-.3c0-.9.5-1.7 1.2-2.2A5.5 5.5 0 0012 3.5z"],
  bolt: ["M13 3L5 13.5h6L10 21l8-10.5h-6z"],
  list: ["M5 7h14", "M5 12h14", "M5 17h14"],
  grid: [rect(4, 4, 6.5, 6.5, 1.5), rect(13.5, 4, 6.5, 6.5, 1.5), rect(4, 13.5, 6.5, 6.5, 1.5), rect(13.5, 13.5, 6.5, 6.5, 1.5)],
  archive: [rect(4, 5.5, 16, 4, 1), "M5.5 9.5v9a1 1 0 001 1h11a1 1 0 001-1v-9", "M10 13.5h4"],
  star: ["M12 4l2.4 5 5.4.7-4 3.8 1 5.4-4.8-2.6-4.8 2.6 1-5.4-4-3.8 5.4-.7z"],
  chevronRight: ["M9 5l7 7-7 7"],
  chevronLeft: ["M15 5l-7 7 7 7"],
  arrowUp: ["M12 19V5", "M6 11l6-6 6 6"],
  arrowDown: ["M12 5v14", "M6 13l6 6 6-6"],
  download: ["M12 4v11", "M7 10.5l5 5 5-5", "M5 19.5h14"],
  trash: ["M5 7h14", "M9.5 7V4.5h5V7", "M7 7l.8 12.5h8.4L17 7", "M10.5 10.5v6", "M13.5 10.5v6"],
  hexagon: ["M12 3.5l7.5 4.3v8.4L12 20.5l-7.5-4.3V7.8z"],
  info: [circle(12, 12, 8.5), "M12 11v5.2", "M12 7.9v.1"],
  contrast: [circle(12, 12, 8.5), "M12 3.5a8.5 8.5 0 010 17z"],
  sliders: ["M4 7h9", "M17 7h3", circle(15, 7, 2), "M4 17h3", "M11 17h9", circle(9, 17, 2)],
};

export const hasIcon = (name) => typeof name === "string" && Object.prototype.hasOwnProperty.call(ICONS, name);
export const iconNames = () => Object.keys(ICONS);

const NS = "http://www.w3.org/2000/svg";

/** The svg for one icon. */
export function iconNode(name) {
  const svg = document.createElementNS(NS, "svg");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("class", "cx-icon");
  svg.setAttribute("aria-hidden", "true");
  svg.setAttribute("focusable", "false");
  for (const d of ICONS[name] || []) {
    const path = document.createElementNS(NS, "path");
    path.setAttribute("d", d);
    svg.appendChild(path);
  }
  return svg;
}

/** What a control's `icon` is: a registered name draws the icon, anything else (a letter, a mark) is shown as the text it is. */
export function glyphNode(value, cls) {
  if (hasIcon(value)) {
    const span = el("span", { cls, attrs: { "aria-hidden": "true" } });
    span.appendChild(iconNode(value));
    return span;
  }
  return el("span", { cls, text: value, attrs: { "aria-hidden": "true" } });
}
