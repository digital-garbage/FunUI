// A feature's own nodes inside a row it shares with others: drawn again in the same spot, never moved to the end.
export function inPlace(host) {
  let mine = [];
  return (...next) => {
    if (mine.length === next.length && mine.length) mine.forEach((n, i) => n.replaceWith(next[i]));
    else {
      const mark = mine.find((n) => n.parentNode === host);
      if (mark) mark.before(...next); else host.append(...next);
      mine.forEach((n) => { if (!next.includes(n)) n.remove(); });
    }
    mine = next;
  };
}

/** A note that comes and goes in a row of buttons: always after every button, so none of them moves for it. */
export const noteLast = (node) => { node.style.order = "1"; return node; };
