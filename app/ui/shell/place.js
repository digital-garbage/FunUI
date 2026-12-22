// A feature's own nodes inside a row it shares with others: drawn again in the same spot, never moved to the end.
export function inPlace(host) {
  let mine = [];
  const mark = host.ownerDocument.createComment("");       // keeps the spot while there is nothing to show
  host.append(mark);
  return (...next) => {
    if (mine.length === next.length && mine.length && mine.every((n, i) => n === next[i] && n.parentNode === host)) return;          // the same row again
    if (mine.length === next.length && mine.length) mine.forEach((n, i) => n.replaceWith(next[i]));
    else {
      if (mark.parentNode !== host) host.append(mark);
      mark.before(...next);
      mine.forEach((n) => { if (!next.includes(n)) n.remove(); });
    }
    mine = next;
  };
}

/** A note that comes and goes in a row of buttons: always after every button, so none of them moves for it. */
export const noteLast = (node) => { node.style.order = "1"; return node; };
