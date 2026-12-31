import { MAX_STILLS, playerTime, requireJpeg, type Still } from './captureStill';

const PER_PAGE = 4;

// The offline document carries its own screen and print styles.
const styles = `
*{box-sizing:border-box}
body{font:16px/1.45 system-ui,sans-serif;color:#142f45;background:#edf1f3;margin:0;overflow-wrap:anywhere}
section{margin:1rem auto;max-width:980px;background:white;padding:clamp(16px,4vw,42px)}
header,footer,figcaption div{display:flex;align-items:baseline;justify-content:space-between;gap:10px}
header,footer{font-size:.8rem;color:#446075}
header{padding-bottom:.7rem;border-bottom:2px solid #007064}
header b,strong{color:#007064;letter-spacing:.08em}
h1{font-size:clamp(1.45rem,4vw,2.2rem);line-height:1.1;margin:1.2rem 0}
main{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:26px 20px}
figure{margin:0;break-inside:avoid;min-width:0}
img{display:block;width:100%;height:clamp(225px,37vw,390px);object-fit:contain;background:#121e29}
figcaption div{margin-top:.65rem}
span{font-size:.85rem;font-variant-numeric:tabular-nums;color:#446075;white-space:nowrap}
p{margin:.3rem 0 0;color:#395367}
footer{border-top:1px solid #c6d7df;padding-top:.8rem;margin-top:1.25rem}
@media screen and (max-width:600px){section{margin:0 auto}main{grid-template-columns:1fr}img{height:auto}}
@page{size:portrait;margin:12mm}
@media print{
 body{background:white;font-size:10pt}
 section{padding:0;margin:0;break-after:page}
 section:last-child{break-after:auto}
 h1{margin:4mm 0;font-size:16pt}
 main{gap:5mm}
 img{height:65mm}
 header,footer,span{font-size:8pt}
}
`;

/** Serialize annotations as text nodes. The file needs no script, server or source clip. */
export function sequenceSheet(title: string, frames: readonly Still[]): string {
  if (!frames.length || frames.length > MAX_STILLS) throw new Error('Choose one to eight stills.');
  const doc = document.implementation.createHTMLDocument('Swing sequence');
  doc.documentElement.lang = 'en';
  function add<K extends keyof HTMLElementTagNameMap>(parent: HTMLElement, tag: K, content = '') {
    const node = doc.createElement(tag);
    node.textContent = content;
    parent.append(node);
    return node;
  }
  add(doc.head, 'meta').setAttribute('charset', 'utf-8');
  const policy = add(doc.head, 'meta');
  policy.httpEquiv = 'Content-Security-Policy';
  policy.content = "default-src 'none'; img-src data:; style-src 'unsafe-inline'; base-uri 'none'";
  const viewport = add(doc.head, 'meta');
  viewport.name = 'viewport';
  viewport.content = 'width=device-width, initial-scale=1';
  add(doc.head, 'style', styles);
  for (let offset = 0; offset < frames.length; offset += PER_PAGE) {
    const page = add(doc.body, 'section');
    const top = add(page, 'header');
    add(top, 'b', 'SWING SEQUENCE');
    add(
      top,
      'span',
      `UpstreamDrift   /   ${1 + offset / PER_PAGE} of ${Math.ceil(frames.length / PER_PAGE)}`,
    );
    add(page, 'h1', title.trim() || 'Practice notes');
    const grid = add(page, 'main');
    frames.slice(offset, offset + PER_PAGE).forEach((frame, i) => {
      const tile = add(grid, 'figure');
      const image = add(tile, 'img');
      image.src = requireJpeg(frame.jpeg);
      image.alt = 'Swing at ' + playerTime(frame.time);
      const caption = add(tile, 'figcaption');
      const row = add(caption, 'div');
      const name = add(row, 'b');
      add(name, 'strong', String(offset + i + 1).padStart(2, '0') + '  ');
      name.append(frame.label.trim() || 'Position');
      add(row, 'span', playerTime(frame.time));
      if (frame.cue.trim()) add(caption, 'p', frame.cue.trim());
    });
    add(
      page,
      'footer',
      'Coach selections in player time. Stills show the original video without overlays.',
    );
  }
  return '<!doctype html>' + doc.documentElement.outerHTML;
}
