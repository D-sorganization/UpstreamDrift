/** Self-contained print styles. No theme, network font or background ink required. */
export const handoutStyle = `
*{box-sizing:border-box}
body{max-width:52rem;margin:auto;padding:clamp(12px,4vw,36px);color:#132e40;
 background:white;font:15px/1.45 system-ui,sans-serif;overflow-wrap:anywhere;font-variant-numeric:tabular-nums}
header{border-top:5px solid #106762;padding-top:14px;margin-bottom:12px;break-inside:avoid}
h1,h2,p{margin:0}
h1{font-size:clamp(21px,4.2vw,32px);line-height:1.18;letter-spacing:-.03em;margin:7px 0}
h2{font-size:1em;letter-spacing:.01em}
small{font-weight:750;text-transform:uppercase;letter-spacing:.1em;color:#106762}
aside{margin:12px 0;padding:6px 12px;border-left:3px solid #106762;white-space:pre-wrap}
section{display:flex;gap:16px;flex-wrap:wrap;padding:12px 0;border-block:1px solid #a8bbc0}
section p{flex:1;min-width:8rem}
strong{display:block;font-size:1.24em}
article{break-inside:avoid;padding:12px 0;border-bottom:1px solid #b6c8ce}
article div{display:flex;align-items:baseline;justify-content:space-between;flex-wrap:wrap;gap:6px}
article strong{color:#106762}
article.reference strong{color:#895312}
article.focus h2{border-left:3px solid #106762;padding-left:10px}
svg{display:block;width:100%;height:22px;margin:4px 0}
footer,article p,header>p{font-size:.91em;color:#3d5661}
footer{margin-top:12px;break-inside:avoid}
@media print{
 @page{margin:13mm}
 body{max-width:none;padding:0;font-size:10pt}
 h1{font-size:19pt}
 article{padding:8px 0}
 svg{height:16px}
 header{break-after:avoid}
}
`;
