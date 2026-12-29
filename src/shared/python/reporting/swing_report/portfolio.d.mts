/** Draws page data from `build_portfolio` (portfolio.py) into `root`. */
export function mountPortfolio(
  root: HTMLElement,
  page: object,
  options?: { links?: boolean; dark?: boolean },
): () => void;
