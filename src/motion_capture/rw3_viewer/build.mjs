/** Bundle the reviewed core verbatim, without a CDN, fetch or file:// imports. */
import { lstatSync, readFileSync, readlinkSync, realpathSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const UTF8_DECODER = new TextDecoder('utf-8', { fatal: true });
const BUNDLE_MARKER = '<!-- bundle -->';

const isWithinBase = (realBase, candidate) => {
  const rel = path.relative(realBase, candidate);
  return rel !== '' && rel !== '..' && !rel.startsWith('..' + path.sep) && !path.isAbsolute(rel);
};

/** Resolve targetPath via its nearest existing realpath ancestor to catch symlink escapes. */
function resolveRealWithAncestors(targetPath) {
  const tail = [];
  for (let cur = targetPath; ; ) {
    try { return path.join(realpathSync(cur), ...tail); } catch (err) {
      if (err?.code !== 'ENOENT') throw err;
      const parent = path.dirname(cur);
      if (parent === cur) return targetPath;
      tail.unshift(path.basename(cur));
      cur = parent;
    }
  }
}

/** Precondition: outputPath stays inside resolved baseDir without '..' traversal or symlink escape. */
export function resolveSafeOutputPath(outputPath, baseDir = process.cwd()) {
  if (typeof outputPath !== 'string' || !outputPath.trim() || outputPath.includes('\0')) {
    throw new Error('Invalid RW3 viewer output path: expected a non-empty path without NUL bytes.');
  }
  if (outputPath.split(/[\\/]+/).includes('..')) {
    throw new Error(`Refusing RW3 viewer output path traversal ('..'): ${outputPath}`);
  }
  const realBase = realpathSync(path.resolve(baseDir));
  const candidate = path.resolve(realBase, outputPath);
  const resolvedParent = resolveRealWithAncestors(path.dirname(candidate));
  const resolvedTarget = path.join(resolvedParent, path.basename(candidate));
  if (!isWithinBase(realBase, resolvedTarget)) {
    throw new Error(`Refusing RW3 viewer output path outside base directory '${realBase}': ${outputPath}`);
  }
  try {
    const stat = lstatSync(resolvedTarget);
    if (stat.isDirectory()) throw new Error(`Refusing RW3 viewer output directory target: ${outputPath}`);
    if (stat.isSymbolicLink()) {
      const linkDest = resolveRealWithAncestors(path.resolve(resolvedParent, readlinkSync(resolvedTarget)));
      if (!isWithinBase(realBase, linkDest)) {
        throw new Error(`Refusing RW3 viewer output symlink escaping base directory '${realBase}': ${outputPath}`);
      }
    }
  } catch (err) {
    if (err?.code !== 'ENOENT') throw err;
  }
  return resolvedTarget;
}

/** Precondition: source file exists under sourceDir and decodes strictly as valid UTF-8. */
export function readSourceUtf8(sourceDir, fileName) {
  const fullPath = path.join(sourceDir, fileName);
  let raw;
  try { raw = readFileSync(fullPath); } catch (err) {
    const kind = err?.code === 'ENOENT' ? 'Missing required' : 'Cannot read';
    throw new Error(`${kind} RW3 viewer source file '${fileName}' at '${fullPath}': ${err?.message ?? err}`, { cause: err });
  }
  try { return UTF8_DECODER.decode(raw); } catch (err) {
    throw new Error(`Invalid UTF-8 encoding in RW3 viewer source file '${fileName}' at '${fullPath}': ${err?.message ?? err}`, { cause: err });
  }
}

export function buildViewerHtml({ sourceDir = path.dirname(fileURLToPath(import.meta.url)), outputPath = 'rw3_viewer.html', baseDir = process.cwd() } = {}) {
  const safeOut = resolveSafeOutputPath(outputPath, baseDir);
  const script = ['core.mjs', 'traces_rail.mjs', 'viewer.mjs'].map((name) => readSourceUtf8(sourceDir, name)).join('\n');
  if (/<\/script/i.test(script)) throw new Error('Unsafe inline script boundary');
  const template = readSourceUtf8(sourceDir, 'viewer.html');
  if (!template.includes(BUNDLE_MARKER)) throw new Error(`RW3 viewer template 'viewer.html' in '${sourceDir}' is missing '${BUNDLE_MARKER}'.`);
  writeFileSync(safeOut, template.replace(BUNDLE_MARKER, () => `<script type="module">\n${script}\n</script>`), 'utf8');
  return safeOut;
}

const isDirectRun = () => {
  if (!process.argv[1]) return false;
  try { return realpathSync(process.argv[1]) === realpathSync(fileURLToPath(import.meta.url)); }
  catch { return path.resolve(process.argv[1]) === path.resolve(fileURLToPath(import.meta.url)); }
};
if (isDirectRun()) buildViewerHtml({ outputPath: process.argv[2] || 'rw3_viewer.html', baseDir: process.cwd() });
