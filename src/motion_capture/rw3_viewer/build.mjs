/** Bundle the reviewed core verbatim, without a CDN, fetch or file:// imports. */
import {readFileSync, writeFileSync} from 'node:fs';

const read = name => readFileSync(new URL(name, import.meta.url), 'utf8');
const script = read('core.mjs') + '\n' + read('viewer.mjs');
if (/<\/script/i.test(script)) throw new Error('Unsafe inline script boundary');
writeFileSync(process.argv[2] || 'rw3_viewer.html',
  read('viewer.html').replace('<!-- bundle -->', () => '<script type="module">\n' + script + '\n</script>'));
