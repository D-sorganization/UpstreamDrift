import { get } from 'node:http';
import { buffer } from 'node:stream/consumers';

// The audit URL, browser proxy and sanitized receipt all require this origin.
export const fixtureOrigin = 'http://127.0.0.1:4173';
export const lighthouseFlag = '--lighthouse';

export function fixturePort(args, inheritedPort) {
  const port = new URL(fixtureOrigin).port;
  return Number(args.includes(lighthouseFlag) ? port : inheritedPort ?? port);
}

/** Check the same route Chrome will take. Never log the response body. */
export async function verifyFixture(proxyPort, origin, expected) {
  const response = await new Promise((resolve, reject) => {
    const request = get({
      hostname: '127.0.0.1',
      port: proxyPort,
      path: origin + '/',
      headers: { host: new URL(origin).host },
      signal: AbortSignal.timeout(5000),
      agent: false,
    }, resolve);
    request.on('error', reject);
  });
  const actual = await buffer(response);
  if (response.statusCode !== 200) {
    throw new Error('Dashboard through loopback proxy returned HTTP ' + response.statusCode);
  }
  if (!expected.length || !actual.equals(expected)) {
    throw new Error('Loopback proxy returned unexpected dashboard content');
  }
}
