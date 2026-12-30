import { once } from 'node:events';
import { performance } from 'node:perf_hooks';
import { setTimeout as delay } from 'node:timers/promises';
import { get } from 'node:http';
import { buffer } from 'node:stream/consumers';

// The audit URL, browser proxy and sanitized receipt all require this origin.
export const fixtureOrigin = 'http://127.0.0.1:4173';
export const lighthouseFlag = '--lighthouse';
export const portWaitMs = 90_000;
export const fixtureHost = new URL(fixtureOrigin).hostname;

/** Bind both listeners or release our partial reservation before waiting.
 * Never probe a port that belongs to another job. Manual runs fail fast.
 */
export async function bindFixture(server, port, proxy, proxyPort, waitMs = 0) {
  const deadline = performance.now() + waitMs;
  for (;;) {
    try {
      await once(server.listen(port, fixtureHost), 'listening');
      try {
        await once(proxy.listen(proxyPort, fixtureHost), 'listening');
      } catch (error) {
        server.close();
        throw error;
      }
      return;
    } catch (error) {
      const remaining = deadline - performance.now();
      if (error.code !== 'EADDRINUSE' || remaining <= 0) throw error;
      await delay(Math.min(remaining, 500));
      if (performance.now() >= deadline) throw error;
    }
  }
}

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
