import { useEffect, useState, type ReactNode } from 'react';
import * as THREE from 'three';
import { STLLoader } from 'three/examples/jsm/loaders/STLLoader.js';
import { logger } from '@/utils/logger';
import { bladeFinishes } from './materials';
import { Surface } from './Surface';

const urls = import.meta.glob('../../../assets/club_heads/candidates/blade_putter/meshes/*.stl',
  { eager: true, query: '?url&no-inline', import: 'default' }) as Record<string, string>;
type Part = keyof typeof bladeFinishes;

async function loadPart(name: Part) {
  const url = urls[Object.keys(urls).find(path => path.endsWith('/' + name + '.stl'))!];
  if (!url) throw new Error('Missing blade mesh ' + name);
  const geometry = await new STLLoader().loadAsync(url);
  const vertices = geometry.getAttribute('position');
  const uv = new Float32Array(vertices.count * 2);
  for (let i = 0; i < vertices.count; i++) {
    // Staged files are metres, +Z up and -Y face normal. Map to +Y up and +X forward.
    const x = vertices.getX(i), y = vertices.getY(i), z = vertices.getZ(i);
    uv.set([x / 0.1, (z + y * 0.2) / 0.05], i * 2);
    vertices.setXYZ(i, -y, z, -x);
  }
  geometry.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
  geometry.computeVertexNormals();
  return { name, geometry };
}

/** Opt-in staged assembly. Keep the existing proxy until every part is available. */
export function BladePutter({ children, onSettled }: {
  children?: ReactNode;
  /** Called after each load attempt, so the host can say whether the proxy is still shown. */
  onSettled?: (failed: boolean) => void;
}) {
  const [parts, setParts] = useState<Awaited<ReturnType<typeof loadPart>>[]>([]);
  useEffect(() => {
    let live = true;
    const loaded: THREE.BufferGeometry[] = [];
    const names = Object.keys(bladeFinishes) as Part[];
    void Promise.allSettled(names.map(loadPart)).then(results => {
      const ready = results.flatMap(result => result.status === 'fulfilled' ? [result.value] : []);
      const failed = results.flatMap((result, i) =>
        result.status === 'rejected' ? [{ part: names[i], reason: result.reason }] : []);
      if (live && failed.length) {
        logger.warn('Blade preview unavailable; failed parts:', failed);
        onSettled?.(true);
      }
      if (!live || failed.length) {
        ready.forEach(part => part.geometry.dispose());
        return;
      }
      loaded.push(...ready.map(part => part.geometry));
      setParts(ready);
      onSettled?.(false);
    });
    return () => { live = false; loaded.forEach(geometry => geometry.dispose()); };
  }, [onSettled]);
  if (!parts.length) return children;
  return (
    <group name="blade_putter">
      {parts.map(({ name, geometry }) => (
        <mesh key={name} name={name} geometry={geometry} castShadow receiveShadow>
          <Surface kind={bladeFinishes[name]} />
        </mesh>
      ))}
    </group>
  );
}
