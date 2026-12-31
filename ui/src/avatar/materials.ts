import * as THREE from 'three';

const finishes = {
  // A warm, broad grazing lobe approximates diffuse skin scatter at game cost.
  skin: { color: '#cc8c70', metalness: 0, roughness: 0.52, sheen: 0.27,
    sheenColor: '#ff9370', sheenRoughness: 0.88, specularIntensity: 0.38 },
  polo: { color: '#176b85', roughness: 0.72, sheen: 0.54,
    sheenColor: '#87cbdb', sheenRoughness: 0.76 },
  trousers: { color: '#263343', roughness: 0.81, sheen: 0.32,
    sheenColor: '#78889c', sheenRoughness: 0.9 },
  turf: { color: '#65934c', roughness: 0.91 },
  green: { color: '#78a951', roughness: 0.84 },
  titanium: { color: '#b9c1c9', roughness: 0.32, anisotropy: 0.56, metalness: 0.96 },
  carbon: { color: '#303943', roughness: 0.41, metalness: 0.22,
    clearcoat: 0.76, clearcoatRoughness: 0.23 },
  milled: { color: '#d5d7dc', roughness: 0.25, anisotropy: 0.66, metalness: 0.98 },
  brushed: { color: '#b7b9b9', roughness: 0.39, anisotropy: 0.43, metalness: 0.95 },
  chrome: { color: '#e1e5eb', roughness: 0.18, metalness: 1 },
  enamel: { color: '#f5f4ea', roughness: 0.24, clearcoat: 0.4 },
  polymer: { color: '#191c1f', roughness: 0.56 },
  tungsten: { color: '#555558', roughness: 0.44, metalness: 0.9 },
} satisfies Record<string, THREE.MeshPhysicalMaterialParameters>;

export type Finish = keyof typeof finishes;
export function finish<K extends Finish>(key: K) { return finishes[key]; }

export const bladeFinishes = {
  brushed_303_stainless: 'brushed',
  chrome_stepped_shaft: 'chrome',
  cnc_milled_putter_face: 'milled',
  enamel_sightline_white: 'enamel',
  polymer_ferrule_black: 'polymer',
  recessed_groove_dark: 'polymer',
  tungsten_sole_weight: 'tungsten',
} as const satisfies Record<string, Finish>;

const size = 128;
const tau = Math.PI * 2;

function tile(data: Uint8Array<ArrayBuffer>, repeat: number) {
  const texture = new THREE.DataTexture(data, size, size);
  texture.wrapS = texture.wrapT = THREE.RepeatWrapping;
  texture.magFilter = THREE.LinearFilter;
  texture.minFilter = THREE.LinearMipmapLinearFilter;
  texture.generateMipmaps = true;
  texture.repeat.set(repeat, repeat);
  texture.anisotropy = 2;
  texture.needsUpdate = true;
  return texture;
}

/** Differentiate a periodic height field. Mip levels suppress distant shimmer. */
export function surfaceMaps(key: Finish) {
  const heights = new Float32Array(size * size);
  const normals = new Uint8Array(heights.length * 4);
  const albedo = new Uint8Array(normals.length);
  const grass = key === 'green' || key === 'turf';
  const weave = key === 'polo' || key === 'trousers';
  let seed = 71;
  for (let i = 0; i < heights.length; i++) {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    const noise = seed / 4294967296;
    const u = tau * (i % size) / size, v = tau * Math.floor(i / size) / size;
    const twill = Math.sin(8 * (u + v)) * Math.cos(16 * (u - v));
    if (grass) {
      heights[i] = (noise - 0.5) * (key === 'green' ? 0.23 : 0.5);
    } else if (weave) {
      heights[i] = 0.17 * Math.sin(16 * u) * Math.cos(16 * v);
    } else if (key === 'carbon') {
      heights[i] = 0.22 * twill;
    } else if (key === 'milled') {
      heights[i] = 0.24 * Math.sin(24 * v + 2 * Math.cos(u));
    } else {
      heights[i] = 0.08 * Math.sin(33 * v + 0.4 * Math.sin(u)) + noise * 0.024;
    }
    const brightness = grass ? 0.83 + 0.09 * Math.sin(u) + 0.12 * (noise - 0.5)
      : 0.7 + 0.29 * twill;
    const shade = Math.round(255 * brightness);
    albedo.set([shade, shade, shade, 255], i * 4);
  }
  const at = (x: number, y: number) => heights[((y + size) % size) * size + (x + size) % size];
  for (let i = 0; i < heights.length; i++) {
    const x = i % size, y = Math.floor(i / size);
    const dx = at(x - 1, y) - at(x + 1, y);
    const dy = at(x, y - 1) - at(x, y + 1);
    const scale = 127 / Math.hypot(dx, dy, 1);
    normals.set([128 + dx * scale, 128 + dy * scale, 128 + scale, 255], i * 4);
  }
  const repeat = grass ? (key === 'turf' ? 30 : 0.6) : weave ? 18 : key === 'carbon' ? 5 : 3;
  return {
    normalMap: tile(normals, repeat),
    map: grass || key === 'carbon' ? tile(albedo, repeat) : null,
  };
}
