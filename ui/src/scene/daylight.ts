import * as THREE from 'three';

export const daylight = {
  'crisp-morning': {
    sun: [4, 6, 3], color: '#fff3d7', sky: '#5895d4', horizon: '#dceaf3',
    intensity: 2.55, exposure: 1.05, ibl: 0.82,
  },
  'golden-hour': {
    sun: [-6, 2.2, 3], color: '#ffb466', sky: '#687eb2', horizon: '#ffbb82',
    intensity: 3.15, exposure: 1.12, ibl: 0.74,
  },
} as const;
export type LightingPreset = keyof typeof daylight;

// Linear HDR panorama. Three prefilters the equirectangular map for IBL.
// The broad solar lobe drives reflections, the matching key casts shadows.
export function skyMap(preset: LightingPreset) {
  const p = daylight[preset];
  const sun = new THREE.Vector3(...p.sun).normalize();
  const tint = new THREE.Color(p.color);
  const sky = new THREE.Color(p.sky);
  const horizon = new THREE.Color(p.horizon);
  const ground = new THREE.Color('#68745a');
  const ray = new THREE.Vector3();
  const color = new THREE.Color();
  const width = 256, height = 128;
  const pixels = new Float32Array(width * height * 4);
  for (let row = 0; row < height; row++) {
    const lat = Math.PI * ((row + 0.5) / height - 0.5);
    for (let col = 0; col < width; col++) {
      const lon = 2 * Math.PI * ((col + 0.5) / width - 0.5);
      ray.set(Math.cos(lat) * Math.cos(lon), Math.sin(lat), Math.cos(lat) * Math.sin(lon));
      color.copy(horizon).lerp(ray.y < 0 ? ground : sky, Math.sqrt(Math.abs(ray.y)));
      const cosine = Math.max(0, ray.dot(sun));
      const glow = 0.65 * cosine ** 12 + 24 * cosine ** 720;
      const i = (row * width + col) * 4;
      pixels[i] = color.r + tint.r * glow;
      pixels[i + 1] = color.g + tint.g * glow;
      pixels[i + 2] = color.b + tint.b * glow;
      pixels[i + 3] = 1;
    }
  }
  const map = new THREE.DataTexture(pixels, width, height, THREE.RGBAFormat, THREE.FloatType);
  map.mapping = THREE.EquirectangularReflectionMapping;
  map.magFilter = map.minFilter = THREE.LinearFilter;
  map.needsUpdate = true;
  return map;
}

export function contactOpacity(clearance: number) {
  return 0.68 * (1 - THREE.MathUtils.smoothstep(clearance, 0, 0.1));
}
