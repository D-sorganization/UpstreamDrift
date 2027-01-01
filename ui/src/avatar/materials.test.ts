import { describe, expect, it } from 'vitest';
import { RepeatWrapping } from 'three';
import { bladeFinishes, finish, surfaceMaps } from './materials';

describe('course materials', () => {
  it('keeps skin dielectric, cloth soft and metals directional', () => {
    expect(finish('skin').metalness).toBe(0);
    expect(finish('skin').roughness).toBeGreaterThan(0.4);
    expect(finish('polo').sheen).toBeGreaterThan(0);
    expect(finish('titanium').anisotropy).toBeGreaterThan(0);
    expect(finish('milled').metalness).toBeGreaterThan(0.9);
    expect(finish('carbon').clearcoat).toBeGreaterThan(0);
  });

  it('generates deterministic, tileable microgeometry and separate turf albedo', () => {
    const textures = ['polo', 'carbon', 'turf', 'green', 'milled'] as const;
    const samples = textures.map(name => {
      const maps = surfaceMaps(name);
      expect(maps.normalMap.wrapS).toBe(RepeatWrapping);
      const data = maps.normalMap.image.data!;
      expect(data[2]).toBeGreaterThan(180);
      expect(new Set(data).size).toBeGreaterThan(6);
      return data.slice(0, 256).join(',');
    });
    expect(new Set(samples).size).toBe(textures.length);
    expect(surfaceMaps('green').map).toBeDefined();
    expect(surfaceMaps('polo').normalMap.image.data!.slice(0, 256).join(',')).toBe(samples[0]);
  });

  it('assigns a finish to every staged blade part, leaving the driver alone', () => {
    const files = import.meta.glob('../../../assets/club_heads/candidates/blade_putter/meshes/*.stl');
    expect(Object.keys(files)).toHaveLength(7);
    for (const path of Object.keys(files)) {
      expect(Object.keys(bladeFinishes)).toContain(path.split('/').pop()?.replace('.stl', ''));
    }
    expect(bladeFinishes.cnc_milled_putter_face).toBe('milled');
  });
});
