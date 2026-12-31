import { describe, expect, it } from 'vitest';
import { EquirectangularReflectionMapping } from 'three';
import { skyMap, contactOpacity } from './daylight';

describe('daylight calibration', () => {
  it('retains HDR highlights and shifts the sun from neutral to amber', () => {
    const morning = skyMap('crisp-morning');
    const evening = skyMap('golden-hour');
    const peak = (texture: typeof morning) => {
      expect(texture.mapping).toBe(EquirectangularReflectionMapping);
      const pixels = texture.image.data;
      if (!pixels) throw new Error("No radiance data");
      let i = 0;
      for (let j = 4; j < pixels.length; j += 4) if (pixels[j] > pixels[i]) i = j;
      expect(pixels[i]).toBeGreaterThan(5);
      return pixels[i + 2] / pixels[i];
    };
    expect(peak(evening)).toBeLessThan(peak(morning) * 0.6);
  });

  it('fades contact continuously as soles or the ball lift', () => {
    expect(contactOpacity(-0.01)).toEqual(contactOpacity(0));
    expect(contactOpacity(0.025)).toBeLessThan(contactOpacity(0));
    expect(contactOpacity(0.025)).toBeGreaterThan(0);
    expect(contactOpacity(0.12)).toBe(0);
  });
});
