import { useEffect, useMemo } from 'react';
import { finish, surfaceMaps, type Finish } from './materials';

export function Surface({ kind, color }: { kind: Finish; color?: string }) {
  const maps = useMemo(() => {
    switch (kind) {
      case 'polo': case 'trousers': case 'green': case 'turf':
      case 'titanium': case 'brushed': case 'carbon': case 'milled':
        return surfaceMaps(kind);
    }
  }, [kind]);
  useEffect(() => () => {
    maps?.normalMap.dispose();
    maps?.map?.dispose();
  }, [maps]);
  return <meshPhysicalMaterial {...finish(kind)} {...maps} color={color ?? finish(kind).color} />;
}
