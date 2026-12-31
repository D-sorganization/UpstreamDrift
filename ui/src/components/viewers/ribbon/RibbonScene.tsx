import { memo, useEffect, useLayoutEffect, useState } from "react";
import { useThree } from "@react-three/fiber";
import { DoubleSide } from "three";
import type { Sweep } from "./range";
import { createSweep } from "./sweep";

/** Reuse CPU and GPU buffers across seeks. Keep orbit controls mounted. */
export const RibbonScene = memo(function RibbonScene({
  sweep,
  fill,
}: {
  sweep: Sweep;
  fill: boolean;
}) {
  const [buffers] = useState(createSweep);
  const invalidate = useThree((s) => s.invalidate);
  useLayoutEffect(() => {
    buffers.update(sweep);
    invalidate();
  }, [buffers, sweep, invalidate]);
  useEffect(() => buffers.dispose, [buffers]);
  return (
    <group>
      <lineSegments geometry={buffers.bars} frustumCulled={false} renderOrder={1}>
        <lineBasicMaterial
          vertexColors
          transparent
          opacity={0.82}
          depthWrite={false}
          toneMapped={false}
        />
      </lineSegments>
      <mesh geometry={buffers.face} visible={fill} frustumCulled={false}>
        <meshBasicMaterial
          vertexColors
          transparent
          opacity={0.36}
          side={DoubleSide}
          depthWrite={false}
          toneMapped={false}
        />
      </mesh>
      <lineSegments geometry={buffers.rails} frustumCulled={false} renderOrder={1}>
        <lineBasicMaterial vertexColors transparent depthWrite={false} toneMapped={false} />
      </lineSegments>
    </group>
  );
});
