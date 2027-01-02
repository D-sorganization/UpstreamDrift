export function studioLights(THREE, group, bounds, floor) {
  const box = bounds.clone();
  if (box.isEmpty()) box.expandByPoint(new THREE.Vector3(0, 0, floor));
  box.min.z = Math.min(box.min.z, floor);
  const center = box.getCenter(new THREE.Vector3());
  // The bounding sphere encloses every pose in light space. Include mesh thickness.
  const r = Math.max(1, box.getSize(new THREE.Vector3()).length() / 2 + 0.35);
  const fill = new THREE.HemisphereLight(0xe2f1ff, 0x9fa6ae, 0.95);
  fill.position.set(0, 0, 1);
  const key = new THREE.DirectionalLight(0xfff1dc, 1.05);
  key.name = 'Key';
  key.position.set(0.8, -0.6, 1.6).setLength(3 * r).add(center);
  key.target.position.copy(center);
  key.castShadow = true;
  key.shadow.mapSize.set(1024, 1024);
  key.shadow.normalBias = 0.002;
  Object.assign(key.shadow.camera, { left: -r, right: r, top: r, bottom: -r, near: r, far: 5 * r });
  key.shadow.camera.updateProjectionMatrix();
  const ground = new THREE.Mesh(new THREE.PlaneGeometry(4 * r, 4 * r), new THREE.ShadowMaterial({ opacity: 0.48 }));
  ground.name = 'Floor';
  // Painted first and without depth: a swung club may pass below the floor and stays visible.
  ground.material.depthWrite = false; ground.renderOrder = -1;
  ground.position.copy(center).setZ(floor);
  ground.receiveShadow = true;
  group.add(fill, key, key.target, ground);
  return { key, fill, ground };
}

/** Light the studio for a backdrop spec: same two lights, and no shadow floor over a fairway. */
export function applyBackdropLighting({ key, fill, ground }, { lighting, fairway }) {
  key.intensity = lighting.sunIntensity;
  fill.intensity = lighting.hemisphereIntensity;
  ground.visible = !fairway.visible;
}
