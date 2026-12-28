import type { ActuatorInfo, ActuatorPanelResponse } from '@/api/generated/types';

export type ActuatorPanelState = Required<ActuatorPanelResponse>;

function isDescriptor(input: unknown): input is ActuatorInfo {
  if (!input || typeof input !== 'object') return false;
  const item = input as Partial<ActuatorInfo>;
  return typeof item.index === 'number' &&
    Number.isSafeInteger(item.index) && item.index >= 0 &&
    typeof item.name === 'string' && typeof item.control_type === 'string' &&
    typeof item.units === 'string' && typeof item.joint_type === 'string' &&
    Number.isFinite(item.value) && Number.isFinite(item.min_value) &&
    Number.isFinite(item.max_value);
}

/** Validate the whole response before binding a slider to an actuator index. */
export function isActuatorState(input: unknown): input is ActuatorPanelState {
  if (!input || typeof input !== 'object') return false;
  const panel = input as Partial<ActuatorPanelResponse>;
  if (!Array.isArray(panel.actuators) ||
      panel.n_actuators !== panel.actuators.length ||
      typeof panel.engine_name !== 'string' ||
      !Array.isArray(panel.available_control_types) ||
      !panel.available_control_types.every((kind) => typeof kind === 'string')) {
    return false;
  }
  const seen = new Set<number>();
  for (const item of panel.actuators) {
    if (!isDescriptor(item) || seen.has(item.index)) return false;
    seen.add(item.index);
  }
  return true;
}
