import { useState } from 'react';
import { Select } from '@/components/ui/Select';
import { Button } from '@/components/ui/Button';
import { commonMarkers, commonWindow } from './stance';
import { useOpticalSource } from './useOpticalSource';
import { OpticalSource } from './OpticalSource';
import { ComparisonPlayer } from './ComparisonPlayer';

export function OpticalLab() {
  const reference = useOpticalSource('Reference'),
    player = useOpticalSource('Player');
  const [collapsed, setCollapsed] = useState(false);
  const [paired, setPaired] = useState(false);
  const [smooth, setSmooth] = useState(true);
  const [yaw, setYaw] = useState(0);
  const [pitch, setPitch] = useState(0);
  const [opacity, setOpacity] = useState(0.75);
  const [preferred, setPreferred] = useState('LWristTop');
  const a = reference.registered,
    b = player.registered,
    i = reference.index,
    j = player.index;
  const markers = a && b ? commonMarkers(a, b) : [];
  const marker = markers.includes(preferred) ? preferred : markers[0];
  const limits = a && b ? commonWindow(a, i, b, j) : null;
  return (
    <div className="space-y-4">
      {a && b && (
        <Button
          variant="secondary"
          size="sm"
          aria-expanded={!collapsed}
          onClick={() => setCollapsed(!collapsed)}
        >
          {collapsed ? 'Show alignment' : 'Hide alignment'}
        </Button>
      )}
      <div hidden={Boolean(a && b && collapsed)} className="space-y-3">
        <p className="text-sm text-token-muted">
          Choose two local TRC files with LAnkleOut and RAnkleOut markers. Use a planted stance frame for
          each recording. Move each zero slider to the same swing event. Files stay on this device.
        </p>
        <div className="grid gap-2 md:grid-cols-2">
          <OpticalSource source={reference} />
          <OpticalSource source={player} />
        </div>
      </div>
      {a &&
        b &&
        (!limits ? (
          <p role="alert">These zero frames have no shared time interval. Move one of the anchors.</p>
        ) : (
          <>
            <div className="flex flex-wrap items-center gap-2 text-xs">
              <Select
                inputSize="sm"
                aria-label="View layout"
                value={paired ? 'paired' : 'overlay'}
                onChange={(e) => setPaired(e.target.value === 'paired')}
              >
                <option value="overlay">Overlay</option>
                <option value="paired">Side by side</option>
              </Select>
              <Select
                inputSize="sm"
                className="max-w-full"
                aria-label="Shared marker"
                value={marker}
                onChange={(e) => setPreferred(e.target.value)}
              >
                {markers.map((name) => (
                  <option key={name} value={name}>
                    {name}
                  </option>
                ))}
              </Select>
              <label className="flex items-center gap-1">
                <input type="checkbox" checked={smooth} onChange={(e) => setSmooth(e.target.checked)} />
                Smooth playback
              </label>
              {!paired && (
                <label className="flex items-center gap-1">
                  A opacity
                  <input
                    className="w-20 touch-target"
                    type="range"
                    min=".15"
                    max="1"
                    step=".05"
                    value={opacity}
                    onChange={(e) => setOpacity(Number(e.target.value))}
                  />
                </label>
              )}
            </div>
            <div className="rounded-lg bg-[#101f31] p-3 text-white">
              <ComparisonPlayer
                key={reference.key + '_' + player.key}
                pair={{ a, b, i, j, limits }}
                settings={{ paired, smooth, marker, yaw, pitch, opacity }}
              />
            </div>
            <div className="flex flex-wrap items-center gap-2 text-xs">
              <Button
                size="sm"
                variant="secondary"
                onClick={() => {
                  setYaw(0);
                  setPitch(0);
                }}
              >
                Front
              </Button>
              <Button
                size="sm"
                variant="secondary"
                onClick={() => {
                  setYaw(90);
                  setPitch(0);
                }}
              >
                Right
              </Button>
              <Button
                size="sm"
                variant="secondary"
                onClick={() => {
                  setYaw(0);
                  setPitch(90);
                }}
              >
                Overhead
              </Button>
              <label className="flex items-center gap-1">
                Orbit {yaw}°
                <input
                  aria-label="Viewing angle"
                  type="range"
                  className="w-28 touch-target"
                  min={-180}
                  max={180}
                  value={yaw}
                  onChange={(e) => setYaw(Number(e.target.value))}
                />
              </label>
              <label className="flex items-center gap-1">
                Elevation {pitch}°
                <input
                  aria-label="Viewing elevation"
                  type="range"
                  className="w-28 touch-target"
                  min={0}
                  max={90}
                  value={pitch}
                  onChange={(e) => setPitch(Number(e.target.value))}
                />
              </label>
            </div>
            <p className="text-xs text-token-muted">
              The plane passes through the stance ankle midpoint. Right follows the ankle line. Forward
              points toward the toes. The 3D separation includes body size and marker placement. Lines
              join surface markers. The dotted guide joins the wrist midpoint to the shaft cluster. The
              head outline marks the head cluster. Missing observations hide affected parts.
            </p>
          </>
        ))}
    </div>
  );
}
