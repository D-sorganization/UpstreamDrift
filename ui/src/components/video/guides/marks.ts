import { angleAt, lineTilt, span, type Point } from './geometry';

export const TOOLS = ['Line', 'Circle', 'Angle'] as const;
export type Tool = (typeof TOOLS)[number];
export interface Mark {
  tool: Tool;
  points: Point[];
  colour: string;
}

export function description({ tool, points: [a, b, c] }: Mark) {
  switch (tool) {
    case 'Line':
      return `Line · ${lineTilt(a, b)?.toFixed(1)}° to horizontal`;
    case 'Circle':
      return `Circle · ${span(a, b).toFixed(1)} px radius`;
    case 'Angle':
      return `Angle · ${angleAt(a, b, c)?.toFixed(1)}°`;
  }
}
