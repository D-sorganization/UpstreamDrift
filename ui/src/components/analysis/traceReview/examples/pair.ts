import { parseClip } from '../traceSamples';
import driver from './driver.json';
import iron from './iron.json';

// Use the same validation as a local file, in a chunk requested only by the example button.
export const driverTrial = { name: 'Driver', raw: driver, clip: parseClip(driver) };
export const ironTrial = { name: 'Iron', raw: iron, clip: parseClip(iron) };
