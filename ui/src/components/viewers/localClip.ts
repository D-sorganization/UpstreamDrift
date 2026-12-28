/** A local file stays in the browser. Apply the same limit to both clips. */
export async function readLocalClip(file: File): Promise<unknown> {
  if (file.size > 32 * 1024 * 1024) {
    throw new RangeError("Choose a clip of 32 MiB or less.");
  }
  try {
    return JSON.parse(await file.text());
  } catch {
    throw new TypeError("Cannot read the clip. Choose a valid JSON file.");
  }
}
