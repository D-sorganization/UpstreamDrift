/**
 * Input document of the shared `report_preview` viewer (#17289).
 *
 * All text is plain text. Unknown keys, unknown versions, blank strings and
 * artifact links that are not relative or `http(s)` are errors, not guesses.
 */

export const REPORT_SCHEMA_VERSION = "report-preview/1";

export type ReportRow = {
  label: string;
  value: string | number;
  unit?: string;
};
export type ReportSection = {
  heading: string;
  paragraphs?: string[];
  rows?: ReportRow[];
};
export type ReportArtifact = {
  name: string;
  media_type: string;
  href: string;
  size_bytes?: number;
};
export type ReportDocument = {
  schema_version: typeof REPORT_SCHEMA_VERSION;
  title: string;
  sections: ReportSection[];
  artifacts: ReportArtifact[];
};

// Browsers drop or rewrite these before they read the scheme of a link.
const UNSAFE_CHARACTER = /[\s\\\p{C}]/u;
// http(s) with a host and no user info, or a path whose first segment has no
// colon (so it cannot be a scheme) and which does not start with `//`.
const SAFE_LINK = /^(?:https?:\/\/[^/?#@]+|(?!\/\/)[^:/?#]*)(?:[/?#]|$)/i;

/** Checks one untrusted value; `path` names it in the error message. */
type Parser<T> = (value: unknown, path: string) => T;

function fail(path: string, problem: string): never {
  throw new TypeError(`${path} ${problem}`);
}

function check<T>(ok: (value: unknown) => boolean, rule: string): Parser<T> {
  return (value, path) => (ok(value) ? (value as T) : fail(path, rule));
}

const isText = (value: unknown): value is string =>
  typeof value === "string" && value.trim() !== "";
const isLink = (value: unknown) =>
  isText(value) && !UNSAFE_CHARACTER.test(value) && SAFE_LINK.test(value);

const text = check<string>(isText, "must be a non-blank string");
const link = check<string>(isLink, "must be a relative path or http(s) link");
const scalar = check<string | number>(
  (value) => isText(value) || Number.isFinite(value),
  "must be a non-blank string or a finite number",
);
const size = check<number>(
  (value) => Number.isSafeInteger(value) && Number(value) >= 0,
  "must be a non-negative integer",
);
const version = check<typeof REPORT_SCHEMA_VERSION>(
  (value) => value === REPORT_SCHEMA_VERSION,
  `must be "${REPORT_SCHEMA_VERSION}"`,
);

function optional<T>(parse: Parser<T>): Parser<T | undefined> {
  return (value, path) => (value == null ? undefined : parse(value, path));
}

function list<T>(parse: Parser<T>): Parser<T[]> {
  return (value, path) =>
    Array.isArray(value)
      ? value.map((item, index) => parse(item, `${path}[${index}]`))
      : fail(path, "must be an array");
}

/** An object with exactly the fields of `shape`; the root has an empty path. */
function record<T>(shape: { [K in keyof T]-?: Parser<T[K]> }): Parser<T> {
  return (value, path) => {
    if (typeof value !== "object" || value === null || Array.isArray(value)) {
      return fail(path || "document", "must be an object");
    }
    const at = (key: string) => (path ? `${path}.${key}` : key);
    const known = Object.keys(shape);
    const extra = Object.keys(value).find((key) => !known.includes(key));
    if (extra !== undefined) fail(at(extra), "is not a known field");
    const raw = value as Record<string, unknown>;
    const fields = Object.entries<Parser<unknown>>(shape);
    return Object.fromEntries(
      fields.map(([key, parse]) => [key, parse(raw[key], at(key))]),
    ) as T;
  };
}

const row = record<ReportRow>({
  label: text,
  value: scalar,
  unit: optional(text),
});
const section = record<ReportSection>({
  heading: text,
  paragraphs: optional(list(text)),
  rows: optional(list(row)),
});
const artifact = record<ReportArtifact>({
  name: text,
  media_type: text,
  href: link,
  size_bytes: optional(size),
});
const report = record<ReportDocument>({
  schema_version: version,
  title: text,
  sections: list(section),
  artifacts: list(artifact),
});

/**
 * Validate an untrusted document; optional fields may be absent or null.
 * Throws a TypeError naming the first offending field.
 */
export function parseReportDocument(value: unknown): ReportDocument {
  return report(value, "");
}
