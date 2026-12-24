import { expect, it } from "vitest";
import { parseReportDocument } from "./reportDocument";

const ROW = { label: "Peak Speed", value: 41.5, unit: "m/s" };
const SECTION = { heading: "Speeds", paragraphs: ["One <b>swing</b>."] };
const FILE = { name: "Raw", media_type: "text/csv", href: "a/raw.csv" };
const LINKS = ["./a.csv", "/api/1?name=a:b", "HTTP://a.test/x?b=c:d#e"];
const VALID = {
  schema_version: "report-preview/1",
  title: "Swing Summary",
  sections: [
    SECTION,
    { heading: "Notes", rows: [ROW, { ...ROW, value: "-" }] },
  ],
  artifacts: [FILE, ...LINKS.map((href) => ({ ...FILE, href, size_bytes: 0 }))],
};
const parse = (change: object) => () =>
  parseReportDocument({ ...VALID, ...change });

it("returns every field of a valid document", () => {
  expect(parseReportDocument(VALID)).toEqual(VALID);
});

it("reads null optional fields as absent", () => {
  const row = { label: "Tempo", value: "Smooth" };
  const nulls = { paragraphs: null, rows: [{ ...row, unit: null }] };
  const sections = [{ heading: "A", ...nulls }];
  const artifacts = [{ ...FILE, size_bytes: null }];
  const parsed = parse({ sections, artifacts })();
  expect(parsed.sections).toEqual([{ heading: "A", rows: [row] }]);
  expect(parsed.artifacts).toEqual([FILE]);
});

const rows = (row: object) => ({
  sections: [SECTION, { heading: "B", rows: [{ ...ROW, ...row }] }],
});
const section = (change: object) => ({ sections: [{ ...SECTION, ...change }] });
const file = (change: object) => ({ artifacts: [{ ...FILE, ...change }] });

it.each<[string, object, string]>([
  ["unknown version", { schema_version: "report-preview/2" }, "schema_version"],
  ["blank title", { title: " " }, "title"],
  ["unknown key", { html: "x" }, "html"],
  ["missing sections", { sections: undefined }, "sections"],
  ["null section", { sections: [null] }, "sections[0]"],
  ["blank heading", section({ heading: "" }), "sections[0].heading"],
  ["unknown section key", section({ html: "x" }), "sections[0].html"],
  ["bad paragraph", section({ paragraphs: [1] }), "sections[0].paragraphs[0]"],
  ["NaN value", rows({ value: NaN }), "sections[1].rows[0].value"],
  ["unknown row key", rows({ note: "x" }), "sections[1].rows[0].note"],
  ["blank name", file({ name: "\t" }), "artifacts[0].name"],
  ["missing type", file({ media_type: undefined }), "artifacts[0].media_type"],
  ["unknown file key", file({ onclick: "x" }), "artifacts[0].onclick"],
  ["negative size", file({ size_bytes: -1 }), "artifacts[0].size_bytes"],
  ["fractional size", file({ size_bytes: 1.5 }), "artifacts[0].size_bytes"],
])("rejects a document with a %s", (_name, change, path) => {
  expect(parse(change)).toThrow(TypeError);
  expect(parse(change)).toThrow(`${path} `);
});

it.each([
  "javascript:alert(1)",
  "JaVaScRiPt:alert(1)",
  " javascript:alert(1)",
  "java\nscript:alert(1)",
  "\u0001javascript:alert(1)",
  "\u200bjavascript:alert(1)",
  "data:text/html,x",
  "file:///tmp/x",
  "//example.com/x",
  "/\\example.com/x",
  "https:example.com",
  "https://example.com@other.example/x",
  42,
])("rejects the artifact link %j", (href) => {
  expect(parse(file({ href }))).toThrow(/^artifacts\[0\]\.href /);
});
