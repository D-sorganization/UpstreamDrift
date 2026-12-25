import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ApiHttpError } from "./fetch";
import { cancelToolRun, fetchToolRun, inputErrors, parseToolRun, startToolRun } from "./toolRuns";
import { exampleRun } from "@/test/toolContractExample";

describe("parseToolRun (#17335)", () => {
  it.each(["pending", "running", "completed", "failed", "cancelled"])("accepts a %s run", (status) => {
    expect(parseToolRun(exampleRun({ status }))).toEqual(exampleRun({ status }));
  });

  it.each<[string, Record<string, unknown>, RegExp]>([
    ["unknown status", { status: "paused" }, /status/],
    ["missing key", { input_digest: undefined }, /input_digest/],
    ["unknown key", { extra: 1 }, /extra/],
    ["text progress", { progress_percent: "5" }, /progress_percent/],
    ["out-of-range progress", { progress_percent: 105 }, /progress_percent/],
    ["numeric error", { error: 5 }, /error/],
    ["list results", { results: [] }, /results/],
  ])("refuses %s", (_name, change, message) => {
    expect(() => parseToolRun(exampleRun(change))).toThrow(message);
  });
});

describe("tool run requests", () => {
  const fetchMock = vi.fn<typeof fetch>();
  beforeEach(() => {
    fetchMock.mockReset().mockImplementation(async () => Response.json(exampleRun({ tool_id: "a/b", run_id: "r/1" })));
    vi.stubGlobal("fetch", fetchMock);
  });
  afterEach(() => vi.unstubAllGlobals());

  it.each<[string, () => Promise<unknown>, string, string | undefined]>([
    ["start", () => startToolRun("a/b", { n: 1 }), "", "POST"],
    ["fetch", () => fetchToolRun("a/b", "r/1"), "/r%2F1", undefined],
    ["cancel", () => cancelToolRun("a/b", "r/1"), "/r%2F1/cancel", "POST"],
  ])("%s encodes the path", async (_name, call, tail, method) => {
    await call();
    const [url, init] = fetchMock.mock.calls[0];
    expect(String(url).endsWith(`/api/v1/tool-contracts/a%2Fb/runs${tail}`)).toBe(true);
    expect(init?.method).toBe(method);
  });

  it("refuses blank identifiers or a run of another tool or run", async () => {
    await expect(startToolRun(" ", {})).rejects.toThrow(/toolId/);
    await expect(fetchToolRun("a/b", "")).rejects.toThrow(/runId/);
    await expect(startToolRun("other", {})).rejects.toThrow(/other/);
    await expect(fetchToolRun("a/b", "r2")).rejects.toThrow(/r2/);
  });

  it("reads the errors of an invalid_tool_inputs refusal", async () => {
    const errors = [{ field: "shots", message: "0 is too small" }];
    fetchMock.mockResolvedValue(Response.json({ detail: { code: "invalid_tool_inputs", errors } }, { status: 422 }));
    const refusal: unknown = await startToolRun("a/b", {}).catch((error: unknown) => error);
    expect(inputErrors(refusal)).toEqual(errors);
  });

  it.each<[string, unknown]>([
    ["another code", new ApiHttpError(422, "x", { code: "other", errors: [] })],
    ["another status", new ApiHttpError(409, "x", { code: "invalid_tool_inputs", errors: [] })],
    ["a malformed list", new ApiHttpError(422, "x", { code: "invalid_tool_inputs", errors: [{ field: 1 }] })],
    ["no detail", new ApiHttpError(422, "x")],
  ])("inputErrors is null for %s", (_name, error) => {
    expect(inputErrors(error)).toBeNull();
  });
});
