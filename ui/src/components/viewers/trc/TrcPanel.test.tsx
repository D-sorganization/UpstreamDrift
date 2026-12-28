import { act, fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, it, vi } from "vitest";
import { saveBlob } from "@/utils/saveBlob";
import { TrcPanel } from "./TrcPanel";

vi.mock("@/utils/saveBlob", () => ({ saveBlob: vi.fn() }));

const example = [
  "PathFileType\t4\t(X/Y/Z)\tprivate.trc",
  "DataRate\tNumFrames\tNumMarkers\tUnits",
  "100\t3\t1\tm",
  "Frame#\tTime\tHand",
  "\t\tX1\tY1\tZ1",
  "11\t1\t1\t2\t3",
  "12\t1.01\tNaN\tNaN\tNaN",
  "13\t1.02\t4\t5\t6",
].join("\n");

function show() {
  const open = vi.fn();
  render(<TrcPanel disabled={false} open={open} />);
  fireEvent.click(screen.getByRole("button", { name: "Review TRC Markers" }));
  const input = screen.getByLabelText("Local TRC File");
  const load = (text: () => Promise<string>, size = 100) =>
    fireEvent.change(input, { target: { files: [{ text, size }] } });
  return { open, load };
}

it("requires axis and interval confirmation and saves the same data it opens", async () => {
  const { open, load } = show();
  const user = userEvent.setup();
  load(async () => example);
  expect(await screen.findByText(/1 missing marker sample/)).toBeVisible();
  const start = screen.getByRole("button", { name: "Open 3D Review" });
  expect(start).toBeDisabled();
  await user.selectOptions(screen.getByLabelText("Up Axis"), "z");
  expect(start).toBeDisabled();
  await user.selectOptions(screen.getByLabelText("Complete Span"), "1");
  await user.click(screen.getByRole("button", { name: "Save Review JSON" }));
  await user.click(start);
  expect(open).toHaveBeenCalledWith(expect.objectContaining({ up_axis: "z", frames: [[[4, 5, 6]]] }));
  const [blob] = vi.mocked(saveBlob).mock.lastCall!;
  expect(JSON.parse(await blob.text())).toEqual(open.mock.lastCall![0]);
});

it("discards stale reads and refuses huge files before reading", async () => {
  const { load } = show();
  let finish!: (text: string) => void;
  load(() => new Promise((resolve) => { finish = resolve; }));
  load(async () => "invalid");
  expect(await screen.findByRole("alert")).toHaveTextContent("TRC");
  await act(async () => finish(example));
  expect(screen.queryByLabelText("Up Axis")).toBeNull();
  const read = vi.fn();
  load(read, 17 * 1024 * 1024);
  expect(await screen.findByRole("alert")).toHaveTextContent("16 MiB");
  expect(read).not.toHaveBeenCalled();
});
