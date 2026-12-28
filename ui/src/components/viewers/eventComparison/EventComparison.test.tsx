import { act, fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, it, vi } from "vitest";
import type { KinematicsDocument } from "../kinematicsDocument";
import { EventComparison } from "./EventComparison";

const primary: KinematicsDocument = {
  schema_version: "kinematics-3d/1", frame_rate_hz: 100, up_axis: "y",
  joints: [{ name: "Hand", parent: null }],
  frames: [[[0, 0, 0]], [[3, 1, 4]], [[4, 2, 3]], [[4, 3, 3]]],
};
const reference = {
  ...primary, up_axis: "z", frame_rate_hz: 50,
  frames: [[[4, 4, 2]], [[4, 4, 3]]],
};

async function open() {
  const view = render(<EventComparison data={primary} frame={0} />);
  const user = userEvent.setup();
  await user.tab();
  await user.keyboard("{Enter}");
  const input = screen.getByLabelText("Reference Clip");
  const upload = (content: string) =>
    user.upload(input, new File([content], "reference.json", { type: "application/json" }));
  return { view, user, upload, input };
}

it("links recorded samples to primary frames and clears unsupported times", async () => {
  const { view, upload, user } = await open();
  await upload(JSON.stringify(reference));
  expect(await screen.findByRole("img", { name: /Height Change/ })).toBeVisible();
  view.rerender(<EventComparison data={primary} frame={1} />);
  expect(screen.getByText("1.000 m")).toBeVisible();
  expect(screen.getByText(/Offset −10 ms/)).toBeVisible();
  await user.selectOptions(screen.getByLabelText("Measure"), "horizontal");
  expect(screen.getByText("5.000 m")).toBeVisible();
  view.rerender(<EventComparison data={primary} frame={3} />);
  expect(screen.getByText("Outside Reference Clip")).toBeVisible();
  expect(screen.queryByText(/Offset/, { selector: "dd" })).toBeNull();
  expect(screen.getByText(/Offset is reference time/)).toBeVisible();
  await user.click(screen.getByRole("button", { name: "Mark Current Frame" }));
  expect(screen.getByText("Frame 1 · Offset 0 ms")).toBeVisible();
  fireEvent.change(screen.getByLabelText("Reference Event Frame"), { target: { value: "2" } });
  expect(screen.getByText(/Frame 2 · Offset 0 ms/)).toBeVisible();
  await user.click(screen.getByRole("button", { name: "Remove Reference" }));
  expect(screen.queryByRole("img")).toBeNull();
});

it("removes stale results after invalid input and primary replacement", async () => {
  const { view, upload } = await open();
  await upload(JSON.stringify(reference));
  expect(await screen.findByRole("img")).toBeVisible();
  await upload("{");
  expect(await screen.findByRole("alert")).toHaveTextContent(/Cannot read/);
  expect(screen.queryByRole("img")).toBeNull();
  await upload(JSON.stringify({ ...reference, frames: [] }));
  expect(await screen.findByRole("alert")).toHaveTextContent(/empty/i);
  await upload(JSON.stringify(reference));
  expect(await screen.findByRole("img")).toBeVisible();
  view.rerender(<EventComparison data={{ ...primary }} frame={0} />);
  expect(screen.queryByRole("img")).toBeNull();
});

it("checks the 32 MiB limit before reading", async () => {
  const { input } = await open();
  const text = vi.fn();
  fireEvent.change(input, { target: { files: [{ size: 32 * 1024 * 1024 + 1, text }] } });
  expect(await screen.findByRole("alert")).toHaveTextContent(/32 MiB/);
  expect(text).not.toHaveBeenCalled();
});

it("keeps keyboard focus through loading and removing a reference", async () => {
  const { user, input } = await open();
  let finish: (text: string) => void = vi.fn();
  const slow = new File([], "tour.json");
  slow.text = () => new Promise((resolve) => { finish = resolve; });
  input.focus();
  fireEvent.change(input, { target: { files: [slow] } });
  expect(await screen.findByRole("status")).toHaveTextContent("Reading Reference");
  expect(input).toBeEnabled();
  expect(input).toHaveFocus();
  // A second choice replaces the first, even when the first file finishes last.
  const quick = new File([JSON.stringify(reference)], "reference.json");
  fireEvent.change(input, { target: { files: [quick] } });
  expect(await screen.findByText("reference.json")).toBeVisible();
  await act(async () => finish(JSON.stringify(reference)));
  expect(screen.queryByText("tour.json")).toBeNull();
  await user.click(screen.getByRole("button", { name: "Remove Reference" }));
  expect(input).toHaveFocus();
});

it("writes a downward change with a minus sign and never a negative zero", async () => {
  const data: KinematicsDocument = {
    ...primary, frames: [[[0, 1, 0]], [[0, 0.9996, 0]], [[0, 0.5, 0]]],
  };
  const view = render(<EventComparison data={data} frame={1} />);
  fireEvent.click(screen.getByRole("button", { name: "Compare Local Swing" }));
  await userEvent.upload(screen.getByLabelText("Reference Clip"),
    new File([JSON.stringify(reference)], "reference.json", { type: "application/json" }));
  await screen.findByRole("img");
  expect(screen.getAllByText("0.000 m")).toHaveLength(2);
  expect(screen.getByText("−0.500 m to 1.000 m")).toBeVisible();
  view.rerender(<EventComparison data={data} frame={2} />);
  expect(screen.getByText("−0.500 m")).toBeVisible();
});
