import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, it } from "vitest";
import { selected, other } from "./fixtures";
import { EvidencePanel } from "./EvidencePanel";

it("ties confirmation to this pair and removes stale readings on replacement", async () => {
  const user = userEvent.setup();
  const view = render(<EvidencePanel selected={selected} visible={[other, selected]} />);
  await user.click(screen.getByRole("button", { name: "Compare Receipts" }));
  await user.selectOptions(screen.getByLabelText("Reference Run"), "one");
  expect(screen.getByText("Check the grip")).toBeVisible();
  expect(screen.getByText("Same reported key")).toBeVisible();
  expect(screen.queryByText("−3.00 mm")).toBeNull();
  await user.click(screen.getByRole("checkbox"));
  expect(screen.getByText("−3.00 mm")).toBeVisible();
  expect(screen.getByText("+90.00°")).toBeVisible();
  view.rerender(<EvidencePanel selected={selected} visible={[selected]} />);
  expect(screen.queryByText("−3.00 mm")).toBeNull();
  view.rerender(<EvidencePanel selected={selected} visible={[other, selected]} />);
  expect(screen.getByLabelText("Reference Run")).toHaveValue("");
  await user.selectOptions(screen.getByLabelText("Reference Run"), "one");
  expect(screen.getByRole("checkbox")).not.toBeChecked();
  await user.click(screen.getByRole("checkbox"));
  view.rerender(<EvidencePanel selected={selected} visible={[{ ...other }, selected]} />);
  expect(screen.queryByText("−3.00 mm")).toBeNull();
});

it("lists values without bars for unlike receipts and shows each note once", async () => {
  const user = userEvent.setup();
  const iron = { ...other, capture: "iron", reason: "Same words", qualification_note: "Same words" };
  const { container } = render(<EvidencePanel selected={{ ...selected, reason: null }} visible={[iron, selected]} />);
  await user.click(screen.getByRole("button", { name: "Compare Receipts" }));
  await user.selectOptions(screen.getByLabelText("Reference Run"), "one");
  expect(screen.getByText("10.00 mm")).toBeVisible();
  expect(container.querySelector('[style*="width"]')).toBeNull();
  expect(screen.getAllByText("Same words")).toHaveLength(1);
  expect([...container.querySelectorAll("p")].filter((p) => !p.textContent?.trim())).toEqual([]);
});

it("keeps identifiers and qualifications but withholds paired readings for unnamed profiles", async () => {
  const user = userEvent.setup();
  const bare = (run: typeof selected) =>
    ({ ...run, capabilities: { ...run.capabilities, candidate_profile: null } });
  const pair = [bare({ ...selected, ...other }), bare(selected)];
  const { container } = render(<EvidencePanel selected={pair[1]} visible={pair} />);
  await user.click(screen.getByRole("button", { name: "Compare Receipts" }));
  await user.selectOptions(screen.getByLabelText("Reference Run"), "one");
  expect(screen.getByText(/Both receipts must name a model profile/)).toBeVisible();
  expect(screen.getByText("Check the grip")).toBeVisible();
  expect(screen.getByText("Same reported key")).toBeVisible();
  expect(screen.queryByRole("checkbox")).toBeNull();
  expect(screen.queryByText(/RMSE|10.00 mm|7.00 mm|−3.00 mm|B minus A/)).toBeNull();
  expect(container.querySelector('[style*="width"]')).toBeNull();
});
