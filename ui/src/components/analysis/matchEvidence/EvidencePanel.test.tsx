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
