import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, it } from "vitest";
import type { Joints } from "./links";
import { MarkerLinks } from "./MarkerLinks";
import { useMarkerLinks } from "./useMarkerLinks";

const SOURCE: Joints = [{ name: "Grip", parent: null }, { name: "Tip", parent: "Grip" }];

function Editor() {
  return <MarkerLinks editor={useMarkerLinks(SOURCE)} />;
}

async function open() {
  const user = userEvent.setup();
  render(<Editor />);
  await user.click(screen.getByRole("button", { name: "Marker Links" }));
  await user.selectOptions(screen.getByLabelText("From Marker"), "Tip");
  return user;
}

it.each(["Undo Link Edit", "Restore Original Links"])(
  "keeps the keyboard on %s after the press that uses it up", async (name) => {
    const user = await open();
    const button = screen.getByRole("button", { name });
    expect(button).toHaveAttribute("aria-disabled", "true");
    await user.selectOptions(screen.getByLabelText("Connect To"), "");
    expect(button).not.toHaveAttribute("aria-disabled");
    button.focus();
    await user.keyboard("{Enter}");
    expect(screen.getByLabelText("Connect To")).toHaveValue("Grip");
    // A disabled button drops focus to the top of the page.
    expect(button).toBeEnabled();
    expect(button).toHaveFocus();
    expect(button).toHaveAttribute("aria-disabled", "true");
    await user.keyboard("{Enter}");
    expect(screen.getByLabelText("Connect To")).toHaveValue("Grip");
  });

it("does not call the original links custom after they are drawn again by hand", async () => {
  const user = await open();
  await user.selectOptions(screen.getByLabelText("Connect To"), "");
  expect(screen.getByText("Custom links active")).toBeVisible();
  await user.selectOptions(screen.getByLabelText("Connect To"), "Grip");
  expect(screen.queryByText("Custom links active")).toBeNull();
});

it("adds nothing to undo when the original links are already drawn", async () => {
  const user = await open();
  await user.click(screen.getByRole("button", { name: "Restore Original Links" }));
  expect(screen.getByRole("button", { name: "Undo Link Edit" })).toHaveAttribute("aria-disabled", "true");
});

it("names the markers when a connection would loop back", async () => {
  const user = await open();
  await user.selectOptions(screen.getByLabelText("From Marker"), "Grip");
  await user.selectOptions(screen.getByLabelText("Connect To"), "Tip");
  expect(screen.getByRole("alert"))
    .toHaveTextContent("Grip cannot connect to Tip. The lines would form a cycle.");
  expect(screen.getByLabelText("Connect To")).toHaveValue("");
});
