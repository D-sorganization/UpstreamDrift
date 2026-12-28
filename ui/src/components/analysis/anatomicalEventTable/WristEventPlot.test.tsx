import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, expect, it } from "vitest";
import { AnatomicalEventTable } from "./AnatomicalEventTable";
import golden from "./fixtures/eventTableView.json";
import type { AnatomicalEventTableDocument } from "./eventTableView";

const doc = golden.document as AnatomicalEventTableDocument;
afterEach(cleanup);

async function review() {
  render(<AnatomicalEventTable document={doc} />);
  fireEvent.click(screen.getByText("Wrist and Forearm Snapshots"));
  return within(await screen.findByRole("region", { name: "Angle Snapshots" }));
}

it("pins impact and changes the time reference without changing the original table", async () => {
  const panel = await review();
  const pin = panel.getByLabelText("Pinned Event");
  expect(pin).toHaveValue("impact");
  expect(panel.getByText("−126.6 ms")).toBeVisible();
  fireEvent.change(pin, { target: { value: "top" } });
  expect(panel.getByText("+126.6 ms")).toBeVisible();
  expect(panel.getByText("13.37°")).toBeVisible();
  expect(panel.getByText("−18.63°")).toBeVisible();
  expect(panel.getByText(/model estimate/i)).toBeVisible();
  expect(screen.getAllByRole("row")).toHaveLength(doc.rows.length + 1);
});

it("filters roles without changing the shared axis and keeps missing readings visible", async () => {
  const panel = await review();
  fireEvent.change(panel.getByLabelText("Anatomical Term"), {
    target: { value: "wrist_ulnar_deviation" },
  });
  expect(panel.getByText("marker occluded")).toBeVisible();
  expect(panel.getByText(/ulnar positive/)).toBeVisible();
  expect(panel.getByText("−35°")).toBeVisible();
  fireEvent.change(panel.getByLabelText("Hands"), { target: { value: "lead" } });
  expect(panel.getByText("−35°")).toBeVisible();
  expect(panel.queryByText("marker occluded")).toBeNull();
  expect(panel.getAllByText("Lead · L")).toHaveLength(2);
  expect(panel.queryByText("Trail · R")).toBeNull();
  expect(panel.getByText(/cal\/L\/radius/)).toBeInTheDocument();
});
