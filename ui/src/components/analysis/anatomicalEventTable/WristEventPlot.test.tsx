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

it("switches both hands and table cells together without losing the pin or input", async () => {
  const original = structuredClone(doc);
  const panel = await review();
  const preset = screen.getByLabelText("Wrist Convention");
  const pin = panel.getByLabelText("Pinned Event");
  const table = screen.getByTestId("anatomical-event-table");
  const cell = (index: number) => table.querySelectorAll("tbody tr")[index].children[5].textContent;
  fireEvent.change(pin, { target: { value: "top" } });
  fireEvent.change(preset, { target: { value: "wrist_imu_sidecar" } });
  expect(panel.getByText("−13.37°")).toBeVisible();
  expect(panel.getByText("18.63°")).toBeVisible();
  expect(panel.getByText(/Extension.*Cup.*Flexion.*Bow/)).toBeVisible();
  expect([0, 1, 2, 3, 4].map(cell)).toEqual(["-13.37", "2.13", "-17.63", "43.62", "18.63"]);
  fireEvent.change(panel.getByLabelText("Anatomical Term"), {
    target: { value: "wrist_ulnar_deviation" },
  });
  expect(panel.getByText(/Radial.*Cock.*Ulnar.*Uncock/)).toBeVisible();
  expect(panel.getByText("marker occluded")).toBeVisible();
  fireEvent.change(preset, { target: { value: "amm" } });
  expect(panel.getByText(/Ulnar.*Radial/)).toBeVisible();
  expect([0, 1, 2, 3].map(cell)).toEqual(["-13.37", "-2.13", "-17.63", "43.62"]);
  expect(pin).toHaveValue("top");
  fireEvent.change(preset, { target: { value: "isb" } });
  expect([cell(0), cell(1)]).toEqual(["13.37", "-2.13"]);
  expect(doc).toEqual(original);
});

it("offers address-relative readings only when the address is known", async () => {
  const input = structuredClone(doc);
  input.events.address = input.events.top;
  delete input.events.top;
  for (const row of input.rows) if (row.event === "top") row.event = "address";
  render(<AnatomicalEventTable document={input} />);
  fireEvent.change(screen.getByLabelText("Wrist Convention"), {
    target: { value: "wrist_imu_sidecar" },
  });
  const zero = screen.getByLabelText("Zero Reference");
  fireEvent.change(zero, { target: { value: "address" } });
  const table = screen.getByTestId("anatomical-event-table");
  const cells = [...table.querySelectorAll("tbody tr")].map((r) => r.children[5].textContent);
  expect(cells[0]).toBe("0.00");
  expect(cells[4]).toBe("0.00");
  expect(cells[8]).toBe("-1.37");
  expect(cells[13]).toBe("missing");
  fireEvent.change(zero, { target: { value: "neutral" } });
  expect(table.querySelectorAll("tbody tr")[8].children[5]).toHaveTextContent("-14.74");
});

it("keeps incompatible or unknown polarity metadata out of the preset conversion", () => {
  const input = structuredClone(doc);
  input.terms.lead_wrist_flexion_extension.sign_convention = "unverified";
  render(<AnatomicalEventTable document={input} />);
  expect(screen.queryByLabelText("Wrist Convention")).toBeNull();
});

it("plots signed event samples on one time scale and breaks traces at missing values", async () => {
  const panel = await review();
  const chart = panel.getByRole("img", { name: "Wrist Flexion Extension by event" });
  const lead = () => chart.querySelector('[data-hand="lead"] circle')!.getAttribute("cy");
  const initial = Number(lead());
  fireEvent.change(screen.getByLabelText("Wrist Convention"), {
    target: { value: "wrist_imu_sidecar" },
  });
  expect(Number(lead())).toBeGreaterThan(initial);
  expect(chart.querySelector('[data-hand="trail"] line')).toHaveAttribute("stroke-dasharray");
  fireEvent.change(panel.getByLabelText("Anatomical Term"), {
    target: { value: "wrist_ulnar_deviation" },
  });
  expect(chart.querySelector('[data-hand="trail"] line')).toBeNull();
  expect(chart.querySelectorAll('[data-hand="trail"] circle')).toHaveLength(1);
  expect(screen.getByRole("option", { name: "Address unavailable" })).toBeDisabled();
});
