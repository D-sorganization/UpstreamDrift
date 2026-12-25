/** Reads the generic tool page's form as the input values of its contract (#17336). */

import { toolSections, type ToolContract, type ToolField } from "./toolContract";

/** The value of one input; undefined when it was left empty. */
function readField({ name, control, multiple, options }: ToolField, data: FormData): unknown {
  const chosen = (value: unknown) => options.find((option) => String(option) === value);
  const value = data.get(name);
  switch (control) {
    case "toggle":
      return value !== null;
    case "vector3": {
      // An empty axis beside filled ones is null, which the server refuses by name.
      const axes = [0, 1, 2].map((axis) => data.get(`${name}.${axis}`) || null);
      return axes.some(Boolean) ? axes.map((axis) => axis && Number(axis)) : undefined;
    }
    case "select":
      return multiple ? data.getAll(name).map(chosen) : chosen(value);
    case "number":
    case "slider":
      return value ? Number(value) : undefined;
    default:
      // Uploading is out of scope: a file input sends only the file's name.
      return (value instanceof File ? value.name : value) || undefined;
  }
}

/** The form's values typed by the contract; empty inputs are left out. */
export function collectInputs(contract: ToolContract, form: HTMLFormElement): Record<string, unknown> {
  const data = new FormData(form);
  const fields = toolSections(contract).flatMap((section) => section.fields);
  const values = fields.map((field) => [field.name, readField(field, data)] as const);
  return Object.fromEntries(values.filter(([, value]) => value !== undefined));
}
