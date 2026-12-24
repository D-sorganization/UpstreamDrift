# Generic Tool Page (#17283)

`/tools/<tool id>` in the web UI, captured with Playwright and Chrome at desktop
1280x800 and phone 390x844 (touch). API replies were stubbed, so the badge in
the corner reads `? Backend`. "Before" is the parent commit at the same address.

| View                         | Before                                 | After                                                 |
| ---------------------------- | -------------------------------------- | ----------------------------------------------------- |
| Swing report package, 1280   | ![before](before-desktop-1280.png)     | ![after](after-desktop-1280.png)                      |
| Swing report package, 390    | ![before](before-phone-390x844.png)    | ![after](after-phone-390x844.png)                     |
| All seven control kinds, 390 | None                                   | ![all controls](after-phone-390x844-all-controls.png) |
| Tool without a contract, 390 | The same page, with "No route matches" | ![unknown tool](after-phone-390x844-unknown-tool.png) |

The swing report package view uses the contract that the Python code serves. The
control view uses a made-up contract, in a window as tall as its content.
Neither width scrolls sideways, and every control on the tool page is at least
44 px high and wide.
