## Report Library Core

`reporting.report_library` is the headless core for report-library WP1
(#18326): versioned package-manifest and ledger-entry schemas under
`schemas/`, a public feature registry (`list_features`/`get_feature`), and
one `dispatch` operation surface (list, validate-options, build, verify,
status, read-ledger) shared by the thin CLI in `report_library.cli`.
API/MCP adapters are the next ordered step of #18328 and call `dispatch`
unchanged; the GUI render-request preset schema (#18327) is separate.
