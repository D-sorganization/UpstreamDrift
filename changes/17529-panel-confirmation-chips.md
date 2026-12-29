---
issue: 17529
summary: "AIAssistantPanel turns a provider-requested, confirmation-gated Sidekick action into a LOCKED ActionChipModel on the action_confirmation_requested signal instead of a bare error string, and the user-side ActionConfirmationLedger.confirm re-dispatches it through invoke_sidekick_action with the confirmation flag supplied by the user."
next_step: "Render the chips as PyQt widgets in the transcript and arm this PR from an independent exact-head review."
paths: "src/shared/python/ai/gui/_panel_confirmations.py,src/shared/python/ai/gui/assistant_panel.py,src/shared/python/ud_import_alias_policy.py,tests/unit/sidekick/test_agent_panel_wiring.py"
---
