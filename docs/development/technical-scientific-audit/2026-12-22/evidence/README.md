# Evidence Files

Scripts and captured output cited by the draft issues, grouped by audited domain. Each file has `.txt` appended so that no
linter, test collector or type checker treats it as part of the product.

To run a script, copy it to a scratch directory without the `.txt` suffix. Replace `<checkouts>` with the folder that holds
your repository checkouts and `<audit-workdir>` with a scratch directory. Some scripts import a helper that was not kept; the
issue text states the inputs and the expected output, so the check can be rebuilt from the issue alone.

These files are a record of the audit. They are not maintained and are not a substitute for the tests each issue asks for.
