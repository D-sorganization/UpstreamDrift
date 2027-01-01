function row = extract_ztcf_row(data)
%EXTRACT_ZTCF_ROW Return the first row whose killswitch state is zero.
%
%   Replaces the baseline copy-overwrite-delete loop with one table index.
%   Preconditions: DATA is a table with a KillswitchState column.
%   Postconditions: ROW has at most one row and, when non-empty, a zero state.

arguments
    data (:, :) table
end

names = string(data.Properties.VariableNames);
if ~any(names == "KillswitchState")
    error("extract_ztcf_row:MissingKillswitchState", ...
        "data must contain a KillswitchState column.");
end

index = find(data.KillswitchState == 0, 1);
row = data(index, :);

assert(height(row) <= 1, "extract_ztcf_row:Postcondition", ...
    "extract_ztcf_row must return at most one row.");
assert(isempty(row) || row.KillswitchState == 0, ...
    "extract_ztcf_row:Postcondition", ...
    "the returned row must have a zero KillswitchState.");
end
