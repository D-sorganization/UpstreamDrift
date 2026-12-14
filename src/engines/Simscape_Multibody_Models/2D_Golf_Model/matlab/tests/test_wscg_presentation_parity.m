function tests = test_wscg_presentation_parity
% TEST_WSCG_PRESENTATION_PARITY Parity and contract tests for WSCG scripts.
%
% Run with: runtests('matlab/tests/test_wscg_presentation_parity.m')

tests = functiontests(localfunctions);
end


function setupOnce(testCase)
root = fileparts(fileparts(mfilename('fullpath')));
addpath(fullfile(root, 'Scripts'));
testCase.TestData.root = root;
end


function test_extractor_matches_baseline_loop(testCase)
rng(7);
rows = 137;
data = table((1:rows)', rand(rows, 1), double(mod((1:rows)', 5) == 0), ...
    'VariableNames', {'Time', 'Force', 'KillswitchState'});

verifyTrue(testCase, isequaln(extract_ztcf_row(data), baseline_loop(data)));
end


function test_extractor_edge_cases(testCase)
first = table((1:2)', [0; 1], 'VariableNames', {'KillswitchState'});
never = table((1:3)', [1; 1; 1], 'VariableNames', {'KillswitchState'});

verifyTrue(testCase, isequaln(extract_ztcf_row(first), first(1, :)));
verifyTrue(testCase, isempty(extract_ztcf_row(never)));
end


function test_extractor_rejects_missing_killswitch(testCase)
data = table((1:2)', 'VariableNames', {'Time'});

verifyError(testCase, @() extract_ztcf_row(data), ...
    'extract_ztcf_row:MissingKillswitchState');
end


function test_call_sites_use_extractor(testCase)
files = [ ...
    fullfile(testCase.TestData.root, 'MASTER_SCRIPT_ZTCF_ZVCF_PLOT_GENERATOR.m'), ...
    fullfile(testCase.TestData.root, '2D GUI', 'data_processing', ...
        'generate_ztcf_data.m')];

for file_path = files
    source = fileread(file_path);
    verifyTrue(testCase, contains(source, 'extract_ztcf_row'), file_path);
    verifyFalse(testCase, contains(source, 'DelRow'), file_path);
end
end


function expected = baseline_loop(data)
%BASELINE_LOOP Reproduce the original copy-overwrite-delete implementation.
expected = data;
row = find(data.KillswitchState == 0, 1);
expected(1, :) = data(row, :);
while height(expected) > 1
    expected(end, :) = [];
end
end
