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
testCase.TestData.repo_root = fileparts(fileparts(fileparts(fileparts(fileparts(root)))));
end


function test_extractor_matches_baseline_loop(testCase)
rng(7);
rows = 137;
data = table((1:rows)', rand(rows, 1), double(mod((1:rows)', 5) == 0), ...
    'VariableNames', {'Time', 'Force', 'KillswitchState'});

verifyTrue(testCase, isequaln(extract_ztcf_row(data), baseline_loop(data)));
end


function test_extractor_edge_cases(testCase)
first = table([0; 1], 'VariableNames', {'KillswitchState'});
never = table([1; 1; 1], 'VariableNames', {'KillswitchState'});

verifyTrue(testCase, isequaln(extract_ztcf_row(first), first(1, :)));
verifyTrue(testCase, isempty(extract_ztcf_row(never)));
end


function test_extractor_rejects_missing_killswitch(testCase)
data = table((1:2)', 'VariableNames', {'Time'});

verifyError(testCase, @() extract_ztcf_row(data), ...
    'extract_ztcf_row:MissingKillswitchState');
end


function test_call_sites_use_extractor(testCase)
files = { ...
    fullfile(testCase.TestData.root, 'MASTER_SCRIPT_ZTCF_ZVCF_PLOT_GENERATOR.m'), ...
    fullfile(testCase.TestData.root, '2D GUI', 'data_processing', ...
        'generate_ztcf_data.m')};

for file_index = 1:numel(files)
    file_path = files{file_index};
    source = fileread(file_path);
    verifyTrue(testCase, contains(source, 'extract_ztcf_row'), file_path);
    verifyFalse(testCase, contains(source, 'DelRow'), file_path);
end
end


function test_extractor_matches_baseline_on_pipeline_sized_table(testCase)
% Reproduces the pipeline shape: 2801-row tables, 29 killswitch
% activations, and asserts exact row parity plus a measured speedup
% for the indexed extractor over the baseline delete loop.
data = pipeline_sized_table(2801);

activations = sort(1 + mod((0:9) * 280, 2801));
for index = 1:numel(activations)
    target = activations(index);
    sample = data;
    sample.KillswitchState(target:end) = 0;

    verifyTrue(testCase, isequaln(extract_ztcf_row(sample), baseline_loop(sample)), ...
        sprintf('row %d differs', target));
end

extract_times = zeros(1, 5);
baseline_times = zeros(1, 5);
bench = data;
bench.KillswitchState(1372:end) = 0;
for trial = 1:5
    extract_times(trial) = timeit(@() extract_ztcf_row(bench));
    baseline_times(trial) = timeit(@() baseline_loop(bench));
end
fprintf('WSCG extract median %.6fs vs baseline median %.6fs\n', ...
    median(extract_times), median(baseline_times));
verifyLessThan(testCase, median(extract_times), median(baseline_times));
end


function pipeline_table = load_pipeline_table(testCase)
% Returns the largest archived BASE table available on this machine.
candidates = { ...
    fullfile(testCase.TestData.root, 'Model Output', 'Tables', 'BASE.mat'), ...
    fullfile(testCase.TestData.root, 'Tables', 'BASE.mat')};
for index = 1:numel(candidates)
    if isfile(candidates{index})
        loaded = load(candidates{index});
        pipeline_table = loaded.BASE;
        return;
    end
end
pipeline_table = [];
end


function test_extractor_on_archived_pipeline_table(testCase)
data = load_pipeline_table(testCase);
assumeTrue(testCase, ~isempty(data), 'Archived BASE.mat unavailable.');

names = string(data.Properties.VariableNames);
verifyTrue(testCase, any(names == "KillswitchState"));
verifyTrue(testCase, all(data.KillswitchState ~= 0), ...
    'Expected the BASE archive to have no zero killswitch row.');

targets = round(linspace(2, height(data) - 1, 3));
for index = 1:numel(targets)
    sample = data;
    sample.KillswitchState(targets(index):end) = 0;

    verifyTrue(testCase, isequaln(extract_ztcf_row(sample), baseline_loop(sample)), ...
        sprintf('row %d differs', targets(index)));
    verifyTrue(testCase, isequaln(extract_ztcf_row(sample), sample(targets(index), :)), ...
        sprintf('row %d not selected', targets(index)));
end
end


function test_portable_export_matches_archived_cache(testCase)
% Runs the optimized exporter fresh and demands exact numeric parity
% with the shipped wscg_two_hand_raw CSV cache (zero tolerance).
export_directory = fullfile(testCase.TestData.repo_root, 'scripts', ...
    'research', 'proximal_distal_energy');
addpath(export_directory);
cache_directory = fullfile(testCase.TestData.repo_root, 'docs', 'research', ...
    'proximal_distal_energy_transfer', 'data', 'wscg_two_hand_raw');

tables_available = any(cellfun(@isfile, { ...
    fullfile(testCase.TestData.root, 'Model Output', 'Tables', 'BASE.mat'), ...
    fullfile(testCase.TestData.root, 'Tables', 'BASE.mat')}));
assumeTrue(testCase, tables_available, 'No archived BASE.mat table on disk.');

candidate = string(tempname);
mkdir(candidate);
testCase.addTeardown(@() rmdir(candidate, 's'));
export_two_hand_wscg_tables(candidate);

for case_name = ["base", "ztcf", "delta"]
    reference_path = fullfile(cache_directory, case_name + ".csv");
    candidate_path = fullfile(char(candidate), case_name + ".csv");
    verifyTrue(testCase, isfile(candidate_path), char(case_name) + " not exported");

    reference = readtable(reference_path, 'VariableNamingRule', 'preserve');
    fresh = readtable(candidate_path, 'VariableNamingRule', 'preserve');
    verifyEqual(testCase, string(fresh.Properties.VariableNames), ...
        string(reference.Properties.VariableNames));
    verifyEqual(testCase, height(fresh), height(reference));

    fresh_values = table2array(fresh);
    reference_values = table2array(reference);
    mismatch = ~(fresh_values == reference_values | ...
        (isnan(fresh_values) & isnan(reference_values)));
    verifyFalse(testCase, any(mismatch(:)), ...
        sprintf('%s: %d values differ from the archived cache', ...
        char(case_name), sum(mismatch(:), 'all')));
end
end


function data = pipeline_sized_table(rows)
% 76 numerically-typed columns incl. KillswitchState, all killswitches armed.
column_count = 76;
size_rows = rows;
vars = cell(1, column_count);
for column = 1:column_count
    vars{column} = rand(size_rows, 1);
end
names = arrayfun(@(n) sprintf('c%02d', n), 1:column_count, 'UniformOutput', false);
names{column_count} = 'KillswitchState';
data = table(vars{:}, 'VariableNames', names);
data.KillswitchState(:) = 1;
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
