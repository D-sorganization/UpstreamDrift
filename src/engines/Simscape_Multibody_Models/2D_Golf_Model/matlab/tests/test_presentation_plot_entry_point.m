function tests = test_presentation_plot_entry_point
% TEST_PRESENTATION_PLOT_ENTRY_POINT Contract tests for the single
% presentation plot regeneration entry point (issue #16720).
%
% Run with: runtests('matlab/tests/test_presentation_plot_entry_point.m')

tests = functiontests(localfunctions);
end


function setupOnce(testCase)
root = fileparts(fileparts(mfilename('fullpath')));
addpath(root);
testCase.TestData.root = root;
testCase.TestData.output = tempname;
testCase.TestData.cwd = pwd;
testCase.TestData.path = path;
testCase.TestData.visible = get(groot, 'DefaultFigureVisible');
testCase.TestData.report = regenerate_presentation_plots( ...
    'OutputDir', testCase.TestData.output);
end


function teardownOnce(testCase)
if isfolder(testCase.TestData.output)
    rmdir(testCase.TestData.output, 's');
end
rmpath(testCase.TestData.root);
end


function test_regenerates_every_declared_figure(testCase)
report = testCase.TestData.report;
expected = expected_figures(testCase.TestData.root);

verifyEqual(testCase, sort(report.Figures(:)), sort(expected(:)));
for index = 1:numel(expected)
    verifyTrue(testCase, isfile(fullfile(report.OutputDir, expected(index))), ...
        expected(index));
end
verifyEqual(testCase, report.Groups, ...
    ["BaseData", "ZTCF", "Delta", "Comparison", "ZVCF"]);
verifyEqual(testCase, numel(report.Seconds), numel(report.Groups));
end


function test_leaves_no_hidden_session_state(testCase)
verifyEqual(testCase, pwd, testCase.TestData.cwd);
verifyEqual(testCase, path, testCase.TestData.path);
verifyEqual(testCase, get(groot, 'DefaultFigureVisible'), ...
    testCase.TestData.visible);
verifyEmpty(testCase, findall(groot, 'Type', 'figure'));
end


function test_plotted_values_match_archived_tables_exactly(testCase)
loaded = load(fullfile(testCase.TestData.root, 'Tables', 'BASEQ.mat'));
fig_path = fullfile(testCase.TestData.report.OutputDir, ...
    'BaseData Charts', 'BASE_Plot - Angular Work.fig');
fig = openfig(fig_path, 'invisible');
cleanup = onCleanup(@() close(fig));

lines = flipud(findobj(fig, 'Type', 'line'));
columns = {'LSAngularWorkonArm', 'RSAngularWorkonArm', ...
    'LEAngularWorkonForearm', 'REAngularWorkonForearm', ...
    'LWAngularWorkonClub', 'RWAngularWorkonClub'};
verifyEqual(testCase, numel(lines), numel(columns));
for index = 1:numel(columns)
    verifyTrue(testCase, isequal(lines(index).XData(:), loaded.BASEQ.Time(:)));
    verifyTrue(testCase, isequal(lines(index).YData(:), ...
        loaded.BASEQ.(columns{index})(:)), columns{index});
end
end


function test_single_group_selection(testCase)
output = tempname;
cleanup = onCleanup(@() rmdir(output, 's'));
report = regenerate_presentation_plots('OutputDir', output, 'Groups', "ZVCF");

verifyEqual(testCase, report.Groups, "ZVCF");
verifyTrue(testCase, all(startsWith(report.Figures, "ZVCF ")));
verifyFalse(testCase, isfolder(fullfile(output, 'BaseData Charts')));
end


function test_rejects_missing_tables(testCase)
verifyError(testCase, @() regenerate_presentation_plots( ...
    'OutputDir', tempname, 'TablesDir', tempname), ...
    'regenerate_presentation_plots:MissingTables');
end


function test_rejects_unknown_group(testCase)
verifyError(testCase, @() regenerate_presentation_plots( ...
    'OutputDir', tempname, 'Groups', "Bogus"), ...
    'MATLAB:validators:mustBeMember');
end


function expected = expected_figures(root)
% Independent oracle: every savefig target named by a leaf script that a
% group master script lists.
scripts_root = fullfile(root, 'Model Output', 'Scripts');
masters = { ...
    '_BaseData Scripts', 'MASTER_SCRIPT_BaseDataCharts.m'; ...
    '_ZTCF Scripts', 'MASTER_SCRIPT_ZTCFCharts.m'; ...
    '_Delta Scripts', 'MASTER_SCRIPT_DeltaCharts.m'; ...
    '_Comparison Scripts', 'MASTER_SCRIPT_ComparisonCharts.m'; ...
    '_ZVCF Scripts', 'MASTER_SCRIPT_ZVCF_CHARTS.m'};
expected = strings(0, 1);
for row = 1:size(masters, 1)
    folder = fullfile(scripts_root, masters{row, 1});
    names = regexp(fileread(fullfile(folder, masters{row, 2})), ...
        '(?m)^\s*(SCRIPT_\w+)\s*;', 'tokens');
    for index = 1:numel(names)
        source = fileread(fullfile(folder, [names{index}{1} '.m']));
        targets = regexp(source, '(?m)^\s*savefig\(''([^'']+)''\)', 'tokens');
        for target = 1:numel(targets)
            expected(end + 1, 1) = string(targets{target}{1}) + ".fig"; %#ok<AGROW>
        end
    end
end
expected = unique(expected);
end
