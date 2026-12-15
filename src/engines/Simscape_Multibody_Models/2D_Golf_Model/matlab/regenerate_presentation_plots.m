function report = regenerate_presentation_plots(options)
% REGENERATE_PRESENTATION_PLOTS Single entry point for the WSCG
% presentation charts (issue #16720).
%
% Regenerates every BASE, ZTCF, DELTA, Comparison and ZVCF presentation
% figure from the archived tables in one call, with no manual directory
% hopping and no dependence on base-workspace state.
%
%   report = regenerate_presentation_plots()
%   report = regenerate_presentation_plots('OutputDir', dir, ...
%       'Groups', ["BaseData", "ZVCF"], 'TablesDir', dir)
%
% Options:
%   OutputDir  Folder that receives "<Group> Charts" and
%              "<Group> Quiver Plots" subfolders (default:
%              "Model Output/Charts" beside this file).
%   TablesDir  Folder holding the archived *.mat tables (default:
%              "Tables" beside this file).
%   Groups     Subset of "BaseData", "ZTCF", "Delta", "Comparison",
%              "ZVCF" (default: all, in presentation order).
%
% The plotted numbers are the archived table values, unchanged: each leaf
% plotting script is executed verbatim, in the order its group master
% script lists it. The speedup comes from rendering invisibly, forcing
% PauseTime to zero and writing straight into OutputDir instead of into
% the source tree followed by a copy step.
%
% Preconditions:  TablesDir contains every required table file; Groups
%                 names only known groups.
% Postconditions: every savefig target declared by the selected leaf
%                 scripts exists under report.OutputDir; the caller's
%                 current folder, MATLAB path and DefaultFigureVisible are
%                 restored and no figure is left open.

arguments
    options.OutputDir (1, :) char = fullfile(fileparts( ...
        mfilename('fullpath')), 'Model Output', 'Charts')
    options.TablesDir (1, :) char = fullfile(fileparts( ...
        mfilename('fullpath')), 'Tables')
    options.Groups (1, :) string {mustBeMember(options.Groups, ...
        ["BaseData", "ZTCF", "Delta", "Comparison", "ZVCF"])} = ...
        ["BaseData", "ZTCF", "Delta", "Comparison", "ZVCF"]
end

catalog = group_catalog(fileparts(mfilename('fullpath')));
require_tables(options.TablesDir);
if ~isfolder(options.OutputDir)
    mkdir(options.OutputDir);
end
output_dir = char(java.io.File(options.OutputDir).getCanonicalPath());

previous_dir = cd(output_dir);
previous_path = path;
previous_visible = get(groot, 'DefaultFigureVisible');
existing_figures = findall(groot, 'Type', 'figure');
set(groot, 'DefaultFigureVisible', 'off');
restore = onCleanup(@() restore_session(previous_dir, previous_path, ...
    previous_visible, existing_figures));

report.OutputDir = output_dir;
report.Groups = options.Groups;
report.Seconds = zeros(1, numel(options.Groups));
report.Figures = strings(0, 1);
for index = 1:numel(options.Groups)
    group = catalog([catalog.Name] == options.Groups(index));
    started = tic;
    figures = run_group(group, options.TablesDir);
    report.Seconds(index) = toc(started);
    report.Figures = [report.Figures; figures];
end
report.Figures = unique(report.Figures);

missing = report.Figures(~arrayfun(@(name) ...
    isfile(fullfile(output_dir, name)), report.Figures));
if ~isempty(missing)
    error('regenerate_presentation_plots:MissingFigure', ...
        'Expected figure(s) were not written: %s', strjoin(missing, ', '));
end
end


function figures = run_group(group, tables_dir)
% Executes one group's leaf scripts in this function's private workspace.
% Postcondition: returns the savefig targets (relative, with .fig) the
% group declares.
load_tables(tables_dir);
addpath(group.Folder);
baseline_figures = findall(groot, 'Type', 'figure');
figures = strings(0, 1);
for script_index = 1:numel(group.Scripts)
    for folder = unique(regexprep(group.Targets{script_index}, '/[^/]*$', ''))'
        if ~isfolder(folder)
            mkdir(folder);
        end
    end
    PauseTime = 0; %#ok<NASGU> read by the leaf scripts
    run_leaf_script(group.Scripts(script_index), group.Folder);
    delete(setdiff(findall(groot, 'Type', 'figure'), baseline_figures));
    figures = [figures; group.Targets{script_index}]; %#ok<AGROW>
end
rmpath(group.Folder);
end


function run_leaf_script(name, folder)
% Runs one leaf script in the caller's workspace. Precondition: the name
% resolves to the group folder, so a same-named file elsewhere on the path
% or in the output folder can never be executed instead.
expected = fullfile(folder, name + ".m");
if ~isvarname(name) || ~strcmpi(which(char(name)), expected)
    error('regenerate_presentation_plots:UnknownScript', ...
        'Leaf script %s does not resolve to %s.', name, expected);
end
evalin('caller', name);
end


function load_tables(tables_dir)
% Loads each archived table into the caller's workspace under its file
% stem only, so a data file can never overwrite the runner's own state.
for file = required_table_files()
    name = extractBefore(file, ".mat");
    loaded = load(fullfile(tables_dir, file), name);
    if ~isfield(loaded, name)
        error('regenerate_presentation_plots:MissingTables', ...
            '%s does not contain variable %s.', file, name);
    end
    assignin('caller', name, loaded.(name));
end
end


function files = required_table_files()
files = ["BASE.mat", "BASEQ.mat", "ZTCF.mat", "ZTCFQ.mat", "DELTA.mat", ...
    "DELTAQ.mat", "ZVCFTable.mat", "ZVCFTableQ.mat", ...
    "ClubQuiverAlphaReversal.mat", "ClubQuiverDELTAAlphaReversal.mat", ...
    "ClubQuiverMaxCHS.mat", "ClubQuiverZTCFAlphaReversal.mat", ...
    "SummaryTable.mat"];
end


function require_tables(tables_dir)
files = required_table_files();
present = arrayfun(@(file) isfile(fullfile(tables_dir, file)), files);
if ~all(present)
    error('regenerate_presentation_plots:MissingTables', ...
        'Tables folder "%s" is missing: %s', tables_dir, ...
        strjoin(files(~present), ', '));
end
end


function catalog = group_catalog(root)
% Maps each group to its folder, ordered leaf scripts and figure targets,
% parsed from the group master script so the order has one source.
scripts_root = fullfile(root, 'Model Output', 'Scripts');
names = ["BaseData", "ZTCF", "Delta", "Comparison", "ZVCF"];
masters = ["MASTER_SCRIPT_BaseDataCharts.m", "MASTER_SCRIPT_ZTCFCharts.m", ...
    "MASTER_SCRIPT_DeltaCharts.m", "MASTER_SCRIPT_ComparisonCharts.m", ...
    "MASTER_SCRIPT_ZVCF_CHARTS.m"];
catalog = struct('Name', {}, 'Folder', {}, 'Scripts', {}, 'Targets', {});
for index = 1:numel(names)
    folder = fullfile(scripts_root, "_" + names(index) + " Scripts");
    tokens = regexp(fileread(fullfile(folder, masters(index))), ...
        '(?m)^\s*(SCRIPT_\w+)\s*;', 'tokens');
    scripts = string(cellfun(@(token) token{1}, tokens, ...
        'UniformOutput', false));
    targets = cell(1, numel(scripts));
    for script_index = 1:numel(scripts)
        source = fileread(fullfile(folder, scripts(script_index) + ".m"));
        found = regexp(source, '(?m)^\s*savefig\(''([^'']+)''\)', 'tokens');
        targets{script_index} = string(cellfun(@(token) token{1}, found, ...
            'UniformOutput', false))' + ".fig";
    end
    catalog(index) = struct('Name', names(index), 'Folder', folder, ...
        'Scripts', scripts, 'Targets', {targets});
end
end


function restore_session(previous_dir, previous_path, previous_visible, ...
    existing_figures)
cd(previous_dir);
path(previous_path);
set(groot, 'DefaultFigureVisible', previous_visible);
stray = setdiff(findall(groot, 'Type', 'figure'), existing_figures);
delete(stray);
end
