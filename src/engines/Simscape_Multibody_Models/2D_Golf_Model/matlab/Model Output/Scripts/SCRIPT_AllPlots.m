%Master Script Plot:
% Legacy route: needs the tables and PauseTime in the base workspace.
% Prefer the single entry point regenerate_presentation_plots() in the
% matlab/ folder, which loads the archived tables itself (issue #16720).
PauseTime=0;

scriptDir = fileparts(mfilename('fullpath'));
cd(fullfile(scriptDir, '_BaseData Scripts'));
MASTER_SCRIPT_BaseDataCharts;

cd(fullfile(scriptDir, '_ZTCF Scripts'));
MASTER_SCRIPT_ZTCFCharts;

cd(fullfile(scriptDir, '_Delta Scripts'));
MASTER_SCRIPT_DeltaCharts;

cd(fullfile(scriptDir, '_Comparison Scripts'));
MASTER_SCRIPT_ComparisonCharts;

cd(scriptDir);
SCRIPT_ResultsFolderGeneration;

cd(fullfile(scriptDir, '_ZVCF Scripts'));
MASTER_SCRIPT_ZVCF_CHARTS;

clear PauseTime;
