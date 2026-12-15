function [BASE, ZTCF, DELTA, ZVCFTable] = run_ztcf_zvcf_analysis(options)
% RUN_ZTCF_ZVCF_ANALYSIS - Main function to run complete ZTCF/ZVCF analysis
%
% Returns:
%   BASE, ZTCF, DELTA - Main data tables
%   ZVCFTable - ZVCF data table
%
% This function orchestrates the complete analysis pipeline:
%   1. Load configuration
%   2. Initialize model
%   3. Generate base data
%   4. Generate ZTCF data
%   5. Process data tables
%   6. Run additional processing (including every presentation plot)
%   7. Save results
%   8. Optionally verify the portable WSCG CSV cache exactly
%
% Options: VerifyExportParity (false), PythonExecutable ("python3").
%
% Usage:
%   [BASE, ZTCF, DELTA, ZVCFTable] = run_ztcf_zvcf_analysis();
%   run_ztcf_zvcf_analysis(VerifyExportParity=true);

    arguments
        options.VerifyExportParity (1, 1) logical = false
        options.PythonExecutable (1, 1) string = "python3"
    end

    fprintf('🚀 Starting ZTCF/ZVCF Analysis Pipeline\n');
    fprintf('=====================================\n\n');

    try
        % 1. Load configuration
        fprintf('📋 Loading configuration...\n');
        config = model_config();

        % 2. Initialize model
        fprintf('🔧 Initializing model...\n');
        mdlWks = initialize_model(config);

        % 3. Generate base data
        fprintf('📊 Generating base data...\n');
        BaseData = generate_base_data(config, mdlWks);

        % 4. Generate ZTCF data
        fprintf('🔄 Generating ZTCF data...\n');
        ZTCF = generate_ztcf_data(config, mdlWks, BaseData);

        % 5. Process data tables
        fprintf('⚙️  Processing data tables...\n');
        [BASE, ZTCF, DELTA, BASEQ, ZTCFQ, DELTAQ] = process_data_tables(config, BaseData, ZTCF);

        % 6. Run additional processing
        fprintf('🔬 Running additional processing...\n');
        [BASE, ZTCF, DELTA, BASEQ, ZTCFQ, DELTAQ, ZVCFTable, ZVCFTableQ] = ...
            run_additional_processing(config, BASE, ZTCF, DELTA, BASEQ, ZTCFQ, DELTAQ);

        % 7. Save results
        fprintf('💾 Saving results...\n');
        save_data_tables(config, BASEQ, ZTCFQ, DELTAQ);

        %  8. Optionally verify this run's tables against the portable WSCG CSV cache
        if options.VerifyExportParity
            fprintf('🔎 Verifying portable WSCG export parity...\n');
            verify_export_parity(config, options.PythonExecutable, ...
                struct('BASE', BASE, 'ZTCF', ZTCF, 'DELTA', DELTA));
        end

        % 9. Return to model directory
        cd(config.model_path);

        fprintf('\n🎉 ZTCF/ZVCF Analysis completed successfully!\n');
        fprintf('📈 Results saved to: %s\n', config.tables_path);

    catch ME
        fprintf('\n❌ Error during analysis: %s\n', ME.message);
        fprintf('📍 Error location: %s (line %d)\n', ME.stack(1).name, ME.stack(1).line);
        rethrow(ME);
    end

end

function verify_export_parity(config, python_executable, tables)
%VERIFY_EXPORT_PARITY Compare this run's tables with the archived cache.
%   tables must be the BASE, ZTCF, DELTA tables computed by the current run,
%   so the check fails when the run regresses rather than certifying the
%   shipped archive against itself.
repository_root = fileparts(fileparts(fileparts(fileparts(fileparts( ...
    config.model_path)))));
export_directory = fullfile(repository_root, 'scripts', 'research', ...
    'proximal_distal_energy');
addpath(export_directory);
candidate_directory = string(tempname);
mkdir(candidate_directory);
cleanup = onCleanup(@() rmdir(candidate_directory, 's')); %#ok<NASGU>

export_two_hand_wscg_tables(candidate_directory, tables);

verifier = fullfile(export_directory, 'verify_wscg_export_parity.py');
reference_directory = fullfile(repository_root, 'docs', 'research', ...
    'proximal_distal_energy_transfer', 'data', 'wscg_two_hand_raw');
command = sprintf('"%s" "%s" --reference "%s" --candidate "%s"', ...
    python_executable, verifier, reference_directory, candidate_directory);
[status, output] = system(command);
assert(status == 0, 'run_ztcf_zvcf_analysis:ExportParity', '%s', output);
fprintf('%s', output);
end
