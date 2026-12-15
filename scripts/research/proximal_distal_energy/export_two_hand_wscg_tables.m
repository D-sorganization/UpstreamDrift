function export_two_hand_wscg_tables(output_directory, tables)
%EXPORT_TWO_HAND_WSCG_TABLES Export a portable two-hand evidence cache.
%
%   export_two_hand_wscg_tables(output_directory) reads the archived WSCG
%   BASE, ZTCF, and DELTA MATLAB tables and writes only the columns required
%   for the planar wrench audit.
%
%   export_two_hand_wscg_tables(output_directory, tables) instead exports the
%   supplied in-memory struct with BASE, ZTCF, and DELTA table fields, so a
%   pipeline run can certify exactly the tables it just computed.  In both
%   forms the source MAT files remain unchanged.  Run from the repository
%   root with, for example:
%
%   export_two_hand_wscg_tables('docs/research/.../data/wscg_two_hand_raw')

arguments
    output_directory (1, 1) string
    tables (1, 1) struct = struct()
end

if ~isfolder(output_directory)
    mkdir(output_directory);
end

case_names = ["BASE", "ZTCF", "DELTA"];
use_supplied = ~isempty(fieldnames(tables));
if use_supplied
    missing = case_names(~isfield(tables, case_names));
    assert(isempty(missing), 'export_two_hand_wscg_tables:MissingCase', ...
        'Supplied tables struct lacks fields: %s', strjoin(missing, ", "));
else
    repository_root = fileparts(fileparts(fileparts(fileparts(mfilename('fullpath')))));
    model_directory = fullfile(repository_root, 'src', 'engines', ...
        'Simscape_Multibody_Models', '2D_Golf_Model', 'matlab');
    table_directory = resolve_table_directory(model_directory);
end

for case_name = case_names
    if use_supplied
        source = tables.(case_name);
    else
        loaded = load(fullfile(table_directory, case_name + ".mat"));
        source = loaded.(case_name);
    end
    portable = select_columns(source);
    output_path = fullfile(output_directory, lower(case_name) + ".csv");
    writetable(portable, output_path);
end
end


function output = select_columns(source)
%SELECT_COLUMNS Flatten vector-valued table variables with declared SI labels.
output = table(source.Time, 'VariableNames', {'time_s'});

output = add_vector(output, 'lead_position', source.LWGlobalPosition, 'm');
output = add_vector(output, 'trail_position', source.RWGlobalPosition, 'm');
output = add_vector(output, 'midpoint_position', ...
    [source.MPx, source.MPy, source.MPz], 'm');
output = add_vector(output, 'lead_force_global', source.LWonClubFGlobal, 'n');
output = add_vector(output, 'trail_force_global', source.RWonClubFGlobal, 'n');
output = add_vector(output, 'lead_force_local_source', ...
    source.LeftWristForceLocal, 'n');
output = add_vector(output, 'trail_force_local_source', ...
    source.RightWristForceLocal, 'n');
output = add_vector(output, 'lead_free_torque_global', ...
    source.LWonClubTGlobal, 'nm');
output = add_vector(output, 'trail_free_torque_global', ...
    source.RWonClubTGlobal, 'nm');
output = add_vector(output, 'lead_velocity_global', ...
    source.LeftHandVelocity, 'm_s');
output = add_vector(output, 'trail_velocity_global', ...
    source.RightHandVelocity, 'm_s');
output = add_vector(output, 'resultant_force_global_source', ...
    source.TotalHandForceGlobal, 'n');
output = add_vector(output, 'resultant_force_local_source', ...
    source.TotalHandForceonClubLocal, 'n');
output = add_vector(output, 'equivalent_midpoint_couple_global_source', ...
    source.EquivalentMidpointCoupleGlobal, 'nm');
output = add_vector(output, 'equivalent_midpoint_couple_local_source', ...
    source.EquivalentMidpointCoupleLocal, 'nm');
output = add_vector(output, 'lead_force_moment_midpoint_local_source', ...
    source.LHMOFonClubLocal, 'nm');
output = add_vector(output, 'trail_force_moment_midpoint_local_source', ...
    source.RHMOFonClubLocal, 'nm');
output = add_vector(output, 'force_moment_midpoint_local_source', ...
    source.MPMOFonClubLocal, 'nm');
output = add_vector(output, 'total_free_torque_global_source', ...
    source.TotalWristTorqueGlobal, 'nm');
output = add_vector(output, 'total_free_torque_local_source', ...
    source.TotalWristTorqueLocal, 'nm');

output = add_vector(output, 'midpoint_angular_velocity_global', ...
    source.MidpointGlobalAV, 'deg_s');
output.club_handle_angular_velocity_deg_s = source.ClubhandleAV;
output.clubhead_speed_mph = source.("CHS (mph)");
output.angle_of_attack_deg = source.AoA;
output.lag_angle_rad = source.LagAngleRadians;
output.lead_linear_power_w = source.LWonClubLinearPower;
output.trail_linear_power_w = source.RWonClubLinearPower;
output.lead_angular_power_w = source.LWonClubAngularPower;
output.trail_angular_power_w = source.RWonClubAngularPower;
output.killswitch_state = source.KillswitchState;
output.kill_damping_state = source.KillDampState;
output.lead_command_torque_nm = source.JointTorqueLWrist;
output.trail_command_torque_nm = source.JointTorqueRWrist;

assert(height(output) == height(source), 'Export changed the number of rows.');
numeric_data = output{:,:};
assert(all(isfinite(numeric_data), 'all'), ...
    'Portable evidence cache contains non-finite values.');
end


function output = add_vector(output, stem, values, unit)
%ADD_VECTOR Append x, y, and z columns from one N-by-3 vector variable.
assert(size(values, 2) == 3, stem + " must be an N-by-3 variable.");
names = cellstr(stem + "_" + ["x", "y", "z"] + "_" + unit);
output = [output, array2table(values, "VariableNames", names)];
end


function table_directory = resolve_table_directory(model_directory)
%RESOLVE_TABLE_DIRECTORY Locate the WSCG table archive with declared fallback.
% Preference order keeps historical Model Output runs authoritative while
% allowing a fresh checkout to use the tracked Tables archive.
candidates = { ...
    fullfile(model_directory, 'Model Output', 'Tables'), ...
    fullfile(model_directory, 'Tables')};
for index = 1:numel(candidates)
    required = cellfun(@(name) isfile(fullfile(candidates{index}, name)), ...
        {'BASE.mat', 'ZTCF.mat', 'DELTA.mat'});
    if all(required)
        table_directory = candidates{index};
        return;
    end
end
error("export_two_hand_wscg_tables:MissingTables", ...
    "No candidate directory contains BASE.mat, ZTCF.mat and DELTA.mat: %s", ...
    strjoin(candidates, ", "));
end
