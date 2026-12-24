function out_path = gs3dx_r11b_native_shaft_probe()
%GS3DX_R11B_NATIVE_SHAFT_PROBE  Native R2025b shaft-claim evidence (#16921).
%
%   GS3DX_R11B_NATIVE_SHAFT_PROBE loads every GS3DX .slx model in R2025b
%   and records, from the LIVE block diagram (active blocks only;
%   commented subsystems are invisible to FIND_SYSTEM), whether the
%   Rigid Shaft cylinder or the Flexible Cylindrical Beam is active.
%   Writes one JSON record per model to
%   receipts/R11b_native_shaft_probe_16921.jsonl (one record per line).
%   The Python verifier
%   (src/engines/simscape/r11b_native_shaft_probe_16921.py) recomputes
%   the same verdict from the .slx package XML, including the commented
%   Flexible Beam Model subsystem MATLAB cannot see, and rejects any
%   forged record. Refs #12691; #16921 stays open for the native
%   Simscape R6 revolute spring-damper chain build.
%   Model: muse/muse-ember-1.1

    release = version('-release');
    assert(string(release) == "2025b", 'gs3dx:r11b_probe:WrongRelease', ...
        'MATLAB R2025b is required; running on %s.', release);

    here = fileparts(mfilename('fullpath'));
    root = fileparts(here);
    models_dir = fullfile(root, 'models');
    out_path = fullfile(root, 'receipts', 'R11b_native_shaft_probe_16921.jsonl');
    files = dir(fullfile(models_dir, '*.slx'));
    assert(~isempty(files), 'gs3dx:r11b_probe', 'No .slx models in %s', models_dir);

    fid = fopen(out_path, 'w');
    assert(fid > 0, 'gs3dx:r11b_probe', 'Cannot open %s', out_path);
    cleaner = onCleanup(@() fclose(fid)); %#ok<NASGU>
    for i = 1:numel(files)
        rec = probe_one(fullfile(models_dir, files(i).name), files(i).name);
        fprintf(fid, '%s\n', jsonencode(rec));
        fprintf('R11B_PROBE %s %s\n', files(i).name, rec.claim);
    end
end

function rec = probe_one(slx_path, slx_name)
    [~, model] = fileparts(slx_name);
    load_system(slx_path);
    cleanup = onCleanup(@() close_system(model, 0)); %#ok<NASGU>

    rigid = find_system(model, 'LookUnderMasks', 'all', 'FollowLinks', 'on', ...
        'Name', 'Rigid Shaft');
    flex = find_system(model, 'LookUnderMasks', 'all', 'FollowLinks', 'on', ...
        'Name', 'Flexible Cylindrical Beam');

    rec = struct();
    rec.model_file = slx_name;
    rec.model_sha256 = gs3dx_sha256(slx_path);
    rec.matlab_release = ['R' version('-release')];
    rec.flexible_reference_active = ~isempty(flex);

    rigid_sub = '';
    rigid_src = '';
    for k = 1:numel(rigid)
        if strcmp(get_param(rigid{k}, 'BlockType'), 'SubSystem')
            rigid_sub = rigid{k};
        elseif ~isempty(get_param(rigid{k}, 'ReferenceBlock'))
            rigid_src = get_param(rigid{k}, 'ReferenceBlock');
        end
    end
    if ~isempty(flex) && ~isempty(rigid_src)
        error('gs3dx:r11b_probe', 'Both shafts active in %s', slx_name);
    elseif ~isempty(flex)
        rec.claim = 'flexible_active';
    elseif ~isempty(rigid_src)
        rec.claim = 'rigid_only';
        rec.rigid_subsystem_path = rigid_sub;
        rec.rigid_reference_source = rigid_src;
    else
        rec.claim = 'no_shaft';
    end
end
