function receipt = gs3dx_appearance_receipt(out_file)
%GS3DX_APPEARANCE_RECEIPT  Run test_gs3dx_appearance in R2025b and write its receipt (R9c, #12690).
%
%   RECEIPT = GS3DX_APPEARANCE_RECEIPT() runs every case of
%   tests/test_gs3dx_appearance.m and writes
%   docs/development/full_body_models/evidence/appearance/engines/simscape/
%   r9c_test_gs3dx_appearance_receipt.json.  RECEIPT = GS3DX_APPEARANCE_RECEIPT(FILE)
%   writes FILE instead.
%
%   Preconditions:
%     - MATLAB R2025b (AGENTS.md: an R2026a run is never acceptance).
%     - pyenv points at a Python with ezc3d (the world-frame case reads the
%       capture through it).
%
%   Postconditions:
%     - The receipt records the release, the SHA-256 of the committed
%       appearance file (CRLF folded to LF, as the Python exporter hashes it)
%       and each case's outcome.  It is written whatever the outcome; the
%       Python gate (scripts/export_simscape_appearance.py, validate_receipt)
%       rejects a failed, incomplete or stale run.
%
%   Run:  "C:/Program Files/MATLAB/R2025b/bin/matlab.exe" -batch ^
%         "pyenv('Version', '<python312.exe>'); cd <exploratory_gs3dx>; addpath tools; gs3dx_appearance_receipt"
%
%   See also: TEST_GS3DX_APPEARANCE, GS3DX_READ_APPEARANCE.

    arguments
        out_file (1,1) string = ""
    end
    release = version('-release');
    if ~strcmp(release, '2025b')
        error('gs3dx:appearance', 'Acceptance needs MATLAB R2025b, this is R%s', release);
    end
    info = gs3dx_setup();
    repo = fileparts(fileparts(fileparts(fileparts(fileparts(fileparts(info.root))))));
    if out_file == ""
        out_file = fullfile(repo, 'docs', 'development', 'full_body_models', 'evidence', ...
            'appearance', 'engines', 'simscape', 'r9c_test_gs3dx_appearance_receipt.json');
    end
    app_file = fullfile(info.root, 'appearance', 'gs3dx_appearance.v1.json');

    results = run(matlab.unittest.TestSuite.fromFile( ...
        fullfile(info.root, 'tests', 'test_gs3dx_appearance.m')));
    tests = struct('name', {}, 'passed', {}, 'failed', {}, 'incomplete', {}, 'duration_s', {});
    for r = results(:).'
        parts = split(string(r.Name), '/');
        tests(end + 1) = struct('name', char(parts(end)), 'passed', r.Passed, ... %#ok<AGROW>
            'failed', r.Failed, 'incomplete', r.Incomplete, 'duration_s', round(r.Duration, 3));
    end
    py = pyenv();
    receipt = struct( ...
        'schema_version', 'simscape-appearance-receipt/v1', ...
        'issue', 12690, ...
        'epic', 12678, ...
        'matlab_release', release, ...
        'matlab_version', version, ...
        'python_version', char(py.Version), ...
        'model', char(gs3dx_names().variants.human), ...
        'appearance_file', 'src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab/exploratory_gs3dx/appearance/gs3dx_appearance.v1.json', ...
        'appearance_sha256', local_sha256_lf(app_file), ...
        'unittest', 'src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab/exploratory_gs3dx/tests/test_gs3dx_appearance.m', ...
        'generated_utc', char(datetime('now', 'TimeZone', 'UTC', 'Format', 'yyyy-MM-dd''T''HH:mm:ss''Z''')), ...
        'tests', tests);
    out_dir = fileparts(out_file);
    if ~isfolder(out_dir)
        mkdir(out_dir);
    end
    fid = fopen(out_file, 'w', 'n', 'UTF-8');
    assert(fid ~= -1, 'gs3dx:appearance', 'Cannot open %s', out_file);
    closer = onCleanup(@() fclose(fid));
    fwrite(fid, [jsonencode(receipt, 'PrettyPrint', true) newline], 'char');
end

function hex = local_sha256_lf(file)
% SHA-256 of the file's bytes with CR removed (matches appearance_sha256).
    fid = fopen(file, 'r');
    assert(fid ~= -1, 'gs3dx:appearance', 'Cannot open %s', file);
    closer = onCleanup(@() fclose(fid));
    bytes = fread(fid, inf, '*uint8');
    bytes = bytes(bytes ~= 13);
    md = java.security.MessageDigest.getInstance('SHA-256');
    md.update(bytes);
    hex = lower(reshape(dec2hex(typecast(md.digest(), 'uint8'), 2).', 1, []));
end
