function receipt = gs3dx_appearance_render(capture_file, out_dir)
%GS3DX_APPEARANCE_RENDER  Render R2025b GS3DX_Human address stills (R9c, #12690).
%
%   Applies gs3dx_appearance.v1.json via GS3DX_APPLY_APPEARANCE, solves address
%   IK (frame 1), renders face-on and down-the-line 960x720 PNGs headlessly via
%   GS3DX_RENDER (visible=false), verifies world-frame trunk ML > AP, and writes
%   r9c_simscape_appearance_render_receipt.json. Requires MATLAB R2025b.
%   See also: GS3DX_APPEARANCE_RECEIPT, GS3DX_APPLY_APPEARANCE, GS3DX_RENDER.

    arguments
        capture_file (1,:) char = ''
        out_dir (1,1) string = ""
    end
    release = version('-release');
    if ~strcmp(release, '2025b')
        error('gs3dx:appearance', 'Acceptance needs MATLAB R2025b, this is R%s', release);
    end
    info = gs3dx_setup();
    repo = fileparts(fileparts(fileparts(fileparts(fileparts(fileparts(info.root))))));
    if out_dir == ""
        out_dir = fullfile(repo, 'docs', 'development', 'full_body_models', 'evidence', ...
            'appearance', 'engines', 'simscape');
    end
    if ~isfolder(out_dir), mkdir(out_dir); end
    mdl = char(gs3dx_names().variants.human);
    app_file = fullfile(info.root, 'appearance', 'gs3dx_appearance.v1.json');
    app = gs3dx_read_appearance(app_file);

    jc = gs3dx_capture_joint_centres(gs3dx_capture_markers(capture_file));
    ik = gs3dx_whole_body_ik(jc, model=mdl, frames=1, ...
        calibration_frames=1, calibration_rounds=1, posture_weight=0.05, backward=false);

    view_specs = { ...
        'face_on', 'face-on', 'r9c_driver_simscape_face_on_address.png'; ...
        'down_the_line', 'down-the-line', 'r9c_driver_simscape_down_the_line_address.png'};
    views = struct('view', {}, 'simscape_still', {}, 'simscape_sha256', {}, ...
        'width_px', {}, 'height_px', {});
    chest_ratio = NaN; pelvis_ratio = NaN;
    for k = 1:size(view_specs, 1)
        png_name = view_specs{k, 3};
        png_path = fullfile(char(out_dir), png_name);
        load_system(mdl);
        gs3dx_apply_appearance(mdl, app);
        out = gs3dx_render(mdl, ik, stills=1, still_files=string(png_name), ...
            view=view_specs{k, 2}, resolution=[960 720], output_dir=char(out_dir), ...
            ground=true, visible=false);
        if k == 1
            [chest_ratio, pelvis_ratio] = local_trunk_ratios(out.solids, jc);
            assert(chest_ratio > 1.0 && pelvis_ratio > 1.0, 'gs3dx:appearance', ...
                'Trunk ML/AP must exceed 1.0 (chest=%.4f, pelvis=%.4f)', chest_ratio, pelvis_ratio);
        end
        im = imfinfo(png_path);
        rel_path = strrep(erase(png_path, [repo filesep]), '\', '/');
        views(end + 1) = struct('view', view_specs{k, 1}, 'simscape_still', rel_path, ... %#ok<AGROW>
            'simscape_sha256', local_sha256(png_path, false), ...
            'width_px', im.Width, 'height_px', im.Height);
    end

    py = pyenv();
    receipt = struct('schema_version', 'simscape-appearance-render-receipt/v1', ...
        'issue', 12690, 'epic', 12678, 'matlab_release', release, 'matlab_version', version, ...
        'python_version', char(py.Version), 'model', mdl, 'renderer', 'gs3dx_render.m', ...
        'appearance_file', 'src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab/exploratory_gs3dx/appearance/gs3dx_appearance.v1.json', ...
        'appearance_sha256', local_sha256(app_file, true), ...
        'chest_ml_over_ap', round(chest_ratio, 4), 'pelvis_ml_over_ap', round(pelvis_ratio, 4), ...
        'generated_utc', char(datetime('now', 'TimeZone', 'UTC', 'Format', 'yyyy-MM-dd''T''HH:mm:ss''Z''')), ...
        'views', views);
    receipt_file = fullfile(char(out_dir), 'r9c_simscape_appearance_render_receipt.json');
    fid = fopen(receipt_file, 'w', 'n', 'UTF-8');
    assert(fid ~= -1, 'gs3dx:appearance', 'Cannot open %s', receipt_file);
    closer = onCleanup(@() fclose(fid));
    fwrite(fid, [jsonencode(receipt, 'PrettyPrint', true) newline], 'char');
end

function [chest_ratio, pelvis_ratio] = local_trunk_ratios(solids, jc)
    solid = @(n) solids(endsWith([solids.name], "/" + n));
    extent = @(s, d) norm((s.pose.R(:, :, 1).' * d) .* s.params.radii(:));
    horiz = @(d, spine) (d - spine * (spine.' * d)) / norm(d - spine * (spine.' * d));
    chest = solid("Chest"); spine = chest.pose.R(:, 3, 1);
    sho = horiz(solid("R Shoulder").pose.P(:, 1) - solid("L Shoulder").pose.P(:, 1), spine);
    chest_ratio = extent(chest, sho) / extent(chest, cross(sho, spine) / norm(cross(sho, spine)));
    pel = solid("Pelvis"); spine = pel.pose.R(:, 3, 1);
    hip = horiz(jc.hip_R(:, 1) - jc.hip_L(:, 1), spine);
    pelvis_ratio = extent(pel, hip) / extent(pel, cross(hip, spine) / norm(cross(hip, spine)));
end

function hex = local_sha256(file, fold_cr)
    fid = fopen(file, 'r');
    assert(fid ~= -1, 'gs3dx:appearance', 'Cannot open %s', file);
    closer = onCleanup(@() fclose(fid));
    bytes = fread(fid, inf, '*uint8');
    if fold_cr, bytes = bytes(bytes ~= 13); end
    md = java.security.MessageDigest.getInstance('SHA-256');
    md.update(bytes);
    hex = lower(reshape(dec2hex(typecast(md.digest(), 'uint8'), 2).', 1, []));
end
