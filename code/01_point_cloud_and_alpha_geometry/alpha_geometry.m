function [area,vol,status] = alpha_geometry(xyz,alphas,reuse)
% Whole-cloud Alpha Shape boundary area (m^2) and enclosed volume (m^3).
% Set reuse=false to follow the archived scales' independent-object calls.
% Set reuse=true to follow the added conditions' reusable-object calls.
% MATLAB defaults are HoleThreshold = 0 and RegionThreshold = 0.

arguments
    xyz (:,3) double
    alphas (1,:) double {mustBePositive} = [.02 .03 .05 .075 .75]
    reuse (1,1) logical = true
end
q = xyz - min(xyz,[],1);
area = nan(1,numel(alphas));
vol = area;
status = strings(size(area));
shape = [];
for j = 1:numel(alphas)
    try
        if ~reuse || isempty(shape)
            shape = alphaShape(q(:,1),q(:,2),q(:,3),alphas(j));
        else
            shape.Alpha = alphas(j);
        end
        area(j) = surfaceArea(shape);
        vol(j) = volume(shape);
        if reuse && ~(all(isfinite([area(j),vol(j)])) && area(j)>0 && vol(j)>0)
            status(j) = "Nonpositive";
        elseif all(isfinite([area(j),vol(j)]))
            status(j) = "OK";
        else
            status(j) = "NONFINITE";
        end
    catch err
        shape = [];
        if reuse && strlength(string(err.identifier))>0
            status(j) = string(err.identifier);
        else
            status(j) = "FAILED";
        end
    end
end
end

