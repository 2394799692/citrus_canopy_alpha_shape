function [xyz, uniqueXYZ] = standardize_xyz(xyz)
% Preserve the unique pre-translation coordinates as an optional second output.
xyz = double(xyz);
xyz = xyz(all(isfinite(xyz),2),:);
xyz = unique(xyz,'rows');
assert(size(xyz,1)>=4,'At least four unique finite points are required.');
uniqueXYZ = xyz;
xyz = xyz-min(xyz,[],1);
end

