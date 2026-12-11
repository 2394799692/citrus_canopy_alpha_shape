function [geometry, descriptors] = canopy_design(xyz, numericKey, legacyFirstRow)
% Reproduce the matched-count design for a single tree in metre XYZ.
% numericKey is the deterministic integer used in the seed formulas.
% legacyFirstRow is the one-based full-cloud row of this tree in the
% original cohort's descriptor export. Use 1 for a new stand-alone example.
% Returns 325 candidate geometries and 65 rows of cloud descriptors.

arguments
    xyz (:,3) double
    numericKey (1,1) double {mustBeInteger,mustBeNonnegative}
    legacyFirstRow (1,1) double {mustBeInteger,mustBePositive} = 1
end

[xyz, originalXYZ] = standardize_xyz(xyz);
n = size(xyz,1);
retentions = [90 85 75 65 60 50 25 10];
alphas = [.02 .03 .05 .075 .75];
modes = ["Rand1","Rand2","PC1_pos","PC1_neg","PC2_pos","PC2_neg","Upper","Lower"];
legacyRetention = [75 50 25 10];
% Reuse the original ground-data ordering for the 40 new descriptor seeds.
addedIndex = 0;
% Archived feature order: full, 8 random states, then 16 horizontal states.
legacyBase = 17000000 + numericKey*10000 + legacyFirstRow;

masks = horizontal_masks(xyz);
legacyMasks = horizontal_masks(originalXYZ);
z = xyz(:,3)/max(eps,max(xyz(:,3)));
[~,i5] = sort(z,'ascend');
[~,i6] = sort(-z,'ascend');
masks = [masks,{i5,i6}];

state = strings(65,1);
pattern = strings(65,1);
retention = nan(65,1);
kept = nan(65,1);
sampleSeed = nan(65,1);
descriptorSeed = nan(65,1);
features = nan(65,67);
area = nan(65,5);
vol = nan(65,5);
status = strings(65,5);
state(1) = "Full";
pattern(1) = "Full";
retention(1) = 1;
kept(1) = n;
descriptorSeed(1) = legacyBase;
[area(1,:),vol(1,:),status(1,:)] = alpha_geometry(originalXYZ,alphas,false);
features(1,:) = extract_quality_features(originalXYZ,descriptorSeed(1),5000,100000,12,12,36);

% Protect the caller's MATLAB random stream. Each random mask has its own seed.
originalRng = rng;
restoreRng = onCleanup(@() rng(originalRng));
row = 1;
for percent = retentions
    legacy = find(legacyRetention==percent,1);
    k = max(4,round(n*percent/100));
    for j = 1:8
        row = row+1;
        state(row) = "R"+string(percent)+"_"+modes(j);
        pattern(row) = modes(j);
        retention(row) = percent/100;
        kept(row) = k;
        archived = ~isempty(legacy) && j<=6;
        if j<=2
            sampleSeed(row) = 2026 + numericKey*100000 + percent*100 + j;
            rng(sampleSeed(row),'twister');
            indices = randperm(n,k);
        elseif archived
            indices = legacyMasks{j-2}(1:k);
        else
            indices = masks{j-2}(1:k);
        end
        if archived
            if j<=2
                offset = (legacy-1)*2+j;
            else
                offset = 8+(legacy-1)*4+(j-2);
            end
            descriptorSeed(row) = legacyBase+offset;
            current = originalXYZ(indices,:);
        else
            addedIndex = addedIndex+1;
            descriptorSeed(row) = 34000000+numericKey*1000+addedIndex;
            current = xyz(indices,:);
        end
        features(row,:) = extract_quality_features(current,descriptorSeed(row),5000,100000,12,12,36);
        [area(row,:),vol(row,:),status(row,:)] = alpha_geometry(current,alphas,~archived);
    end
end
assert(addedIndex==40)

lookup = fullfile(fileparts(mfilename('fullpath')),'..', ...
    '02_quality_descriptor_extraction','feature_catalog.csv');
catalog = readtable(lookup,'TextType','string');
names = cellstr(catalog.Feature(1:67));
meta = table(state,pattern,retention,kept,kept/n,sampleSeed,descriptorSeed, ...
    'VariableNames',{'ConditionID','Mechanism','Retention','KeptN','ActualRetention','Seed','DescriptorSeed'});
descriptors = [meta,array2table(features,'VariableNames',names)];

areaRef = area(1,alphas==.05);
volRef = vol(1,alphas==.05);
keyRows = repelem((1:65)',5);
geometry = meta(keyRows,{'ConditionID','Mechanism','Retention','KeptN'});
geometry.Alpha = repmat(alphas(:),65,1);
geometry.Area = reshape(area.',[],1);
geometry.Volume = reshape(vol.',[],1);
geometry.Status = reshape(status.',[],1);
geometry.AreaRef = repmat(areaRef,height(geometry),1);
geometry.VolumeRef = repmat(volRef,height(geometry),1);
geometry.AreaBias = relative_bias(geometry.Area,areaRef);
geometry.VolumeBias = relative_bias(geometry.Volume,volRef);
geometry.AreaAE = abs(geometry.AreaBias);
geometry.VolumeAE = abs(geometry.VolumeBias);
end

function masks = horizontal_masks(xyz)
xy = xyz(:,1:2) - mean(xyz(:,1:2),1);
[V,E] = eig((xy'*xy)/size(xyz,1));
[~,order] = sort(diag(E),'descend');
pc1 = V(:,order(1));
[~,mx] = max(abs(pc1));
if pc1(mx)<0
    pc1 = -pc1;
end
pc2 = [-pc1(2);pc1(1)];
[~,i1] = sort(xy*pc1,'ascend');
[~,i2] = sort(xy*(-pc1),'ascend');
[~,i3] = sort(xy*pc2,'ascend');
[~,i4] = sort(xy*(-pc2),'ascend');
masks = {i1,i2,i3,i4};
end

function bias = relative_bias(value,reference)
% Absolute errors are based on positive references, as in the frozen analysis.
bias = nan(size(value));
if isfinite(reference) && reference>0
    bias = (value/reference-1)*100;
end
end

