function feat = extract_quality_features( ...
    xyz, ...
    seed, ...
    nnQueryCap, ...
    pcaSampleCap, ...
    voxelGrid, ...
    profileBins, ...
    angularBins)
% Returns the 67 descriptors in feature_catalog.csv order.
% Run on a finite, deduplicated observed cloud in metres.
% Defaults used throughout the article are 5000, 100000, 12, 12, and 36.

    xyz = double(xyz);

    n = size(xyz, 1);

    if n < 4
        error('Point cloud has fewer than four points.');
    end

    epsVal = 1e-12;

    minXYZ = min(xyz, [], 1);
    maxXYZ = max(xyz, [], 1);
    rangeXYZ = maxXYZ - minXYZ;

    dx = rangeXYZ(1);
    dy = rangeXYZ(2);
    dz = rangeXYZ(3);

    horizontalArea = dx * dy;
    bboxVolume = dx * dy * dz;
    bboxDiag = norm(rangeXYZ);

    horizontalScale = sqrt(max(horizontalArea, epsVal));

    pointDensity = n / max(bboxVolume, epsVal);

    spacingProxy = (max(bboxVolume, epsVal) / n)^(1 / 3);

    heightToHorizontal = dz / max(horizontalScale, epsVal);

    %% Nearest-neighbor descriptors

    nQuery = min(nnQueryCap, n);

    s1 = RandStream('mt19937ar', 'Seed', seed);

    if nQuery < n
        qIdx = randperm(s1, n, nQuery);
    else
        qIdx = 1:n;
    end

    queryXYZ = xyz(qIdx, :);

    [~, Dnn] = knnsearch(xyz, queryXYZ, 'K', 2);

    nn = Dnn(:, 2);
    nn = nn(isfinite(nn));

    if isempty(nn)
        error('No finite nearest-neighbor distances.');
    end

    nnMean = mean(nn);
    nnMedian = median(nn);
    nnSD = std(nn, 0);
    nnCV = nnSD / max(nnMean, epsVal);

    nnQ10 = prctile(nn, 10);
    nnQ90 = prctile(nn, 90);
    nnQ90Q10 = nnQ90 / max(nnQ10, epsVal);

    %% Normalized voxel occupancy

    denom = rangeXYZ;
    denom(denom <= epsVal) = 1;

    u = (xyz - minXYZ) ./ denom;

    b = floor(u * voxelGrid) + 1;
    b = min(max(b, 1), voxelGrid);

    lin = sub2ind( ...
        [voxelGrid, voxelGrid, voxelGrid], ...
        b(:, 1), b(:, 2), b(:, 3));

    counts = accumarray( ...
        lin, ...
        1, ...
        [voxelGrid^3, 1], ...
        @sum, ...
        0);

    occ = counts(counts > 0);

    voxelOccCount = numel(occ);
    voxelOccFrac = voxelOccCount / (voxelGrid^3);
    voxelEmptyFrac = 1 - voxelOccFrac;

    if voxelOccCount > 1
        voxelCountCV = std(occ, 0) / max(mean(occ), epsVal);
    else
        voxelCountCV = 0;
    end

    pOcc = occ / sum(occ);

    if numel(pOcc) > 1
        voxelEntropy = -sum(pOcc .* log(pOcc)) / log(numel(pOcc));
    else
        voxelEntropy = 0;
    end

    %% PCA / distribution sample

    nPca = min(pcaSampleCap, n);

    s2 = RandStream('mt19937ar', 'Seed', seed + 99173);

    if nPca < n
        pIdx = randperm(s2, n, nPca);
    else
        pIdx = 1:n;
    end

    xp = xyz(pIdx, :);

    meanP = mean(xp, 1);
    xc = xp - meanP;

    Cp = (xc' * xc) / max(1, size(xc, 1));

    [Vp, Dp] = eig(Cp);
    eigP = diag(Dp);
    [eigP, ordP] = sort(eigP, 'descend');
    Vp = Vp(:, ordP);

    eigP = max(eigP, 0);

    eigSum = sum(eigP);

    if eigSum <= epsVal
        prop = [0; 0; 0];
    else
        prop = eigP / eigSum;
    end

    l1 = eigP(1);
    l2 = eigP(2);
    l3 = eigP(3);

    linearity = (l1 - l2) / max(l1, epsVal);
    planarity = (l2 - l3) / max(l1, epsVal);
    scattering = l3 / max(l1, epsVal);

    Cxy = (xc(:, 1:2)' * xc(:, 1:2)) / max(1, size(xc, 1));
    eXY = sort(eig(Cxy), 'descend');
    horizontalAnisotropy = (eXY(1) - eXY(2)) / max(eXY(1), epsVal);

    bboxCenter = (minXYZ + maxXYZ) / 2;
    centroidFullCurrent = mean(xyz, 1);
    centroidBBoxOffset = ...
        norm(centroidFullCurrent - bboxCenter) / max(bboxDiag, epsVal);

    pc1Score = xc * Vp(:, 1);
    pc2Score = xc * Vp(:, 2);
    zScore = xp(:, 3) - mean(xp(:, 3));

    pc1Skew = moment_skewness(pc1Score);
    pc2Skew = moment_skewness(pc2Score);
    zSkew = moment_skewness(zScore);

    pc1Kurt = moment_kurtosis(pc1Score);
    pc2Kurt = moment_kurtosis(pc2Score);
    zKurt = moment_kurtosis(zScore);

    pc1QA = quantile_asymmetry(pc1Score);
    pc2QA = quantile_asymmetry(pc2Score);
    zQA = quantile_asymmetry(zScore);

    [pc1CV, pc1Ent, pc1MinMean, pc1Edge, pc1Jump] = ...
        profile_features(pc1Score, profileBins);

    [pc2CV, pc2Ent, pc2MinMean, pc2Edge, pc2Jump] = ...
        profile_features(pc2Score, profileBins);

    [zCV, zEnt, zMinMean, zEdge, zJump] = ...
        profile_features(zScore, profileBins);

    %% Angular coverage

    xyP = xp(:, 1:2);
    xyCent = mean(xyP, 1);
    xyc = xyP - xyCent;

    ang = atan2(xyc(:, 2), xyc(:, 1));
    ang(ang < 0) = ang(ang < 0) + 2*pi;

    aBin = floor(ang / (2*pi) * angularBins) + 1;
    aBin = min(max(aBin, 1), angularBins);

    aCounts = accumarray( ...
        aBin, ...
        1, ...
        [angularBins, 1], ...
        @sum, ...
        0);

    angularCoverage = sum(aCounts > 0) / angularBins;

    pAng = aCounts / max(sum(aCounts), 1);
    pNonzero = pAng(pAng > 0);

    if isempty(pNonzero)
        angularEntropy = 0;
    else
        angularEntropy = ...
            -sum(pNonzero .* log(pNonzero)) / log(angularBins);
    end

    maxGapBins = longest_circular_zero_run(aCounts == 0);
    angularMaxGapDeg = maxGapBins * 360 / angularBins;

    %% Normalized spacing

    nnMedianOverDiag = nnMedian / max(bboxDiag, epsVal);
    nnQ90OverDiag = nnQ90 / max(bboxDiag, epsVal);
    spacingProxyOverDiag = spacingProxy / max(bboxDiag, epsVal);

    %% Output in exact FEATURE_NAMES order

    feat = [ ...
        n, ...
        log10(max(n, 1)), ...
        dx, ...
        dy, ...
        dz, ...
        horizontalArea, ...
        bboxVolume, ...
        bboxDiag, ...
        horizontalScale, ...
        pointDensity, ...
        spacingProxy, ...
        heightToHorizontal, ...
        nQuery, ...
        nnMean, ...
        nnMedian, ...
        nnSD, ...
        nnCV, ...
        nnQ10, ...
        nnQ90, ...
        nnQ90Q10, ...
        voxelGrid, ...
        voxelOccCount, ...
        voxelOccFrac, ...
        voxelEmptyFrac, ...
        voxelCountCV, ...
        voxelEntropy, ...
        eigP(1), ...
        eigP(2), ...
        eigP(3), ...
        prop(1), ...
        prop(2), ...
        prop(3), ...
        linearity, ...
        planarity, ...
        scattering, ...
        horizontalAnisotropy, ...
        centroidBBoxOffset, ...
        pc1Skew, ...
        pc2Skew, ...
        zSkew, ...
        pc1Kurt, ...
        pc2Kurt, ...
        zKurt, ...
        pc1QA, ...
        pc2QA, ...
        zQA, ...
        pc1CV, ...
        pc1Ent, ...
        pc1MinMean, ...
        pc1Edge, ...
        pc1Jump, ...
        pc2CV, ...
        pc2Ent, ...
        pc2MinMean, ...
        pc2Edge, ...
        pc2Jump, ...
        zCV, ...
        zEnt, ...
        zMinMean, ...
        zEdge, ...
        zJump, ...
        angularCoverage, ...
        angularEntropy, ...
        angularMaxGapDeg, ...
        nnMedianOverDiag, ...
        nnQ90OverDiag, ...
        spacingProxyOverDiag ...
        ];

end


%% =========================================================================
% Local function: skewness from moments
% ==========================================================================
function s = moment_skewness(x)

    x = double(x(:));
    x = x(isfinite(x));

    if numel(x) < 3
        s = NaN;
        return;
    end

    mu = mean(x);
    d = x - mu;

    m2 = mean(d.^2);

    if m2 <= 1e-20
        s = 0;
        return;
    end

    m3 = mean(d.^3);

    s = m3 / (m2^(3/2));

end


%% =========================================================================
% Local function: kurtosis (normal distribution approximately 3)
% ==========================================================================
function k = moment_kurtosis(x)

    x = double(x(:));
    x = x(isfinite(x));

    if numel(x) < 4
        k = NaN;
        return;
    end

    mu = mean(x);
    d = x - mu;

    m2 = mean(d.^2);

    if m2 <= 1e-20
        k = 0;
        return;
    end

    m4 = mean(d.^4);

    k = m4 / (m2^2);

end


%% =========================================================================
% Local function: quantile asymmetry
% ==========================================================================
function q = quantile_asymmetry(x)

    x = double(x(:));
    x = x(isfinite(x));

    if isempty(x)
        q = NaN;
        return;
    end

    p = prctile(x, [10, 50, 90]);

    denom = p(3) - p(1);

    if abs(denom) <= 1e-20
        q = 0;
    else
        q = (p(3) + p(1) - 2*p(2)) / denom;
    end

end


%% =========================================================================
% Local function: 1D profile descriptors
% ==========================================================================
function [cvVal, entVal, minToMean, edgeImbalance, maxJump] = ...
    profile_features(x, nBins)

    x = double(x(:));
    x = x(isfinite(x));

    epsVal = 1e-12;

    if isempty(x)

        cvVal = NaN;
        entVal = NaN;
        minToMean = NaN;
        edgeImbalance = NaN;
        maxJump = NaN;
        return;

    end

    xmin = min(x);
    xmax = max(x);

    if xmax - xmin <= epsVal

        counts = zeros(nBins, 1);
        counts(1) = numel(x);

    else

        u = (x - xmin) / (xmax - xmin);

        b = floor(u * nBins) + 1;
        b = min(max(b, 1), nBins);

        counts = accumarray( ...
            b, ...
            1, ...
            [nBins, 1], ...
            @sum, ...
            0);

    end

    meanCount = mean(counts);

    if meanCount <= epsVal

        cvVal = 0;
        minToMean = 0;
        edgeImbalance = 0;
        maxJump = 0;

    else

        cvVal = std(counts, 0) / meanCount;
        minToMean = min(counts) / meanCount;
        edgeImbalance = abs(counts(1) - counts(end)) / meanCount;

        if nBins > 1
            maxJump = max(abs(diff(counts))) / meanCount;
        else
            maxJump = 0;
        end

    end

    p = counts / max(sum(counts), 1);
    p = p(p > 0);

    if numel(p) <= 1
        entVal = 0;
    else
        entVal = -sum(p .* log(p)) / log(nBins);
    end

end


%% =========================================================================
% Local function: longest circular run of zeros
% ==========================================================================
function maxRun = longest_circular_zero_run(isZero)

    z = logical(isZero(:));

    n = numel(z);

    if n == 0

        maxRun = 0;
        return;

    end

    if all(z)

        maxRun = n;
        return;

    end

    zz = [z; z];

    maxRun = 0;
    current = 0;

    for i = 1:numel(zz)

        if zz(i)

            current = current + 1;
            maxRun = max(maxRun, current);

        else

            current = 0;

        end

    end

    maxRun = min(maxRun, n);

end
