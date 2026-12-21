"""classic_unsup.py - Phase 3 unsupervised CPU collection C (36 classic algorithms), first-pass check (S). CPU only.

    python p3/classic_unsup.py --model kmeans            # see --list
Four groups (one Workshop repository each, decision 12 of the registry):

1. Clustering (12) - kmeans kmedoids dbscan hdbscan optics meanshift birch spectral agglomerative
   affinity_propagation fuzzy_cmeans som.
   Data: Crop36 ResNet-18 features (data/crop36_r18.npz from p3/prep_p3feat.py), a fixed stratified 3000-crop subset
   of the test split, standardised, PCA 50 (fitted on the train split). k = 36 where the method takes k.
   Metric: NMI with the 36 classes (also Hungarian ACC). Reference: NMI of the same cluster sizes at random.
   Pass: NMI > reference + 0.05.
2. Dimensionality reduction and UQ (14) - pca kernel_pca incremental_pca ica nmf isomap lle hessian_lle
   laplacian_eigenmaps diffusion_maps tsne umap robust_pca m_pce.
   Data: the same 3000 crops, 512-d features (NMF on the raw non-negative features, the others standardised).
   Embedding dimension 10 (t-SNE 2, Hessian LLE 5). Metric: 5-NN accuracy (5-fold) in the embedding.
   Reference: the same for a Gaussian random projection to the same dimension. Pass: above the reference.
   m-PCE (manifold PCE, UQ of a black-box function): 20-d correlated inputs generated from a 3-d latent, output =
   Ishigami function of the latent; PCA to 3-d, Legendre PCE of total degree 6 by least squares on 300 samples.
   Metric: test RMSE / std(y) (mean predictor = 1.0). Pass: below 0.5.
3. Statistical anomaly detection (6) - isolation_forest lof ocsvm hbos copod ecod.
   Data: KITTI tracking OXTS (17 channels: velocities, accelerations, angular rates), windows of 20 frames
   (stride 10), 5 statistics per channel. Fit on clean windows of sequences 0000-0015; test on 0016-0020 with
   faults injected into 30 % of the windows (bias, drift, stuck, noise, spike on one random channel).
   Metric: window AUROC. Pass: AUROC >= 0.6 (Phase 1 anomaly rule).
4. 3D geometric change detection (4) - m3c2 c2c c2m octree.
   Data: 10 KITTI velodyne scans (KITTI_5k val list). Reference = 70 % random subsample; compared = another 70 %
   subsample + 2 cm noise + 3 inserted box objects + 2 displaced point patches (ground truth = those points).
   Metric: per-point change AUROC on the compared cloud. Pass: AUROC >= 0.6.

Workshop implementations: scikit-learn / umap-learn where available; K-Medoids (alternating), Fuzzy C-Means,
SOM, Diffusion Maps, Robust PCA (PCP, inexact ALM), m-PCE, HBOS, COPOD, ECOD, M3C2, C2M (local fan mesh of the
8 nearest reference points), octree (3 voxel levels) are written here in numpy/scipy. Simplifications are noted
in the NOTES of each model and in result.json.
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p3common import DATA, auroc, cluster_acc, finish, make_run, nmi, nmi_chance, seed  # noqa: E402

DS = Path(os.environ.get("P3_DS", "<data_root>/Physical_AI/datasets"))
GROUPS = {
    "clu": ["kmeans", "kmedoids", "dbscan", "hdbscan", "optics", "meanshift", "birch", "spectral",
            "agglomerative", "affinity_propagation", "fuzzy_cmeans", "som"],
    "dr": ["pca", "kernel_pca", "incremental_pca", "ica", "nmf", "isomap", "lle", "hessian_lle",
           "laplacian_eigenmaps", "diffusion_maps", "tsne", "umap", "robust_pca", "m_pce"],
    "sad": ["isolation_forest", "lof", "ocsvm", "hbos", "copod", "ecod"],
    "g3d": ["m3c2", "c2c", "c2m", "octree"],
}
GROUP_OF = {m: g for g, ms in GROUPS.items() for m in ms}
NOTES = {
    "kmeans": "k-means++ init, 10 restarts (Lloyd 1982 / Arthur & Vassilvitskii 2007)",
    "kmedoids": "K-Medoids, alternating (Voronoi iteration) update with k-means++ seeding (PAM swap phase omitted)",
    "dbscan": "DBSCAN (Ester et al. 1996), min_samples 10, eps = median 10-NN distance (fixed rule, not tuned)",
    "hdbscan": "HDBSCAN (Campello et al. 2013), scikit-learn, min_cluster_size 15; noise kept as its own label",
    "optics": "OPTICS (Ankerst et al. 1999), min_samples 10, xi 0.05 cluster extraction",
    "meanshift": "Mean Shift (Comaniciu & Meer 2002), bandwidth from scikit-learn estimate (quantile 0.05)",
    "birch": "BIRCH (Zhang et al. 1996), threshold 0.5, global step = agglomerative to 36 clusters",
    "spectral": "Spectral clustering (Ng et al. 2002), 10-NN affinity graph, k-means on the embedding",
    "agglomerative": "Agglomerative clustering, Ward linkage, 36 clusters",
    "affinity_propagation": "Affinity Propagation (Frey & Dueck 2007), damping 0.9, median preference",
    "fuzzy_cmeans": "Fuzzy C-Means (Bezdek 1981), m = 2, 36 clusters, 150 iterations, hard label = argmax membership",
    "som": "Self-Organizing Map (Kohonen 1982), 6 x 6 grid, 20 epochs, Gaussian neighbourhood decaying 3 -> 0.5",
    "pca": "PCA, 10 components",
    "kernel_pca": "Kernel PCA (Schoelkopf et al. 1998), RBF kernel, gamma = 1 / n_features",
    "incremental_pca": "Incremental PCA (Ross et al. 2008), batches of 500",
    "ica": "FastICA (Hyvaerinen 1999), 10 components, unit-variance whitening",
    "nmf": "NMF (Lee & Seung 1999), 10 components on the raw non-negative ResNet features, nndsvda init",
    "isomap": "Isomap (Tenenbaum et al. 2000), 15 neighbours",
    "lle": "LLE (Roweis & Saul 2000), 15 neighbours, standard method",
    "hessian_lle": "Hessian LLE (Donoho & Grimes 2003), 5 components, 25 neighbours, dense solver",
    "laplacian_eigenmaps": "Laplacian Eigenmaps (Belkin & Niyogi 2003) = scikit-learn SpectralEmbedding, 15 neighbours",
    "diffusion_maps": "Diffusion Maps (Coifman & Lafon 2006), Gaussian kernel eps = median sq. distance, alpha 1, t 1",
    "tsne": "t-SNE (van der Maaten & Hinton 2008), 2 components, perplexity 30",
    "umap": "UMAP (McInnes et al. 2018), umap-learn, 10 components, 15 neighbours",
    "robust_pca": "Robust PCA by principal component pursuit (Candes et al. 2011), inexact ALM, then PCA 10 of the "
                  "low-rank part",
    "m_pce": "Manifold PCE (Kontolati et al. 2022 style): PCA input reduction 20 -> 3, Legendre PCE total degree 6, "
             "least squares; Ishigami function on the latent as the black box",
    "isolation_forest": "Isolation Forest (Liu et al. 2008), 200 trees",
    "lof": "Local Outlier Factor (Breunig et al. 2000), 20 neighbours, novelty mode",
    "ocsvm": "One-Class SVM (Schoelkopf et al. 2001), RBF, nu 0.05",
    "hbos": "HBOS (Goldstein & Dengel 2012), 20 equal-width bins per feature",
    "copod": "COPOD (Li et al. 2020), empirical copula tails; per dimension max(skew-corrected tail, mean of both tails), summed",
    "ecod": "ECOD (Li et al. 2022), empirical CDF tails; per dimension max(left, right, skew-corrected tail), summed",
    "m3c2": "M3C2 (Lague et al. 2013), core = compared points, normal from 15 reference neighbours, cylinder "
            "radius max(0.3 m, 10th-neighbour distance) for the falling LiDAR density, half length max(1 m, 2r), "
            "no registration-error term",
    "c2c": "Cloud-to-cloud nearest-neighbour distance",
    "c2m": "Cloud-to-mesh: distance to a local fan mesh of the 8 nearest reference points (Workshop stand-in for a "
           "full reference surface mesh)",
    "octree": "Octree occupancy change at 3 levels (0.2 / 0.4 / 0.8 m voxels); score = number of levels where the "
              "point's voxel is empty in the reference",
}
STAGE = {"clu": "S-fit", "dr": "S-fit", "sad": "S-fit", "g3d": "S-run"}


# ================================================================== 1. data
def crop_feats(n=3000):
    p = DATA / "crop36_r18.npz"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing - run the prep_p3feat job first")
    z = np.load(p)
    rng = np.random.default_rng(777)                    # fixed subset for every method and seed
    y = z["y_test"]
    per = max(1, n // len(np.unique(y)))
    idx = np.concatenate([rng.permutation(np.where(y == c)[0])[:per] for c in np.unique(y)])
    idx = np.sort(idx)
    return z["f_train"].astype(np.float64), z["f_test"][idx].astype(np.float64), y[idx]


def std_fit(a):
    mu, sd = a.mean(0), a.std(0) + 1e-6
    return lambda x: (x - mu) / sd


def oxts_windows(root, seqs, win=20, stride=10):
    out = []
    for s in seqs:
        f = root / f"{s:04d}.txt"
        if not f.exists():
            continue
        a = np.loadtxt(f, ndmin=2)[:, 6:23]                 # vn ve vf vl vu ax ay az af al au wx wy wz wf wl wu
        for i in range(0, len(a) - win + 1, stride):
            out.append(a[i:i + win])
    return np.stack(out)


def win_stats(w):
    d = np.diff(w, axis=1)
    return np.concatenate([w.mean(1), w.std(1), np.abs(d).mean(1), np.abs(d).max(1), np.ptp(w, 1)], 1)


def inject(w, sd, rng, frac=0.3):
    w = w.copy()
    lab = np.zeros(len(w), np.int64)
    kinds = []
    for i in np.where(rng.random(len(w)) < frac)[0]:
        c = rng.integers(w.shape[2])
        k = rng.choice(["bias", "drift", "stuck", "noise", "spike"])
        T = w.shape[1]
        if k == "bias":
            w[i, :, c] += 3 * sd[c]
        elif k == "drift":
            w[i, :, c] += np.linspace(0, 4 * sd[c], T)
        elif k == "stuck":
            w[i, :, c] = w[i, 0, c]
        elif k == "noise":
            w[i, :, c] += rng.normal(0, 2 * sd[c], T)
        else:
            w[i, rng.integers(T), c] += 8 * sd[c]
        lab[i] = 1
        kinds.append(k)
    return w, lab, kinds


def velodyne_scans(n=10):
    vel = DS / "KITTI_Object" / "training" / "velodyne"
    lst = DS / "KITTI_5k" / "ImageSets" / "val.txt"
    ids = lst.read_text().split()[:n] if lst.exists() else [p.stem for p in sorted(vel.glob("*.bin"))[:n]]
    scans = []
    for i in ids:
        p = vel / f"{i}.bin"
        if p.exists():
            pts = np.fromfile(p, np.float32).reshape(-1, 4)[:, :3].astype(np.float64)
            m = (np.abs(pts[:, 0]) < 40) & (np.abs(pts[:, 1]) < 25) & (pts[:, 2] > -3)
            scans.append((i, pts[m]))
    if not scans:
        raise FileNotFoundError(f"no velodyne scans under {vel}")
    return scans


def box_surface(c, size, n, rng):
    """n points on the surface of an axis-aligned box (bottom face open)."""
    sx, sy, sz = size
    faces = [(sy * sz, 0), (sy * sz, 1), (sx * sz, 2), (sx * sz, 3), (sx * sy, 4)]
    w = np.array([f[0] for f in faces])
    f = rng.choice(5, n, p=w / w.sum())
    u, v = rng.random(n), rng.random(n)
    p = np.zeros((n, 3))
    p[:, 0] = np.where(f == 0, -sx / 2, np.where(f == 1, sx / 2, (u - .5) * sx))
    p[:, 1] = np.where(f == 2, -sy / 2, np.where(f == 3, sy / 2, np.where(f < 2, (u - .5) * sy, (v - .5) * sy)))
    p[:, 2] = np.where(f == 4, sz, np.where(f < 4, v * sz, 0))
    return p + c


def make_change_pair(pts, rng):
    from scipy.spatial import cKDTree
    n = len(pts)
    ref = pts[rng.random(n) < 0.7]
    cmp_ = pts[rng.random(n) < 0.7]
    cmp_ = cmp_ + rng.normal(0, 0.02, cmp_.shape)
    lab = np.zeros(len(cmp_), np.int64)
    ground = np.percentile(pts[:, 2], 5)
    tree = cKDTree(pts[:, :2])
    added = []
    for _ in range(3):                                   # inserted objects in free space near the sensor
        for _try in range(50):
            c = np.array([rng.uniform(-20, 20), rng.uniform(-12, 12), ground])
            if np.hypot(c[0], c[1]) > 4 and not tree.query_ball_point(c[:2], 2.5):
                break
        size = rng.uniform([1.0, 1.0, 1.0], [4.0, 2.0, 2.0])
        added.append(box_surface(c, size, int(rng.integers(300, 900)), rng))
    for _ in range(2):                                   # displaced patches of above-ground structure
        cand = np.where(cmp_[:, 2] > ground + 0.5)[0]
        if len(cand) == 0:
            break
        ctr = cmp_[rng.choice(cand)]
        sel = np.linalg.norm(cmp_ - ctr, axis=1) < 1.5
        d = rng.normal(size=3)
        d[2] *= 0.3
        cmp_[sel] += d / np.linalg.norm(d) * rng.uniform(0.5, 1.0)
        lab[sel] = 1
    a = np.concatenate(added)
    cmp_ = np.concatenate([cmp_, a])
    lab = np.concatenate([lab, np.ones(len(a), np.int64)])
    return ref, cmp_, lab


# ================================================================== 2. clustering
def run_clustering(m, X, k, rng, run):
    from sklearn import cluster
    if m == "kmeans":
        return cluster.KMeans(k, n_init=10, random_state=int(rng.integers(1e9))).fit_predict(X)
    if m == "kmedoids":
        from scipy.spatial.distance import cdist
        D = cdist(X, X)
        med = [int(rng.integers(len(X)))]
        for _ in range(k - 1):                                    # k-means++ seeding on medoids
            d2 = D[:, med].min(1) ** 2
            med.append(int(rng.choice(len(X), p=d2 / d2.sum())))
        med = np.array(med)
        for it in range(100):
            lab = D[:, med].argmin(1)
            cost = D[np.arange(len(X)), med[lab]].sum()
            run.log(it, loss=cost)
            new = med.copy()
            for c in range(k):
                mem = np.where(lab == c)[0]
                if len(mem):
                    new[c] = mem[D[np.ix_(mem, mem)].sum(1).argmin()]
            if np.array_equal(new, med):
                break
            med = new
        return D[:, med].argmin(1)
    if m == "dbscan":
        from sklearn.neighbors import NearestNeighbors
        d = NearestNeighbors(n_neighbors=11).fit(X).kneighbors(X)[0][:, -1]
        return cluster.DBSCAN(eps=float(np.median(d)), min_samples=10).fit_predict(X)
    if m == "hdbscan":
        return cluster.HDBSCAN(min_cluster_size=15).fit_predict(X)
    if m == "optics":
        return cluster.OPTICS(min_samples=10, xi=0.05).fit_predict(X)
    if m == "meanshift":
        bw = cluster.estimate_bandwidth(X, quantile=0.05, n_samples=1000, random_state=0)
        return cluster.MeanShift(bandwidth=bw, bin_seeding=True).fit_predict(X)
    if m == "birch":
        return cluster.Birch(threshold=0.5, n_clusters=k).fit_predict(X)
    if m == "spectral":
        return cluster.SpectralClustering(k, affinity="nearest_neighbors", n_neighbors=10,
                                          random_state=int(rng.integers(1e9)), assign_labels="kmeans").fit_predict(X)
    if m == "agglomerative":
        return cluster.AgglomerativeClustering(k, linkage="ward").fit_predict(X)
    if m == "affinity_propagation":
        return cluster.AffinityPropagation(damping=0.9, max_iter=500, random_state=0).fit_predict(X)
    if m == "fuzzy_cmeans":
        C = X[rng.choice(len(X), k, replace=False)]
        for it in range(150):
            d = np.maximum(((X[:, None] - C[None]) ** 2).sum(-1), 1e-12)          # squared distances, N x k
            u = 1.0 / (d * (1.0 / d).sum(1, keepdims=True))                       # m = 2 membership
            run.log(it, loss=float((u ** 2 * d).sum()))
            C = (u.T ** 2 @ X) / (u.T ** 2).sum(1, keepdims=True)
        return u.argmax(1)
    if m == "som":
        g = np.array([(i, j) for i in range(6) for j in range(6)], float)
        W = X[rng.choice(len(X), 36, replace=False)].copy()
        E, step = 20, 0
        for ep in range(E):
            sig = 3.0 * (0.5 / 3.0) ** (ep / (E - 1))
            lr = 0.5 * (0.02 / 0.5) ** (ep / (E - 1))
            for i in rng.permutation(len(X)):
                b = ((W - X[i]) ** 2).sum(1).argmin()
                h = np.exp(-((g - g[b]) ** 2).sum(1) / (2 * sig ** 2))
                W += lr * h[:, None] * (X[i] - W)
            qe = float(np.sqrt(((X[:, None] - W[None]) ** 2).sum(-1).min(1)).mean())
            run.log(step, loss=qe)
            step += 1
        return ((X[:, None] - W[None]) ** 2).sum(-1).argmin(1)
    raise ValueError(m)


# ================================================================== 3. dimensionality reduction
def diffusion_maps(X, d):
    from scipy.spatial.distance import cdist
    D2 = cdist(X, X, "sqeuclidean")
    K = np.exp(-D2 / np.median(D2))
    q = K.sum(1)
    K = K / np.outer(q, q)                                   # alpha = 1 normalisation
    s = np.sqrt(K.sum(1))
    A = K / np.outer(s, s)                                   # symmetric conjugate of the Markov matrix
    w, v = np.linalg.eigh(A)
    w, v = w[::-1], v[:, ::-1]
    psi = v / s[:, None]
    return psi[:, 1:d + 1] * w[1:d + 1]


def robust_pca(M, run, iters=100):
    """Principal component pursuit, inexact ALM (Lin et al. 2010)."""
    n1, n2 = M.shape
    lam = 1 / np.sqrt(max(n1, n2))
    norm2 = np.linalg.norm(M, 2)
    Y = M / max(norm2, np.abs(M).max() / lam)
    mu, rho = 1.25 / norm2, 1.5
    L, S = np.zeros_like(M), np.zeros_like(M)
    for it in range(iters):
        U, sv, Vt = np.linalg.svd(M - S + Y / mu, full_matrices=False)
        sv = np.maximum(sv - 1 / mu, 0)
        L = (U * sv) @ Vt
        T = M - L + Y / mu
        S = np.sign(T) * np.maximum(np.abs(T) - lam / mu, 0)
        R = M - L - S
        Y = Y + mu * R
        mu = min(mu * rho, 1e7)
        err = np.linalg.norm(R) / np.linalg.norm(M)
        run.log(it, loss=float(err), rank=int((sv > 0).sum()))
        if err < 1e-7:
            break
    return L, S


def run_dr(m, F_raw, y, rng, run):
    from sklearn import decomposition, manifold
    from sklearn.model_selection import cross_val_score
    from sklearn.neighbors import KNeighborsClassifier
    d = {"tsne": 2, "hessian_lle": 5}.get(m, 10)
    X = std_fit(F_raw)(F_raw)
    rs = int(rng.integers(1e9))
    if m == "pca":
        Z = decomposition.PCA(d, random_state=rs).fit_transform(X)
    elif m == "kernel_pca":
        Z = decomposition.KernelPCA(d, kernel="rbf", gamma=1.0 / X.shape[1], random_state=rs).fit_transform(X)
    elif m == "incremental_pca":
        Z = decomposition.IncrementalPCA(d, batch_size=500).fit_transform(X)
    elif m == "ica":
        Z = decomposition.FastICA(d, whiten="unit-variance", random_state=rs, max_iter=500).fit_transform(X)
    elif m == "nmf":
        mdl = decomposition.NMF(d, init="nndsvda", max_iter=500, random_state=rs)
        Z = mdl.fit_transform(np.maximum(F_raw, 0))
        run.log(mdl.n_iter_, loss=float(mdl.reconstruction_err_))
    elif m == "isomap":
        Z = manifold.Isomap(n_neighbors=15, n_components=d).fit_transform(X)
    elif m == "lle":
        Z = manifold.LocallyLinearEmbedding(n_neighbors=15, n_components=d, random_state=rs).fit_transform(X)
    elif m == "hessian_lle":
        Z = manifold.LocallyLinearEmbedding(n_neighbors=25, n_components=d, method="hessian",
                                            eigen_solver="dense", random_state=rs).fit_transform(X)
    elif m == "laplacian_eigenmaps":
        Z = manifold.SpectralEmbedding(d, n_neighbors=15, random_state=rs).fit_transform(X)
    elif m == "diffusion_maps":
        Z = diffusion_maps(X, d)
    elif m == "tsne":
        Z = manifold.TSNE(d, perplexity=30, init="pca", random_state=rs).fit_transform(X)
    elif m == "umap":
        import umap
        Z = umap.UMAP(n_components=d, n_neighbors=15, random_state=rs).fit_transform(X)
    elif m == "robust_pca":
        L, S = robust_pca(X, run)
        Z = decomposition.PCA(d, random_state=rs).fit_transform(L)
    else:
        raise ValueError(m)
    knn = KNeighborsClassifier(5)
    acc = cross_val_score(knn, Z, y, cv=5).mean()
    R = X @ rng.normal(size=(X.shape[1], d)) / np.sqrt(d)
    ref = cross_val_score(knn, R, y, cv=5).mean()
    return float(acc), float(ref), d


def run_mpce(rng, run):
    from itertools import product

    from numpy.polynomial import legendre
    from sklearn.decomposition import PCA

    def ishigami(t):
        return np.sin(t[:, 0]) + 7 * np.sin(t[:, 1]) ** 2 + 0.1 * t[:, 2] ** 4 * np.sin(t[:, 0])

    A = rng.normal(size=(3, 20))
    n_tr, n_te = 300, 2000
    t = rng.uniform(-np.pi, np.pi, (n_tr + n_te, 3))
    X = (t / np.pi) @ A + 0.01 * rng.normal(size=(n_tr + n_te, 20))       # 20-d inputs on a 3-d linear manifold
    yv = ishigami(t)
    pca = PCA(3).fit(X[:n_tr])
    Z = pca.transform(X)
    lo, hi = Z[:n_tr].min(0), Z[:n_tr].max(0)
    U = np.clip(2 * (Z - lo) / (hi - lo) - 1, -1, 1)
    idx = [a for a in product(range(7), repeat=3) if sum(a) <= 6]

    def basis(u):
        cols = []
        for a in idx:
            c = np.ones(len(u))
            for j, deg in enumerate(a):
                c = c * legendre.legval(u[:, j], [0] * deg + [1])
            cols.append(c)
        return np.stack(cols, 1)

    B = basis(U)
    coef, *_ = np.linalg.lstsq(B[:n_tr], yv[:n_tr], rcond=None)
    for k in range(1, 7):                                       # training curve over the degree (for the README)
        sel = [i for i, a in enumerate(idx) if sum(a) <= k]
        ck, *_ = np.linalg.lstsq(B[:n_tr][:, sel], yv[:n_tr], rcond=None)
        run.log(k, train_rel_rmse=float(np.sqrt(np.mean((B[:n_tr][:, sel] @ ck - yv[:n_tr]) ** 2)) / yv.std()))
    pred = B[n_tr:] @ coef
    rel = float(np.sqrt(np.mean((pred - yv[n_tr:]) ** 2)) / yv[n_tr:].std())
    return rel, len(idx)


# ================================================================== 4. statistical anomaly detection
def ecdf_tails(tr, x):
    """left / right tail probabilities of x under the per-feature empirical CDF of tr."""
    s = np.sort(tr, 0)
    n = len(tr)
    left = np.stack([np.searchsorted(s[:, j], x[:, j], "right") for j in range(tr.shape[1])], 1)
    right = np.stack([n - np.searchsorted(s[:, j], x[:, j], "left") for j in range(tr.shape[1])], 1)
    return (left + 1) / (n + 2), (right + 1) / (n + 2)


def run_sad(m, tr, te, rng):
    from scipy.stats import skew
    if m == "isolation_forest":
        from sklearn.ensemble import IsolationForest
        return -IsolationForest(n_estimators=200, random_state=int(rng.integers(1e9))).fit(tr).score_samples(te)
    if m == "lof":
        from sklearn.neighbors import LocalOutlierFactor
        return -LocalOutlierFactor(n_neighbors=20, novelty=True).fit(tr).score_samples(te)
    if m == "ocsvm":
        from sklearn.svm import OneClassSVM
        return -OneClassSVM(nu=0.05, gamma="scale").fit(tr).score_samples(te)
    if m == "hbos":
        sc = np.zeros(len(te))
        for j in range(tr.shape[1]):
            h, e = np.histogram(tr[:, j], 20)
            dens = (h + 1) / (h.sum() + 20) / np.maximum(np.diff(e), 1e-12)
            b = np.clip(np.searchsorted(e, te[:, j]) - 1, 0, 19)
            out = (te[:, j] < e[0]) | (te[:, j] > e[-1])
            sc += -np.log(np.where(out, 1e-12, dens[b]))
        return sc
    L, R = ecdf_tails(tr, te)
    sk = skew(tr, axis=0)
    ul, ur = -np.log(L), -np.log(R)
    us = np.where(sk < 0, ul, ur)                                    # skewness-corrected tail per dimension
    if m == "copod":                                                 # PyOD COPOD: max(skew tail, mean of both)
        return np.maximum(us, (ul + ur) / 2).sum(1)
    if m == "ecod":                                                  # PyOD ECOD: max of left, right, skew tail
        return np.maximum(np.maximum(ul, ur), us).sum(1)
    raise ValueError(m)


# ================================================================== 5. 3D change detection
def point_triangle_dist(p, a, b, c):
    """vectorised closest-point distance (Ericson, Real-Time Collision Detection 5.1.5); arrays [N, 3]."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = (ab * ap).sum(1), (ac * ap).sum(1)
    bp = p - b
    d3, d4 = (ab * bp).sum(1), (ac * bp).sum(1)
    cp = p - c
    d5, d6 = (ab * cp).sum(1), (ac * cp).sum(1)
    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4
    den = np.where(np.abs(va + vb + vc) < 1e-12, 1e-12, va + vb + vc)
    v, w = vb / den, vc / den
    q = a + ab * v[:, None] + ac * w[:, None]                        # interior
    with np.errstate(divide="ignore", invalid="ignore"):
        cases = [
            ((d1 <= 0) & (d2 <= 0), a),
            ((d3 >= 0) & (d4 <= d3), b),
            ((d6 >= 0) & (d5 <= d6), c),
            ((vc <= 0) & (d1 >= 0) & (d3 <= 0), a + ab * np.nan_to_num(d1 / (d1 - d3))[:, None]),
            ((vb <= 0) & (d2 >= 0) & (d6 <= 0), a + ac * np.nan_to_num(d2 / (d2 - d6))[:, None]),
            ((va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0),
             b + (c - b) * np.nan_to_num((d4 - d3) / ((d4 - d3) + (d5 - d6)))[:, None]),
        ]
    done = np.zeros(len(p), bool)
    for cond, val in cases:
        sel = cond & ~done
        q[sel] = val[sel]
        done |= cond
    return np.linalg.norm(p - q, axis=1)


def change_scores(m, ref, core):
    from scipy.spatial import cKDTree
    t = cKDTree(ref)
    if m == "c2c":
        return t.query(core)[0]
    if m == "octree":
        sc = np.zeros(len(core))
        for v in (0.2, 0.4, 0.8):
            occ = set(map(tuple, np.floor(ref / v).astype(np.int64)))
            k = np.floor(core / v).astype(np.int64)
            sc += np.array([tuple(r) not in occ for r in k], float)
        return sc
    if m == "c2m":
        _, nb = t.query(core, 8)
        P = ref[nb]                                                    # N 8 3
        ctr = P.mean(1, keepdims=True)
        _, _, vt = np.linalg.svd(P - ctr)
        e1, e2 = vt[:, 0], vt[:, 1]                                     # local plane axes
        rel = P - P[:, :1]
        ang = np.arctan2((rel * e2[:, None]).sum(2), (rel * e1[:, None]).sum(2))[:, 1:]
        order = np.argsort(ang, 1) + 1                                 # neighbours 1..7 around the nearest point
        best = np.full(len(core), np.inf)
        a = P[:, 0]
        for j in range(7):                                             # closed fan: 7 triangles
            b = P[np.arange(len(core)), order[:, j]]
            c = P[np.arange(len(core)), order[:, (j + 1) % 7]]
            best = np.minimum(best, point_triangle_dist(core, a, b, c))
        return best
    raise ValueError(m)


# ================================================================== main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=False, choices=list(GROUP_OF))
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--max-min", type=float, default=120)
    ap.add_argument("--n", type=int, default=3000, help="crops in the clustering / DR subset")
    ap.add_argument("--scans", type=int, default=10)
    ap.add_argument("--cores", type=int, default=15000, help="core points per scan (3D change)")
    a = ap.parse_args()
    if a.list or not a.model:
        for g, ms in GROUPS.items():
            print(g, " ".join(ms))
        return
    s = seed()
    rng = np.random.default_rng(s)
    m, g = a.model, GROUP_OF[a.model]
    run = make_run(f"uc_{g}_{m}", "UNSUP_C", STAGE[g], a.max_min)
    notes = NOTES[m]
    t0 = time.time()
    try:
        if g == "clu":
            Ftr, Fte, y = crop_feats(a.n)
            from sklearn.decomposition import PCA
            f = std_fit(Ftr)
            pca = PCA(50, random_state=0).fit(f(Ftr))
            X = pca.transform(f(Fte))
            X = X / X[:, 0].std()
            p = np.asarray(run_clustering(m, X, 36, rng, run))
            v, ch, acc = nmi(y, p), nmi_chance(y, p), cluster_acc(y, p)
            k = len(np.unique(p))
            ok = v > ch + 0.05
            notes += f"; {len(y)} crops, {k} clusters found, ACC {acc:.3f}, noise points {int((p < 0).sum())}"
            return finish(run, "pass" if ok else "fail", "NMI above random assignment + 0.05" if ok
                          else "NMI not above random assignment + 0.05", "NMI", v, ch, notes)
        if m == "m_pce":
            rel, nb = run_mpce(rng, run)
            ok = rel < 0.5
            notes += f"; {nb} basis terms, 300 train / 2000 test samples"
            return finish(run, "pass" if ok else "fail", "relative RMSE below 0.5" if ok else
                          "relative RMSE not below 0.5", "test RMSE / std(y)", rel, 1.0, notes)
        if g == "dr":
            Ftr, Fte, y = crop_feats(a.n)
            acc, ref, d = run_dr(m, Fte, y, rng, run)
            ok = acc > ref
            notes += f"; {len(y)} crops, embedding dim {d}, reference = Gaussian random projection to dim {d}"
            return finish(run, "pass" if ok else "fail", "5-NN accuracy above random projection" if ok else
                          "5-NN accuracy not above random projection", "5-NN accuracy (5-fold)", acc, ref, notes)
        if g == "sad":
            root = DS / "KITTI_tracking" / "training" / "oxts"
            wtr = oxts_windows(root, range(0, 16))
            wte = oxts_windows(root, range(16, 21))
            sd = wtr.reshape(-1, wtr.shape[2]).std(0) + 1e-6
            wte, lab, kinds = inject(wte, sd, np.random.default_rng(777))     # same faults for every model
            ftr, fte = win_stats(wtr), win_stats(wte)
            f = std_fit(ftr)
            sc = run_sad(m, f(ftr), f(fte), rng)
            v = auroc(sc, lab)
            ok = v >= 0.6
            from collections import Counter
            notes += f"; train {len(wtr)} windows (seq 0-15), test {len(wte)} (seq 16-20), {int(lab.sum())} faulty " \
                     f"{dict(Counter(kinds))}"
            return finish(run, "pass" if ok else "fail", "AUROC above 0.6" if ok else "AUROC below 0.6",
                          "window AUROC", v, 0.5, notes)
        # g3d
        scans = velodyne_scans(a.scans)
        rng_d = np.random.default_rng(777)                                       # same changes for every model
        scores, labels = [], []
        for i, (sid, pts) in enumerate(scans):
            ref, cmp_, lab = make_change_pair(pts, rng_d)
            ch = np.where(lab == 1)[0]
            un = np.where(lab == 0)[0]
            un = rng_d.choice(un, min(len(un), a.cores), replace=False)
            sel = np.concatenate([ch, un])
            sc = change_scores(m, ref, cmp_[sel]) if m != "m3c2" else m3c2_wrap(ref, cmp_, sel)
            scores.append(sc)
            labels.append(lab[sel])
            run.log(i, scan_auroc=auroc(sc, lab[sel]), scan=sid, changed=int(len(ch)))
        v = auroc(np.concatenate(scores), np.concatenate(labels))
        ok = v >= 0.6
        notes += f"; {len(scans)} scans, {int(sum(l.sum() for l in labels))} changed / " \
                 f"{int(sum(len(l) for l in labels))} evaluated points, {time.time() - t0:.0f} s"
        return finish(run, "pass" if ok else "fail", "AUROC above 0.6" if ok else "AUROC below 0.6",
                      "per-point change AUROC", v, 0.5, notes)
    except FileNotFoundError as e:
        return finish(run, "blocked", f"data: {e}", notes=notes)


def m3c2_wrap(ref, cmp_, sel):
    """M3C2 needs the whole compared cloud around each core point, not only the evaluated subset.
    Projection radius per core point = max(0.3 m, distance to the 10th reference neighbour) (LiDAR density falls
    with range); cylinder half length = max(1 m, 2 r); at least 3 points of each cloud in the cylinder."""
    from scipy.spatial import cKDTree
    core = cmp_[sel]
    t = cKDTree(ref)
    d, nb = t.query(core, 15)
    P = ref[nb]
    _, _, vt = np.linalg.svd(P - P.mean(1, keepdims=True))
    nrm = vt[:, 2]
    r = np.maximum(0.3, d[:, 9])
    h = np.maximum(1.0, 2 * r)
    tc = cKDTree(cmp_)
    br = t.query_ball_point(core, np.hypot(r, h))
    bc = tc.query_ball_point(core, np.hypot(r, h))
    out = np.empty(len(core))
    for i in range(len(core)):
        vals = []
        for cloud, ids in ((ref, br[i]), (cmp_, bc[i])):
            if len(ids) < 3:
                vals.append(None)
                continue
            q = cloud[ids] - core[i]
            along = q @ nrm[i]
            radial = np.sqrt(np.maximum((q * q).sum(1) - along ** 2, 0))
            sel_ = (radial <= r[i]) & (np.abs(along) <= h[i])
            vals.append(along[sel_].mean() if sel_.sum() >= 3 else None)
        out[i] = h[i] if vals[0] is None or vals[1] is None else abs(vals[1] - vals[0])
    return out


if __name__ == "__main__":
    main()
