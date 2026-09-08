import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.neighbors import NearestNeighbors

def compute_spread(points):
    center = points.mean(axis=0)
    return np.mean(np.linalg.norm(points - center, axis=1))

def cluster_center_radius(points, p=80):
    c = points.mean(axis=0)
    d = np.linalg.norm(points - c, axis=1)
    r = np.percentile(d, p)  # percentile radius
    return c, r

def ransac_sampling(gaussians, activation_features,
                    activation_threshold,
                    radius_init=0.5,
                    radius_expand_factor=1.2,
                    min_points=30,
                    spread_thresh=0.4, 
                    max_iter=100):
    
    """
    gs_points: [M, 3] - activation threshold 이후 필터링된 포인트
    gs_activations: [M, 1] - 해당 포인트의 activation 값
    active_indices: 원래 전체 Gaussian 중에서 activation threshold를 만족한 index (len=M)
    """

    gs_points = gaussians.get_xyz[activation_threshold].cpu().detach().numpy()  # [N', 3]
    gs_activations = activation_features[activation_threshold].cpu().detach().numpy()
    activation_threshold_index = torch.where(activation_threshold)[0]  # [N', ]

    N = gs_points.shape[0]
    assigned = np.zeros(N, dtype=bool)
    clusters = []
    new_idxes = []

    gs_activations = gs_activations.reshape(-1)

    while True:
        remaining_idx = np.where(~assigned)[0]
        if len(remaining_idx) == 0:
            break

        seed_idx = remaining_idx[np.argmax(gs_activations[remaining_idx])]
        seed_point = gs_points[seed_idx]

        radius = radius_init
        best_inliers = []

        for _ in range(max_iter):
            dists = np.linalg.norm(gs_points[remaining_idx] - seed_point, axis=1)
            inlier_mask = dists < radius
            inlier_indices = remaining_idx[inlier_mask]

            if len(inlier_indices) < min_points:
                radius *= radius_expand_factor
                continue

            # spread = compute_spread(gs_points[inlier_indices])
            # if spread > spread_thresh:
            #     radius *= radius_expand_factor
            #     continue

            best_inliers = inlier_indices
            break

        if len(best_inliers) >= min_points:
            # clusters.append(gs_points[best_inliers])
            # assigned[best_inliers] = True

            c, r = cluster_center_radius(gs_points[best_inliers], p=80)
            clusters.append({
                'indices': best_inliers,
                'centroid': c,
                'radius': r
            })

            assigned[best_inliers] = True

            # new_idx.extend(activation_threshold[best_inliers])
            # new_idxes.append(activation_threshold[best_inliers])
        else:
            assigned[seed_idx] = True
    
    print(f"[INFO] The number of initial clusters: {len(clusters)}")
    
    # DEBUG: temporal debugging
    # _clusters = [gs_points[c['indices']] for c in clusters]
    # _indexes = [activation_threshold[c['indices']] for c in clusters]

    # return _clusters, _indexes


    # # merge clusters
    # n = len(clusters)
    # adjacency = np.zeros((n, n), dtype=bool)

    # alpha = 1.0  # tuning between 0.8-1.2
    # for i in range(n):
    #     ci, ri = clusters[i]['centroid'], clusters[i]['radius']
    #     for j in range(i + 1, n):
    #         cj, rj = clusters[j]['centroid'], clusters[j]['radius']
    #         dist = np.linalg.norm(ci - cj)

    #         # consider the radius
    #         if dist < alpha * (ri + rj):  # flexible merging with radius
    #             adjacency[i, j] = True
    #             adjacency[j, i] = True
    
    # graph = csr_matrix(adjacency)
    # n_components, labels_cc = connected_components(csgraph=graph, directed=False)

    # merge clusters
    n = len(clusters)
    adjacency = np.zeros((n, n), dtype=bool)

    dist_thresh = 1.5

    # adjacency matrix 구축
    for i in range(n):
        for j in range(i + 1, n):
            ci, cj = clusters[i], clusters[j]

            # semantic matching
            # same_class = ci['label'] == cj['label']

            # spatial matching
            dist = np.linalg.norm(ci['centroid'] - cj['centroid'])

            # if same_class and dist < dist_thresh:
            if dist < dist_thresh:
                adjacency[i, j] = True
                adjacency[j, i] = True
    
    graph = csr_matrix(adjacency)
    n_components, labels_cc = connected_components(csgraph=graph, directed=False)

    merged_groups = []
    new_clusters = []
    
    # merged_idxes = []

    for k in range(n_components):
        group_cluster_ids = np.where(labels_cc == k)[0]
        
        # merged_idx = np.concatenate([clusters[i]['indices'] for i in group_cluster_ids])
        group_point_indices = np.concatenate([clusters[i]['indices'] for i in group_cluster_ids])

        # _gs_points = gs_points[merged_idx]
        _gs_points = gs_points[group_point_indices]

        merged_groups.append(group_point_indices)
        new_clusters.append(_gs_points)
        # merged_idxes.append(activation_threshold[merged_idx])
    
    print(f"[INFO] The number of merged clusters: {len(new_clusters)}")

    # return new_clusters, merged_idxes
    return new_clusters, merged_groups


# ---------- helpers ----------

def build_rotation(quaternion):
    r = quaternion[..., 0]
    x = quaternion[..., 1]
    y = quaternion[..., 2]
    z = quaternion[..., 3]

    norm = np.sqrt(r*r + x*x + y*y + z*z) + 1e-12

    r, x, y, z = r/norm, x/norm, y/norm, z/norm

    R = np.zeros((quaternion.size(0), 3, 3), device='cuda')

    R[..., 0, 0] = 1 - 2 * (y*y + z*z)
    R[..., 0, 1] = 2 * (x*y - r*z)
    R[..., 0, 2] = 2 * (x*z + r*y)
    R[..., 1, 0] = 2 * (x*y + r*z)
    R[..., 1, 1] = 1 - 2 * (x*x + z*z)
    R[..., 1, 2] = 2 * (y*z - r*x)
    R[..., 2, 0] = 2 * (x*z - r*y)
    R[..., 2, 1] = 2 * (y*z + r*x)
    R[..., 2, 2] = 1 - 2 * (x*x + y*y)
    return R


def build_rotation_np(r):
    # r: shape (N, 4), quaternion in (w, x, y, z) format
    norm = np.sqrt(r[:, 0]**2 + r[:, 1]**2 + r[:, 2]**2 + r[:, 3]**2)
    q = r / norm[:, None]

    R = np.zeros((q.shape[0], 3, 3), dtype=np.float32)

    rw = q[:, 0]
    x = q[:, 1]
    y = q[:, 2]
    z = q[:, 3]

    R[:, 0, 0] = 1 - 2 * (y * y + z * z)
    R[:, 0, 1] = 2 * (x * y - rw * z)
    R[:, 0, 2] = 2 * (x * z + rw * y)
    R[:, 1, 0] = 2 * (x * y + rw * z)
    R[:, 1, 1] = 1 - 2 * (x * x + z * z)
    R[:, 1, 2] = 2 * (y * z - rw * x)
    R[:, 2, 0] = 2 * (x * z - rw * y)
    R[:, 2, 1] = 2 * (y * z + rw * x)
    R[:, 2, 2] = 1 - 2 * (x * x + y * y)

    return R


def inv_cov_from_RS(R, s):
    """Σ = R diag(s^2) R^T  →  Σ^{-1} = R diag(1/s^2) R^T"""
    s2_inv = 1.0 / (s * s + 1e-12)
    return R @ np.diag(s2_inv) @ R.T

# def representative_inv_cov(Rs, scales, weights=None):
#     """클러스터 대표 Σ^{-1} (가중 평균 근사)"""
#     w = np.ones(len(Rs)) if weights is None else np.asarray(weights).reshape(-1)
#     w = w / (w.sum() + 1e-12)
#     invs = np.stack([inv_cov_from_RS(Rs[i], scales[i]) for i in range(len(Rs))], axis=0)
#     inv_bar = np.tensordot(w, invs, axes=(0, 0))
#     inv_bar += 1e-9 * np.eye(3)  # 수치 안정화
#     return inv_bar

def representative_inv_cov(Rs, scales, weights=None, s_min=0.01):
    """
    클러스터 대표 Σ^{-1} (가중 평균). 스케일 하한 클램프로 폭주 방지.
    Rs:(K,3,3), scales:(K,3)  ← 이미 exp된 '미터' 단위여야 함.
    """
    s = np.clip(scales, s_min, None)
    w = np.ones(len(Rs)) if weights is None else np.asarray(weights).reshape(-1)
    w = w / (w.sum() + 1e-12)
    invs = np.stack([inv_cov_from_RS(Rs[i], s[i]) for i in range(len(Rs))], axis=0)
    inv_bar = np.tensordot(w, invs, axes=(0, 0))  # (3,3)
    inv_bar += 1e-6 * np.eye(3)  # 수치 안정화 조금 키움
    return inv_bar

# def mean_knn_mahalanobis(points, Rs, scales, k=8, weights=None):
#     """
#     Mahalanobis 기준의 kNN 평균 거리.
#     points: (K,3), Rs:(K,3,3), scales:(K,3)  # s는 미터 스케일(로그면 exp 해서 넘겨)
#     """
#     K = len(points)
#     if K <= k:
#         return np.inf
#     inv_bar = representative_inv_cov(Rs, scales, weights)
#     # L^T L = inv_bar (Cholesky)
#     L = np.linalg.cholesky(inv_bar)
#     Y = (L @ points.T).T  # 화이트닝 공간
#     nbrs = NearestNeighbors(n_neighbors=k, metric='euclidean').fit(Y)
#     dists, _ = nbrs.kneighbors(Y)
#     return float(dists[:, 1:].mean())  # 자기 자신(0) 제외

def mean_knn_mahalanobis(points, Rs, scales, k=8, weights=None, s_min=0.01):
    """
    Mahalanobis kNN 평균거리와 inv_bar를 함께 반환 (정규화에 사용).
    points:(K,3), Rs:(K,3,3), scales:(K,3)
    """
    K = len(points)
    if K <= k:
        return np.inf, None
    inv_bar = representative_inv_cov(Rs, scales, weights, s_min=s_min)
    # L^T L = inv_bar
    L = np.linalg.cholesky(inv_bar)
    Y = (L @ points.T).T  # 화이트닝
    nbrs = NearestNeighbors(n_neighbors=k, metric='euclidean').fit(Y)
    dists, _ = nbrs.kneighbors(Y)
    knn_mean = float(dists[:, 1:].mean())  # 자기 자신 제외
    return knn_mean, inv_bar

def mahalanobis_r_percentile(points, inv_bar, p=80):
    """마할라노비스 반경의 p-백분위 (무차원)."""
    mu = points.mean(axis=0)
    d = points - mu
    d2 = np.einsum('bi,ij,bj->b', d, inv_bar, d)
    return float(np.sqrt(np.percentile(d2, p)))

# ---------- main ----------
def filter_clusters_by_mahalanobis_density(
    clusters,         # List[np.ndarray (Ki,3)]
    all_points,
    all_Rs,               # (N,3,3)  전체 가우시안의 회전행렬
    all_scales,           # (N,3)    전체 가우시안 스케일(미터). 로그 저장이면 np.exp 해서 넘겨!
    all_activations=None, # (N,)     선택: 대표 Σ^{-1} 가중치에 사용
    k=8,
    # knn_mean_max=0.20     # 화이트닝 공간에서의 임계 (0.1~0.3부터 튜닝)
    use_normalized_score=True,  # knn_mean / r80 로 무차원 정규화 사용(권장)
    s_min=0.01,                 # 스케일 하한(1cm)
    fixed_thr=None,             # 고정 임계값 쓰려면 지정. 없으면 분위수 사용
    quantile=70                 # 분위수 임계 (예: 상위 30% 컷)
):
    """
    반환:
      kept_clusters:  List[np.ndarray (Ki,3)]
      kept_idxes:     List[np.ndarray (Ki,)]
      scores:         List[float]   (각 클러스터의 Mahalanobis kNN 평균거리)
    """
    kept_clusters, kept_idxes, scores = [], [], []

    # for i, cluster in enumerate(clusters):
    #     # 클러스터에 해당하는 R, s, (옵션) activation 가중치 추출
        
    #     # idx = idx.detach().cpu().numpy()
        
    #     idx = cluster['indices']
    #     Rs_c = all_Rs[idx]                # (K,3,3)
    #     s_c  = all_scales[idx]            # (K,3)  *로그였다면 미리 np.exp 처리해서 넘겨주세요*
    #     w_c  = None if all_activations is None else np.asarray(all_activations[idx]).reshape(-1)

    #     pts = all_points[idx]
    #     knn_m = mean_knn_mahalanobis(pts, Rs_c, s_c, k=k, weights=w_c)
    #     scores.append(knn_m)

    #     # 듬성듬성 퍼진(=밀도 낮은) 클러스터 제거
    #     print(f"{i}th: {knn_m}")
    #     if knn_m <= knn_mean_max:
    #         kept_clusters.append(cluster)
    #         kept_idxes.append(idx)

    # return kept_clusters, kept_idxes, scores



    raw_scores = []
    norm_scores = []

    for i, cluster in enumerate(clusters):
        idx = cluster['indices']               # 로컬 인덱스
        pts = all_points[idx]                  # (Ki,3)
        Rs_c = all_Rs[idx]                     # (Ki,3,3)
        s_c  = all_scales[idx]                 # (Ki,3)
        w_c  = None if all_activations is None else np.asarray(all_activations[idx]).reshape(-1)

        knn_m, inv_bar = mean_knn_mahalanobis(pts, Rs_c, s_c, k=k, weights=w_c, s_min=s_min)
        raw_scores.append(knn_m)

        if use_normalized_score and (inv_bar is not None) and np.isfinite(knn_m):
            r80 = mahalanobis_r_percentile(pts, inv_bar, p=80)
            score = knn_m / (r80 + 1e-9)   # 무차원 점수
            norm_scores.append(score)
        else:
            score = knn_m

        scores.append(score)
        # debug
        # print(f"{i}th score: {score:.4f} (raw {knn_m:.4f})")

    # 임계 결정
    if fixed_thr is None:
        base = np.array(norm_scores if use_normalized_score else raw_scores, dtype=float)
        # 유효값만
        base = base[np.isfinite(base)]
        thr = np.percentile(base, quantile) if base.size > 0 else np.inf
    else:
        thr = float(fixed_thr)

    # 통과/제거
    _idx = 0
    for cluster, sc in zip(clusters, scores):
        # print(f"{_idx}th: {sc}")
        _idx += 1
        if np.isfinite(sc) and sc <= thr:
            kept_clusters.append(cluster)
            kept_idxes.append(cluster['indices'])

    return kept_clusters


def ransac_volume_sampling(gs_points, gs_activations,
                    gs_scale,
                    gs_rotation,
                    activation_threshold,
                    radius_init=0.5,
                    radius_expand_factor=1.2,
                    min_points=30,
                    spread_thresh=0.4,
                    max_iter=100):
    
    """
    gs_points: [M, 3] - activation threshold 이후 필터링된 포인트
    gs_activations: [M, 1] - 해당 포인트의 activation 값
    active_indices: 원래 전체 Gaussian 중에서 activation threshold를 만족한 index (len=M)
    """
    N = gs_points.shape[0]
    assigned = np.zeros(N, dtype=bool)
    clusters = []
    new_idx = []  # 최종 선택된 포인트의 원래 index 저장
    new_idxes = []

    gs_activations = gs_activations.reshape(-1)

    while True:
        remaining_idx = np.where(~assigned)[0]
        if len(remaining_idx) == 0:
            break

        seed_idx = remaining_idx[np.argmax(gs_activations[remaining_idx])]
        seed_point = gs_points[seed_idx]

        radius = radius_init
        best_inliers = []

        for _ in range(max_iter):
            dists = np.linalg.norm(gs_points[remaining_idx] - seed_point, axis=1)
            inlier_mask = dists < radius
            inlier_indices = remaining_idx[inlier_mask]

            if len(inlier_indices) < min_points:
                radius *= radius_expand_factor
                continue

            # spread = compute_spread(gs_points[inlier_indices])
            # if spread > spread_thresh:
            #     radius *= radius_expand_factor
            #     continue

            best_inliers = inlier_indices
            break

        if len(best_inliers) >= min_points:
            # clusters.append(gs_points[best_inliers])
            # assigned[best_inliers] = True

            c, r = cluster_center_radius(gs_points[best_inliers], p=80)
            clusters.append({
                'indices': best_inliers,
                'centroid': c,
                'radius': r
            })

            assigned[best_inliers] = True

            # new_idx.extend(activation_threshold[best_inliers])
            # new_idxes.append(best_inliers)
        else:
            assigned[seed_idx] = True
    
    print(f"[INFO] The number of initial clusters: {len(clusters)}")

    kept_clusters = filter_clusters_by_mahalanobis_density(
        clusters,
        gs_points,
        build_rotation_np(gs_rotation),
        gs_scale,
        gs_activations,
        k=8,
        # knn_mean_max=0.20
        use_normalized_score=True,         # 권장
        s_min=0.01,                        # 1cm
        fixed_thr=None,                    # 자동 분위수 컷
        quantile=70
    )

    # merge clusters
    clusters = kept_clusters

    n = len(clusters)
    adjacency = np.zeros((n, n), dtype=bool)

    alpha = 0.8  # tuning between 0.8-1.2
    for i in range(n):
        ci, ri = clusters[i]['centroid'], clusters[i]['radius']
        for j in range(i + 1, n):
            cj, rj = clusters[j]['centroid'], clusters[j]['radius']
            dist = np.linalg.norm(ci - cj)

            # consider the radius
            if dist < alpha * (ri + rj):  # flexible merging with radius
                adjacency[i, j] = True
                adjacency[j, i] = True
    
    graph = csr_matrix(adjacency)
    n_components, labels_cc = connected_components(csgraph=graph, directed=False)

    merged_groups = []
    new_clusters = []
    merged_idxes = []

    for k in range(n_components):
        group_cluster_ids = np.where(labels_cc == k)[0]
        merged_idx = np.concatenate([clusters[i]['indices'] for i in group_cluster_ids])

        _gs_points = gs_points[merged_idx]

        merged_groups.append(group_cluster_ids)
        new_clusters.append(_gs_points)
        merged_idxes.append(activation_threshold[merged_idx])
    
    print(f"[INFO] The number of merged clusters: {len(new_clusters)}")

    return new_clusters, merged_idxes