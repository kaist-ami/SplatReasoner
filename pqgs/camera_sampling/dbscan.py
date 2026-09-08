import numpy as np
import torch

from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors

import hdbscan

from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


def dbscan_clustering(gaussians, activation_threshold, dist_thresh=1.5):
    # gaussians: [N, 3] -> 전체 3DGS
    # activation_threshold: [N, ] -> bool tensor, 전체 3DGS 중 label에 해당되는 index 표시되어 있음

    gs_points = gaussians.get_xyz[activation_threshold].cpu().detach().numpy()  # [N', 3]
    activation_threshold_index = torch.where(activation_threshold)[0]  # [N', ]
    
    print(f"[INFO] The number of activations: {gs_points.shape}")
    if gs_points.shape[0] == 0:
        print("[INFO] No activations to cluster")
        return [], []
    if gs_points.shape[0] == 1:
        print("[INFO] A single activation forms one cluster")
        return [gs_points], [activation_threshold_index]

    # initial value
    # min_cluster_size = 50
    # min_samples = 10

    min_cluster_size = min(gs_points.shape[0], 50)  # 전체 몇개

    if min_cluster_size < 50:
        min_samples = 1  # 주변에 몇개
    else:
        min_samples = 10
    
    # min_cluster_size = 500
    # min_samples = 10

    # FIXME: hard coding for debugging
    # min_cluster_size = 2000; min_samples = 500

    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        metric='euclidean'
    )
    labels = clusterer.fit_predict(gs_points)

    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    print(f"[INFO] The number of initial clusters: {n_clusters}")

    if n_clusters == 0:
        min_cluster_size = 10
        min_samples = 1
        
        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=min_cluster_size,
            min_samples=min_samples,
            metric='euclidean'
        )
        labels = clusterer.fit_predict(gs_points)

        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        print(f"[INFO] The number of refined initial clusters: {n_clusters}")

    unique_labels = np.unique(labels)
    # print("[INFO] ID of clusters:", unique_labels)
    
    clusters_pts = []
    clusters = []
    
    new_idxes = [] # for visualize clusters

    for label_id in unique_labels:
        if label_id == -1:  # skip noise
            continue
        mask = (labels == label_id)
        cluster_pts = gs_points[mask]
        cluster_indices = np.where(mask)[0]

        centroid = cluster_pts.mean(axis=0)

        clusters.append({
            "label": label_id,
            "pts": cluster_pts,
            # "centroid": centroid,
            'indices': cluster_indices, # gs_points 안에서의 index로, 전체 3dgs에서의 index가 아님
            'indices_full_scene': activation_threshold_index[mask]
        })

        new_idxes.append(activation_threshold_index[mask])  # for visualize clusters
        clusters_pts.append(cluster_pts)

    
    # merge clusters
    n = len(clusters)

    # DEBUG: for debugging
    # return clusters_pts, new_idxes

    adjacency = np.zeros((n, n), dtype=bool)

    
    # dist_thresh = 1.5
    # dist_thresh = 2.5

    # adjacency matrix 구축
    for i in range(n):
        for j in range(i + 1, n):
            ci, cj = clusters[i], clusters[j]

            # semantic matching
            # same_class = ci['label'] == cj['label']

            # spatial matching
            dist = np.linalg.norm(ci['pts'].mean(axis=0) - cj['pts'].mean(axis=0))  # cluster center disntace

            # if same_class and dist < dist_thresh:
            if dist < dist_thresh:
                adjacency[i, j] = True
                adjacency[j, i] = True
    
    graph = csr_matrix(adjacency)
    n_components, labels_cc = connected_components(csgraph=graph, directed=False)

    new_idxes = []
    new_clusters = []

    # merged_idxes = []

    for nth in range(n_components):
        group_cluster_ids = np.where(labels_cc == nth)[0]  # 전체 cluster 개수 C 에서, 각 C cluster가 어느 그룹에 속하는지 알려줌, len(labels_cc) == C
        # merged_idx = np.concatenate([clusters[i]['indices'] for i in group_cluster_ids])
        group_point_ids = np.concatenate([clusters[i]['indices'] for i in group_cluster_ids])  # 현재 gs_points 안에서의 indexing 가능, 전체 3dgs scene에서의 indexing 불가능
        group_full_scene_point_ids = torch.concatenate([clusters[i]['indices_full_scene'] for i in group_cluster_ids])  # 전체 3dgs scene에서의 indexing

        # _gs_points = gs_points[merged_idx]
        # _gs_points: 전체 3DGS에서 현재 label에 해당하는 것만 추출
        # group_point_indices: max(group_point_indices)가 (_gs_points.shape[0] - 1)이고, group_point_indices.shape[0] <= _gs_points.shape[0]

        # spread = compute_spatial_spread(_gs_points)
        # # if len(_gs_points) < 100 and spread > 0.4:
        # if len(_gs_points) < 150:
        #     continue
        
        # merged_groups.append(group_cluster_ids)
        new_clusters.append(gs_points[group_point_ids])
        new_idxes.append(group_full_scene_point_ids)
        # merged_idxes.append(activation_threshold[merged_idx])
    
    print(f"[INFO] The number of merged clusters: {len(new_clusters)}")

    # return new_clusters, merged_idxes
    return new_clusters, new_idxes


def map_classes_to_ids(class_list):
    class_to_id = {}
    mapped = []
    current_id = 0

    for cls in class_list:
        if cls not in class_to_id:
            class_to_id[cls] = current_id
            current_id += 1
        mapped.append(class_to_id[cls])
    return mapped, class_to_id


def dbscan_merge(clusters, idxes, labels, num_gaussians, dist_thresh=1):
    # merge clusters
    n = len(clusters)
    print(f"[INFO] The number of after merged clusters: {n}")

    # DEBUG: for debugging
    # return clusters_pts, new_idxes

    adjacency = np.zeros((n, n), dtype=bool)

    # adjacency matrix 구축
    for i in range(n):
        for j in range(i + 1, n):
            ci, cj = clusters[i], clusters[j]

            # semantic matching
            # same_class = ci['label'] == cj['label']

            # spatial matching
            dist = np.linalg.norm(ci.mean(axis=0) - cj.mean(axis=0))  # cluster center disntace

            # if same_class and dist < dist_thresh:
            if dist < dist_thresh:
                adjacency[i, j] = True
                adjacency[j, i] = True
    
    graph = csr_matrix(adjacency)
    n_components, labels_cc = connected_components(csgraph=graph, directed=False)

    new_clusters = []
    new_idxes = []

    gaussian_labels = np.full((num_gaussians, ), -1)
    label_idxes, _ = map_classes_to_ids(labels)

    for i in range(len(idxes)):
        idx = idxes[i].clone().detach().cpu().numpy()
        label_idx = label_idxes[i]
        gaussian_labels[idx] = label_idx

    # merged_idxes = []

    for nth in range(n_components):
        group_cluster_ids = np.where(labels_cc == nth)[0]  # 전체 cluster 개수 C 에서, 각 C cluster가 어느 그룹에 속하는지 알려줌, len(labels_cc) == C
        # merged_idx = np.concatenate([clusters[i]['indices'] for i in group_cluster_ids])
        _new_clusters = np.concatenate([clusters[i] for i in group_cluster_ids])  # 현재 gs_points 안에서의 indexing 가능, 전체 3dgs scene에서의 indexing 불가능
        _new_idxes = torch.concatenate([idxes[i] for i in group_cluster_ids])  # 전체 3dgs scene에서의 indexing

        # _gs_points = gs_points[merged_idx]
        # _gs_points: 전체 3DGS에서 현재 label에 해당하는 것만 추출
        # group_point_indices: max(group_point_indices)가 (_gs_points.shape[0] - 1)이고, group_point_indices.shape[0] <= _gs_points.shape[0]

        # spread = compute_spatial_spread(_gs_points)
        # # if len(_gs_points) < 100 and spread > 0.4:
        # if len(_gs_points) < 150:
        #     continue
        
        # merged_groups.append(group_cluster_ids)
        new_clusters.append(_new_clusters)
        new_idxes.append(_new_idxes)
        # merged_idxes.append(activation_threshold[merged_idx])
    
    print(f"[INFO] The number of after really merged clusters: {len(new_clusters)}")

    # return new_clusters, merged_idxes
    return new_clusters, new_idxes, gaussian_labels