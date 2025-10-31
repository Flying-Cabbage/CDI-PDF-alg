import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics.pairwise import cosine_similarity
from scipy.linalg import expm
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.datasets import load_iris
import time


def cohen_kappa(y1, y2):
    """
    计算Cohen's kappa系数
    """
    n = len(y1)
    p_o = np.sum(y1 == y2) / n
    p_e = 0
    for label in set(y1):
        p_e += (np.sum(y1 == label) / n) * (np.sum(y2 == label) / n)
    kappa = (p_o - p_e) / (1 - p_e)
    return kappa

def prediction_diversity(predictions):
    """
    计算预测结果多样性（PD）
    """
    M = len(predictions)  # 模型数量
    N = len(predictions[0])  # 样本数量
    kappa_sum = 0
    for j in range(M):
        for k in range(j + 1, M):
            kappa_sum += cohen_kappa(predictions[j], predictions[k])
    avg_kappa = kappa_sum / (M * (M - 1) / 2)
    PD = 1 - avg_kappa
    return PD

def confidence_diversity(confidences):
    """
    计算置信度多样性（CD）
    """
    M = len(confidences)  # 模型数量
    N = len(confidences[0])  # 样本数量
    sigma_c = np.zeros(N)
    for i in range(N):
        sigma_c[i] = np.std([confidences[j][i] for j in range(M)])
    CD = np.mean(sigma_c)
    return CD

def composite_diversity_index(predictions, confidences, alpha=0.5):
    """
    计算综合多样性指数（CDI）
    """
    PD = prediction_diversity(predictions)
    CD = confidence_diversity(confidences)
    CDI = alpha * PD + (1 - alpha) * CD
    return CDI



# 特征向量化函数
def compute_feature_vectors(rf, X, y, balance_factor=0.5):
    predictions = [tree.predict(X) for tree in rf.estimators_]
    probabilities = rf.predict_proba(X)
    feature_vectors = []
    for i, tree in enumerate(rf.estimators_):
        preds = tree.predict(X)
        margin_score = np.mean(preds == y)

        n_nodes = tree.tree_.node_count
        max_depth = tree.tree_.max_depth

        diversity = composite_diversity_index(predictions, probabilities,balance_factor)
        
        feature_vectors.append([margin_score, diversity, n_nodes, max_depth])
    return np.array(feature_vectors)

# 计算相似性矩阵
def compute_similarity_matrix(feature_vectors):
    return cosine_similarity(feature_vectors)

# 量子行走排序
def quantum_walk_sort(similarity_matrix, time=1.0):
    degree_matrix = np.diag(similarity_matrix.sum(axis=1))
    laplacian_matrix = degree_matrix - similarity_matrix
    evolution_matrix = expm(-1j * laplacian_matrix * time)
    quantum_scores = np.abs(evolution_matrix).sum(axis=1)
    sorted_indices = np.argsort(quantum_scores)
    return sorted_indices

# 剪枝逻辑
def prune_forest(rf, X, y, retain_ratio, balance_factor=0.5):
    feature_vectors = compute_feature_vectors(rf, X, y, balance_factor)
    similarity_matrix = compute_similarity_matrix(feature_vectors)
    sorted_indices = quantum_walk_sort(similarity_matrix)
    n_keep = int(len(sorted_indices) * retain_ratio)
    pruned_trees = [rf.estimators_[i] for i in sorted_indices[:n_keep]]
    pruned_rf = RandomForestClassifier(n_estimators=n_keep)
    pruned_rf.estimators_ = pruned_trees
    pruned_rf.classes_ = rf.classes_
    pruned_rf.n_classes_ = rf.n_classes_
    pruned_rf.n_features_in_ = rf.n_features_in_
    pruned_rf.n_outputs_ = rf.n_outputs_
    return pruned_rf

# 测试不同剪枝比例
def test_pruning_ratios(X_train, y_train, X_test, y_test, pruning_ratios, balance_factor=0.5, n_layers=4, n_forests=3, n_trees=50):
    best_acc = 0
    best_ratio = 0
    best_total_time = 0
    best_pruning_time = 0
    best_model = None  # 添加变量来保存最佳模型
    results = []
    for retain_ratio in pruning_ratios:
        print(f"Testing pruning ratio: {retain_ratio * 100:.0f}%...")
        total_start_time = time.time()
        total_pruning_time = 0
        layer_output_train = X_train
        layer_output_test = X_test
        for layer in range(n_layers):
            forests = []
            new_layer_output_train = []
            new_layer_output_test = []
            for _ in range(n_forests):
                rf = RandomForestClassifier(n_estimators=n_trees, )
                rf.fit(layer_output_train, y_train)
                pruning_start_time = time.time()
                pruned_rf = prune_forest(rf, layer_output_train, y_train, retain_ratio, balance_factor)
                total_pruning_time += time.time() - pruning_start_time
                forests.append(pruned_rf)
                new_layer_output_train.append(pruned_rf.predict_proba(layer_output_train))
                new_layer_output_test.append(pruned_rf.predict_proba(layer_output_test))
            layer_output_train = np.hstack(new_layer_output_train)
            layer_output_test = np.hstack(new_layer_output_test)
        final_rf = RandomForestClassifier(n_estimators=n_trees, )
        final_rf.fit(layer_output_train, y_train)
        predictions = [tree.predict(layer_output_test) for tree in final_rf.estimators_]
        probabilities= [tree.predict_proba(layer_output_test) for tree in final_rf.estimators_]
        diversity=0
        for i, tree in enumerate(final_rf.estimators_):
            diversity+= composite_diversity_index(predictions, probabilities,balance_factor)
        final_rf.diversity = diversity/len(final_rf.estimators_)
        # 使用交叉验证评估模型
        scores = cross_val_score(final_rf, X_test, y_test, cv=5, scoring='accuracy')
        mean_acc = scores.mean()
        std_acc = scores.std()

        total_time = time.time() - total_start_time
        results.append((retain_ratio, mean_acc, std_acc, total_time, total_pruning_time))

        # 记录最佳结果
        if mean_acc > best_acc:
            best_acc = mean_acc
            best_ratio = retain_ratio
            best_total_time = total_time
            best_pruning_time = total_pruning_time
            best_model = final_rf  # 更新最佳模型

        print(f"Pruning ratio {retain_ratio * 100:.0f}% => Mean Accuracy: {mean_acc:.4f}, Std: {std_acc:.4f}, Total time: {total_time:.2f}s, Pruning time: {total_pruning_time:.2f}s")
    return best_acc, best_ratio, best_total_time, best_pruning_time, results,best_model

# 网格搜索平衡因子 p
def grid_search_balance_factor_with_pruning_ratios(X_train, y_train, X_test, y_test, p_values, pruning_ratios):
    best_overall_acc = 0
    best_overall_p = 0
    best_overall_ratio = 0
    best_overall_total_time = 0
    best_overall_pruning_time = 0
    best_overall_model = None  # 添加变量来保存最佳模型

    for p in p_values:
        print(f"\nEvaluating balance factor p={p:.2f}...")
        best_acc, best_ratio, best_total_time, best_pruning_time, results,best_model = test_pruning_ratios(
            X_train, y_train, X_test, y_test, pruning_ratios, balance_factor=p
        )
        print(f"\nResults for p={p:.2f}:")
        for ratio, mean_acc, std_acc, total_time, pruning_time in results:
            print(f"Pruning ratio {ratio * 100:.0f}%: Mean Accuracy={mean_acc:.4f}, Std={std_acc:.4f}, Total time={total_time:.2f}s, Pruning time={pruning_time:.2f}s")
        
        # 记录全局最佳结果
        if best_acc > best_overall_acc:
            best_overall_acc = best_acc
            best_overall_p = p
            best_overall_ratio = best_ratio
            best_overall_total_time = best_total_time
            best_overall_pruning_time = best_pruning_time
            best_overall_model = best_model  # 更新最佳模型
       
    # 返回最佳的结果和详细信息
    return best_overall_acc, best_overall_p, best_overall_ratio, best_overall_total_time, best_overall_pruning_time,best_overall_model



# 主函数
if __name__ == "__main__":
    iris = load_iris()
    X = iris.data
    y = iris.target
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
    pruning_ratios = [0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5]
    p_values = np.arange(0, 1.05, 0.05)
    
    
    # 执行网格搜索寻找最佳的剪枝比例和平衡因子
    best_overall_acc, best_overall_p, best_overall_ratio, best_overall_total_time, best_overall_pruning_time,best_model = grid_search_balance_factor_with_pruning_ratios(X_train, y_train, X_test, y_test, p_values, pruning_ratios)
    print("\n=== Best Overall Results ===")
    print(f"Best Accuracy: {best_overall_acc:.4f}")
    print(f"Best Balance Factor: {best_overall_p:.2f}")
    print(f"Best Pruning Ratio: {best_overall_ratio:.2f}")
    print(f"Total Time for Best Result: {best_overall_total_time:.2f}s")
    print(f"Pruning Time for Best Result: {best_overall_pruning_time:.2f}s")
    print(f"Best Model Diversity: {best_model.diversity:.4f}")
   
    
        
