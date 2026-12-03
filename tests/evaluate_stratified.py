import os
import numpy as np
import pandas as pd

from evaluate_benchmark import (
    BENCHMARK_QUERIES,
    TOP_K,
    TfidfBaselineSearch,
    average_precision,
    judge_relevance,
    load_system,
    ndcg_at_k,
    precision_at_k,
)


def run_stratified_benchmark():
    indexer, bm25f_engine = load_system()
    print("Fitting TF-IDF Cosine Similarity baseline...")
    tfidf_engine = TfidfBaselineSearch(indexer)

    id_to_row = indexer.df.set_index("id").to_dict(orient="index")

    groups = {
        "Unfiltered Queries (N=6)": {
            "tfidf": {"P@10": [], "MAP": [], "NDCG@10": []},
            "bm25f": {"P@10": [], "MAP": [], "NDCG@10": []},
        },
        "Filtered Queries (N=14)": {
            "tfidf": {"P@10": [], "MAP": [], "NDCG@10": []},
            "bm25f": {"P@10": [], "MAP": [], "NDCG@10": []},
        },
        "Overall Benchmark (N=20)": {
            "tfidf": {"P@10": [], "MAP": [], "NDCG@10": []},
            "bm25f": {"P@10": [], "MAP": [], "NDCG@10": []},
        },
    }

    per_query_rows = []

    for item in BENCHMARK_QUERIES:
        q = item["query"]
        is_filtered = (item["max_mins"] is not None) or (item["diet"] is not None)
        group_key = (
            "Filtered Queries (N=14)" if is_filtered else "Unfiltered Queries (N=6)"
        )

        tfidf_res = tfidf_engine.search(q, top_k=TOP_K)
        bm25f_res = bm25f_engine.search(
            query=q,
            top_k=TOP_K,
            max_minutes=item["max_mins"],
            diet=item["diet"],
        )

        def enrich(res_list):
            return [{**id_to_row.get(r["id"], {}), **r} for r in res_list]

        tfidf_enriched = enrich(tfidf_res)
        bm25f_enriched = enrich(bm25f_res)

        tfidf_rels = [judge_relevance(r, item) for r in tfidf_enriched]
        bm25f_rels = [judge_relevance(r, item) for r in bm25f_enriched]
        pooled_rels = tfidf_rels + bm25f_rels

        t_p10 = precision_at_k(tfidf_rels, TOP_K)
        t_map = average_precision(tfidf_rels, TOP_K)
        t_ndcg = ndcg_at_k(tfidf_rels, pooled_rels, TOP_K)

        b_p10 = precision_at_k(bm25f_rels, TOP_K)
        b_map = average_precision(bm25f_rels, TOP_K)
        b_ndcg = ndcg_at_k(bm25f_rels, pooled_rels, TOP_K)

        for bucket in [group_key, "Overall Benchmark (N=20)"]:
            groups[bucket]["tfidf"]["P@10"].append(t_p10)
            groups[bucket]["tfidf"]["MAP"].append(t_map)
            groups[bucket]["tfidf"]["NDCG@10"].append(t_ndcg)

            groups[bucket]["bm25f"]["P@10"].append(b_p10)
            groups[bucket]["bm25f"]["MAP"].append(b_map)
            groups[bucket]["bm25f"]["NDCG@10"].append(b_ndcg)

        per_query_rows.append({
            "Query": q,
            "Subset": "Filtered" if is_filtered else "Unfiltered",
            "TFIDF_P@10": round(t_p10, 4),
            "BM25F_P@10": round(b_p10, 4),
            "TFIDF_MAP": round(t_map, 4),
            "BM25F_MAP": round(b_map, 4),
            "TFIDF_NDCG@10": round(t_ndcg, 4),
            "BM25F_NDCG@10": round(b_ndcg, 4),
            "TFIDF_Labels": str(tfidf_rels),
            "BM25F_Labels": str(bm25f_rels),
        })

    summary_rows = []
    for label, data in groups.items():
        summary_rows.append({
            "Query Subset": label,
            "Model": "TF-IDF Baseline",
            "Precision@10": round(np.mean(data["tfidf"]["P@10"]), 4),
            "MAP": round(np.mean(data["tfidf"]["MAP"]), 4),
            "NDCG@10": round(np.mean(data["tfidf"]["NDCG@10"]), 4),
        })
        summary_rows.append({
            "Query Subset": label,
            "Model": "Field-Weighted BM25F",
            "Precision@10": round(np.mean(data["bm25f"]["P@10"]), 4),
            "MAP": round(np.mean(data["bm25f"]["MAP"]), 4),
            "NDCG@10": round(np.mean(data["bm25f"]["NDCG@10"]), 4),
        })

    summary_df = pd.DataFrame(summary_rows)
    per_query_df = pd.DataFrame(per_query_rows)

    print("\n" + "=" * 80)
    print("STRATIFIED BENCHMARK SUMMARY (UNFILTERED VS. FILTERED)")
    print("=" * 80)
    print(summary_df.to_string(index=False))
    print("=" * 80)

    os.makedirs("results", exist_ok=True)
    summary_df.to_csv("results/benchmark_summary_stratified.csv", index=False)
    per_query_df.to_csv("results/benchmark_per_query_labels.csv", index=False)
    print("\nSaved summary to 'results/benchmark_summary_stratified.csv'")
    print("Saved per-query metrics & relevance label arrays to 'results/benchmark_per_query_labels.csv'")


if __name__ == "__main__":
    run_stratified_benchmark()