import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import sys
import pandas as pd
from PIL import Image
from pipeline import HorseEmbeddingPipeline


def main():
    if len(sys.argv) >= 2:
        img_path = sys.argv[1]
        true_name = "не указана"
    else:
        csv_path = "dataset_v2.csv" if os.path.exists("dataset_v2.csv") else "dataset_indexed.csv"
        val_row = pd.read_csv(csv_path).query("split == 'val'").iloc[0]
        img_path = val_row["image_path"]
        true_name = val_row["horse_name"]

    print(f"Файл: {img_path} | Истинная особь: {true_name}")
    pipe = HorseEmbeddingPipeline(weights_dir="weights", db_path="horses.db")
    query = pipe.extract_query(Image.open(img_path))
    res = pipe.search_and_rerank(query, top_k=3)

    print("Режим:", query["mode_label"])
    print("Сезон:", query["season_label"])
    print("Возможно новая особь:", res["is_possibly_new"])
    for i, c in enumerate(res["candidates"], 1):
        print(
            f"  {i}. {c['name']} — {c['confidence']}% "
            f"(top3={c['top3_sim']:.3f}, proto={c['proto_sim']:.3f})"
        )


if __name__ == "__main__":
    main()