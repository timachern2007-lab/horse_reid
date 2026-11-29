import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import hashlib
import streamlit as st
from PIL import Image
from pipeline import HorseEmbeddingPipeline
from preprocess import draw_numbered_boxes

st.set_page_config(page_title="Лошади Пржевальского — Re-ID", layout="wide")
st.title("Идентификация лошадей Пржевальского")
st.caption("Оренбургский заповедник • DINOv2-Large Open-Set Re-ID + Племенная книга 2026")


@st.cache_resource
def load_pipeline():
    return HorseEmbeddingPipeline(weights_dir="weights", db_path="horses.db")


pipe = load_pipeline()

with st.sidebar:
    st.header("Фильтры Племенной книги")
    season_override = st.selectbox("Сезон съёмки", ["Авто", "Весна", "Лето", "Осень", "Зима"])
    location_filter = st.selectbox("Участок содержания", ["Оренбург", "Абакан", "Любая"])
    gender_filter = st.selectbox("Пол", ["Любой", "М", "Ж"])
    age_filter = st.selectbox("Возраст на дату фото", ["Любой", "Жеребёнок (<2)", "Молодая (2–4)", "Взрослая (4+)"])
    brand_filter = st.selectbox("Наличие тавро", ["Неизвестно", "Есть тавро (Венгрия)", "Точно нет тавро"])
    import_group_filter = st.selectbox("Группа завоза / год", ["Любая"] + pipe.get_import_groups())
    unknown_threshold = st.slider(
        "Порог новой особи (Open-Set)", min_value=0.15, max_value=0.75, value=0.38, step=0.02
    )
    st.divider()
    st.metric("Эталонов в галерее", len(pipe.records))
    st.metric("Уникальных особей в галерее", len(pipe.horse_names))

uploaded = st.file_uploader("Загрузите фотографию лошади (одиночную или табунную)", type=["jpg", "jpeg", "png", "webp"])

if uploaded is not None:
    file_hash = hashlib.md5(uploaded.getvalue()).hexdigest()
    raw_img = Image.open(uploaded)

    # 1. Детекция всех лошадей на фото (кэшируем по файлу)
    if st.session_state.get("det_hash") != file_hash:
        with st.spinner("Ищем лошадей на фотографии..."):
            rgb_pil, boxes = pipe.detect_horses(raw_img)
            st.session_state["det_hash"] = file_hash
            st.session_state["rgb_pil"] = rgb_pil
            st.session_state["boxes"] = boxes
            st.session_state["query_cache"] = {}

    rgb_pil = st.session_state["rgb_pil"]
    boxes = st.session_state["boxes"]

    selected_idx = 0
    if len(boxes) >= 2:
        st.info(f"На фото обнаружено лошадей: **{len(boxes)}**. Выберите номер особи для идентификации:")
        selected_idx = st.radio(
            "Целевая лошадь в кадре",
            options=list(range(len(boxes))),
            format_func=lambda i: f"Лошадь #{i + 1}",
            horizontal=True,
        )

    # 2. Извлечение эмбеддинга для выбранной лошади (кэшируем по индексу бокса)
    if selected_idx not in st.session_state["query_cache"]:
        with st.spinner("Извлекаем эмбеддинги DINOv2-Large..."):
            st.session_state["query_cache"][selected_idx] = pipe.extract_query(
                raw_img, box_idx=selected_idx, precomputed=(rgb_pil, boxes)
            )

    query = st.session_state["query_cache"][selected_idx]

    # 3. Поиск и фильтрация по Племенной книге
    res = pipe.search_and_rerank(
        query=query,
        top_k=3,
        unknown_threshold=unknown_threshold,
        season_override=season_override,
        location_filter=location_filter,
        gender_filter=gender_filter,
        brand_filter=brand_filter,
        age_filter=age_filter,
        import_group_filter=import_group_filter,
    )

    col_orig, col_crop = st.columns(2)
    with col_orig:
        preview = draw_numbered_boxes(rgb_pil, boxes, selected_idx=selected_idx) if boxes else rgb_pil
        st.image(preview, caption="Исходное фото и найденные особи", use_container_width=True)
    with col_crop:
        shown_season = season_override if season_override != "Авто" else query["season_label"]
        st.image(
            query["crop"],
            caption=f"{query['mode_label']} • Сезон: {shown_season}",
            use_container_width=True,
        )

    if res["is_possibly_new"]:
        st.warning(
            "Сходство ниже порога Open-Set (или кандидаты отсечены фильтрами) — "
            "возможно, это новая особь, которой ещё нет в фотобанке."
        )

    st.subheader(f"Топ-3 кандидата (после фильтров осталось особей: {res['total_after_filters']})")
    if not res["candidates"]:
        st.info("По заданным фильтрам в галерее нет подходящих особей. Ослабьте фильтры слева или добавьте особь ниже.")
    else:
        c_cols = st.columns(len(res["candidates"]))
        for i, cand in enumerate(res["candidates"]):
            with c_cols[i]:
                st.markdown(f"### {i + 1}. {cand['name']} — {cand['confidence']}%")
                st.progress(min(int(cand["confidence"]), 100))
                st.caption(f"Сходство Top-3: {cand['top3_sim']:.2f} • Прототип особи: {cand['proto_sim']:.2f}")

                p = cand["passport"]
                if p:
                    st.write(f"**Группа / год:** {p.get('import_group') or '—'}")
                    st.write(f"**Племенной №:** {p.get('studbook_no') or '—'} | **Пол:** {p.get('gender') or '—'}")
                    st.write(f"**Дата рождения:** {p.get('birth_date') or '—'}")
                    st.write(f"**Родители:** {p.get('father') or '—'} / {p.get('mother') or '—'}")
                    if p.get("brand"):
                        st.write(f"**Тавро:** `{p['brand']}`")

                if st.button(f"Подтвердить: {cand['name']}", key=f"conf_{i}", use_container_width=True):
                    pipe.add_to_gallery(query, cand["name"], season_override=season_override)
                    st.success(f"Подтверждено: «{cand['name']}». Эталон добавлен в gallery_v2.pt!")
                    st.rerun()

    st.divider()
    st.subheader("Исправить вручную или добавить новую особь (Open-Set)")
    all_horses = pipe.get_all_known_horses()
    c1, c2 = st.columns([3, 1])
    with c1:
        choice = st.selectbox("Выберите особь из Племенной книги", ["+ Ввести новую кличку"] + all_horses)
        final_name = st.text_input("Кличка новой особи") if choice == "+ Ввести новую кличку" else choice
    with c2:
        st.write("")
        st.write("")
        if st.button("Сохранить в базу", use_container_width=True) and final_name and final_name.strip():
            pipe.add_to_gallery(query, final_name.strip(), season_override=season_override)
            st.success(f"Особь «{final_name.strip()}» добавлена в галерею без переобучения!")
            st.rerun()