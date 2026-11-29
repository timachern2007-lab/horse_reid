import os
import re
import sqlite3
from docx import Document

DB_PATH = "horses.db"


def find_path(root_dir: str, target_name: str, is_dir: bool = False):
    if not os.path.exists(root_dir):
        return None
    for root, dirs, files in os.walk(root_dir):
        if "__MACOSX" in root:
            continue
        if target_name in (dirs if is_dir else files):
            return os.path.join(root, target_name)
    return None

def find_photobank(root_dir: str = "data"):
    if not os.path.exists(root_dir):
        return None
    for root, dirs, _ in os.walk(root_dir):
        if "__MACOSX" in root:
            continue
        if "Фотобанк_Хакатон" in dirs:
            path = os.path.join(root, "Фотобанк_Хакатон")
            # Пропускаем внешнюю папку-обёртку, если внутри есть вложенный Фотобанк_Хакатон
            if not os.path.isdir(os.path.join(path, "Фотобанк_Хакатон")):
                return path
    return None


def build_database():
    docx_path = find_path("data", "Племенная книга 2026.docx", is_dir=False)
    assert docx_path is not None, "Не найден файл 'Племенная книга 2026.docx' внутри data/"

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("DROP TABLE IF EXISTS passports")
    cur.execute("""
    CREATE TABLE passports (
        name TEXT PRIMARY KEY,
        import_group TEXT,
        studbook_no TEXT,
        gender TEXT,
        birth_date TEXT,
        death_date TEXT,
        birth_place TEXT,
        location TEXT,
        brand TEXT,
        has_brand INTEGER,
        microchip TEXT,
        father TEXT,
        mother TEXT,
        notes TEXT
    )
    """)

    doc = Document(docx_path)
    current_group = "Не указана"
    inserted = 0

    for table in doc.tables:
        for row in table.rows:
            cells = [c.text.strip().replace("\n", " ") for c in row.cells]
            non_empty = [c for c in cells if c]
            if not non_empty:
                continue

            if len(set(non_empty)) == 1:
                header = non_empty[0]
                if "ЗАВОЗ" in header.upper() or header.isdigit():
                    current_group = header
                continue

            if len(cells) < 13:
                continue

            name = re.sub(r"\s+", " ", cells[3]).strip()
            gender = cells[4].strip()
            if gender not in ("М", "Ж") or name in ("", "-", "—"):
                continue

            brand = cells[9].strip()
            has_brand = 1 if brand else 0
            location = cells[8].strip() or "Оренбург"
            notes = cells[13].strip() if len(cells) > 13 else ""

            cur.execute("SELECT location FROM passports WHERE name = ?", (name,))
            existing = cur.fetchone()
            if existing and existing[0] == "Абакан" and location == "Оренбург":
                location = "Абакан"

            cur.execute("""
            INSERT OR REPLACE INTO passports VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                name, current_group, cells[2], gender, cells[5], cells[6],
                cells[7], location, brand, has_brand, cells[10], cells[11], cells[12], notes
            ))
            inserted += 1

    conn.commit()

    photobank_dir = find_photobank("data")
    if photobank_dir:
        folders = sorted(d for d in os.listdir(photobank_dir) if os.path.isdir(os.path.join(photobank_dir, d) and not d.startswith(".")))
        missing = []
        for f in folders:
            clean_name = re.sub(r"\s*\(.*?\)", "", f).strip()
            if not cur.execute("SELECT 1 FROM passports WHERE lower(name) = lower(?)", (clean_name,)).fetchone():
                missing.append(clean_name)
        print(f"База {DB_PATH} собрана ({inserted} записей). Папок в фотобанке: {len(folders)}.")
        print("Не найдены в книге:", missing if missing else "нет (100% совпадение)")
    else:
        print(f"База {DB_PATH} собрана ({inserted} записей).")

    conn.close()


if __name__ == "__main__":
    build_database()