import os
import zipfile
import requests
from tqdm import tqdm

PUBLIC_YADISK_URL = "https://disk.yandex.ru/d/kWBhgCFmM-7gVw"
ZIP_PATH = "dataset.zip"
DATA_DIR = "data"


def find_path(root_dir: str, target_name: str, is_dir: bool = False):
    if not os.path.exists(root_dir):
        return None
    for root, dirs, files in os.walk(root_dir):
        if "__MACOSX" in root:
            continue
        if target_name in (dirs if is_dir else files):
            return os.path.join(root, target_name)
    return None


def fix_zip_name(info: zipfile.ZipInfo) -> str:
    """Исправляет кодировку кириллицы в ZIP-архивах, собранных на Windows."""
    if info.flag_bits & 0x800:
        return info.filename
    raw = info.filename.encode("cp437")
    for enc in ("utf-8", "cp866", "cp1251"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return info.filename


def download_and_extract():
    if find_path(DATA_DIR, "Фотобанк_Хакатон", is_dir=True) and find_path(DATA_DIR, "Племенная книга 2026.docx"):
        print("Данные уже распакованы в папке data/.")
        return

    if not os.path.exists(ZIP_PATH):
        print("Получаем ссылку на скачивание с Яндекс.Диска...")
        api_url = "https://cloud-api.yandex.net/v1/disk/public/resources/download"
        resp = requests.get(api_url, params={"public_key": PUBLIC_YADISK_URL}, timeout=30)
        resp.raise_for_status()
        dl_url = resp.json()["href"]

        print(f"Скачиваем архив в {ZIP_PATH}...")
        with requests.get(dl_url, stream=True, timeout=120) as r:
            r.raise_for_status()
            total = int(r.headers.get("content-length", 0))
            with open(ZIP_PATH, "wb") as f, tqdm(
                total=total, unit="B", unit_scale=True, desc="Загрузка"
            ) as pbar:
                for chunk in r.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
                        pbar.update(len(chunk))

    print(f"Распаковываем {ZIP_PATH} в {DATA_DIR}/...")
    os.makedirs(DATA_DIR, exist_ok=True)
    with zipfile.ZipFile(ZIP_PATH, "r") as z:
        for info in tqdm(z.infolist(), desc="Распаковка"):
            fixed_name = fix_zip_name(info)
            if fixed_name.startswith("__MACOSX") or "/__MACOSX" in fixed_name:
                continue
            target_path = os.path.normpath(os.path.join(DATA_DIR, fixed_name))
            if not target_path.startswith(os.path.abspath(DATA_DIR)) and not target_path.startswith(DATA_DIR):
                continue
            if info.is_dir():
                os.makedirs(target_path, exist_ok=True)
            else:
                os.makedirs(os.path.dirname(target_path), exist_ok=True)
                with z.open(info) as src, open(target_path, "wb") as dst:
                    dst.write(src.read())

    photobank = find_path(DATA_DIR, "Фотобанк_Хакатон", is_dir=True)
    studbook = find_path(DATA_DIR, "Племенная книга 2026.docx", is_dir=False)
    print("Готово!")
    print("  Фотобанк:", photobank)
    print("  Племенная книга:", studbook)
    assert photobank is not None, "Не найдена папка 'Фотобанк_Хакатон' после распаковки!"
    assert studbook is not None, "Не найден файл 'Племенная книга 2026.docx' после распаковки!"


if __name__ == "__main__":
    download_and_extract()